"""What a report lists beside a change, and how often something like it came close anyway."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

import pytest
from agent_fixtures import make_bundle

from patchpulse.agent.around import Happening, close_to, happenings, prices_known, share_as_close
from patchpulse.agent.bundle import DayRow, GameData, PatchRow
from patchpulse.agent.level import usual_level
from patchpulse.ingest.events import EventKind, GameEvent

FIRST = date(2026, 3, 1)


def on(offset: int) -> date:
    return FIRST + timedelta(days=offset)


def post(offset: int, title: str, kind: str, gid: str = "1") -> PatchRow:
    day = on(offset)
    return PatchRow(gid, gid, datetime.combine(day, time(12), UTC), day, title, kind, None)


def game(
    *,
    discounts: Sequence[int | None] = (0,) * 60,
    sales: Sequence[int] = (),
    posts: Sequence[PatchRow] = (),
    events: Sequence[GameEvent] = (),
) -> GameData:
    days = tuple(
        DayRow(on(i), 80, 100, sale=i in sales, discount=off) for i, off in enumerate(discounts)
    )
    return replace(make_bundle().games[0], days=days, patches=tuple(posts), events=tuple(events))


def told(data: GameData) -> list[tuple[str, int, int | None]]:
    """What is listed within the data: its kind, its day and its discount."""
    last = data.days[-1].date
    return [
        (h.kind, (h.first - FIRST).days, h.percent)
        for h in happenings(data)
        if FIRST <= h.first <= last
    ]


def test_releases_are_listed_by_what_they_are() -> None:
    posts = [
        post(2, "Update 1.2", "patch"),
        post(4, "Season 3 is here", "major_update"),
        post(6, "Hotfix 1.2.1", "hotfix"),
        post(8, "Songs of the Past expansion is out now", "other"),
        post(9, "Community spotlight", "other"),
    ]

    assert told(game(posts=posts)) == [
        ("update", 2, None),
        ("update", 4, None),
        ("hotfix", 6, None),
        ("content", 8, None),
    ]


def test_one_post_per_kind_and_day() -> None:
    """Studios announce an update in several languages and parts."""
    posts = [post(2, "Update 1.2", "patch", "1"), post(2, "Update 1.2 (part 2)", "patch", "2")]

    (only,) = [h for h in happenings(game(posts=posts)) if h.kind == "update"]
    assert (only.title, only.gid) == ("Update 1.2", "1")


@pytest.mark.parametrize(
    ("discounts", "sales", "expected"),
    [
        ([0] * 5 + [30] * 5 + [0] * 5, (), [("discount", 5, 30)]),
        ([0] * 5 + [30] * 5, range(5, 10), [("sale", 5, 30)]),  # one line for the two
        ([0] * 10, range(5, 8), [("sale", 5, None)]),  # the game has no discount in it
        ([0] * 6 + [30] * 4, range(5, 10), [("sale", 5, 30)]),  # joins it a day late
        ([None] * 5 + [30] * 5, (), []),  # first price record: nobody knows when it began
        ([0] * 3 + [None] * 6 + [30] * 3, (), []),  # nor after a gap of six days
        ([0] * 3 + [None] * 2 + [30] * 3, (), [("discount", 5, 30)]),
    ],
)
def test_a_price_drop_is_dated_only_when_we_saw_it_start(
    discounts: list[int | None], sales: Sequence[int], expected: list[tuple[str, int, int | None]]
) -> None:
    assert told(game(discounts=discounts, sales=sales)) == expected


def test_studio_events_are_listed_too() -> None:
    free = GameEvent(EventKind.FREE_DAYS, on(3), on(6), "77")

    (only,) = [h for h in happenings(game(events=[free])) if h.kind == "free_days"]

    assert (only.first, only.last, only.gid) == (on(3), on(6), "77")


def test_an_awards_week_counts_on_its_first_day_and_the_day_after_its_last() -> None:
    week = Happening("awards_week", on(10), on(17))

    assert close_to([week], on(9), on(11)) == (week,)
    assert close_to([week], on(12), on(16)) == ()
    assert close_to([week], on(18), on(20)) == (week,)
    assert close_to([week], on(9), on(11), kinds={"update"}) == ()


def test_how_often_something_like_it_came_as_close() -> None:
    """Over 20 days, the periods of 5 days that hold an update on the 11th day: 5 of 16."""
    items = [Happening("update", on(10)), Happening("sale", on(3))]

    assert share_as_close(items, {"update"}, 5, on(0), on(19)) == pytest.approx(100 * 5 / 16)
    assert share_as_close(items, {"update", "sale"}, 5, on(0), on(19)) == pytest.approx(
        100 * 9 / 16
    )
    assert share_as_close(items, {"hotfix"}, 5, on(0), on(19)) == 0
    assert share_as_close(items, {"update"}, 20, on(0), on(19)) == 100


def test_prices_are_known_from_nine_days_in_ten() -> None:
    nine = game(discounts=[None, *[0] * 9])

    assert prices_known(nine, on(0), on(9))
    assert not prices_known(nine, on(-1), on(9))


# The game's usual level (agent/level.py).


def months(*shares: int, reviews: int = 10) -> list[DayRow]:
    """30 days at each share, the last ones just before `FIRST`."""
    start = FIRST - timedelta(days=30 * len(shares))
    return [
        DayRow(start + timedelta(days=i), reviews * share // 10, reviews, sale=False, discount=0)
        for i, share in enumerate(s // 10 for s in shares for _ in range(30))
    ]


def test_the_usual_level_is_the_middle_month_of_the_year_before() -> None:
    assert usual_level(months(80, 80, 30), FIRST) == (80, 3)
    assert usual_level(months(60, 70, 80, 90), FIRST) == (75, 4)
    # The day itself and those after it don't count.
    later = [DayRow(FIRST, 0, 5000, sale=False, discount=0)]
    assert usual_level([*months(80, 80, 80), *later], FIRST) == (80, 3)


def test_the_usual_level_needs_three_months_of_reviews() -> None:
    assert usual_level(months(80, 80), FIRST) == (None, 2)
    assert usual_level(months(80, 80, 80, reviews=0), FIRST) == (None, 0)


def test_an_awards_week_isnt_part_of_the_usual_level() -> None:
    """24 November to 1 December 2025: a wave of reviews, not its usual."""
    before = date(2026, 1, 1)
    rows = [
        DayRow(before - timedelta(days=i), *((80, 100) if i > 45 or i < 25 else (100, 100)),
               sale=False, discount=0)
        for i in range(1, 120)
    ]  # fmt: skip
    first, last = date(2025, 11, 24), date(2025, 12, 1)
    without = [r for r in rows if not first <= r.date <= last]
    week = [replace(r, positives=0, totals=9000) for r in rows if first <= r.date <= last]

    assert usual_level(without + week, before)[0] == usual_level(without, before)[0]
