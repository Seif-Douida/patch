"""The verdict check's dates (ADR-031): the frozen files hold counts only, and each date goes
through the product's own code."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.agent.bundle import AspectRow, BucketRow, DayRow, GameData, MentionRow
from patchpulse.evals.frozen import DATES_DIR
from patchpulse.evals.verdict_dates import (
    NO_UPDATE,
    DateCase,
    Dates,
    Replay,
    open_replay,
    read_dates,
    replay_all,
    write_dates,
)
from patchpulse.ingest.events import EventKind, GameEvent
from patchpulse.labeling.taxonomy import ASPECTS, NO_REASON

REPO = Path(__file__).resolve().parents[2]
FILES = {
    "about.yaml",
    "cases.csv",
    "daily.parquet",
    "events.csv",
    "mentions.parquet",
    "playtime.parquet",
    "topics.parquet",
    "updates.csv",
}
COUNTS = {"update": 181, "quiet": 7_358, "awards": 575, "late": 884}
FIRST = date(2026, 9, 1)
MANOR, HELLDIVERS, PATH2, CITIES = 1363080, 553850, 2694490, 949230
BATTLEFIELD, WILDS, NO_MANS_SKY = 2807960, 2246340, 275850


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)  # the seeds, the games and the settings are read from the checkout


@cache
def frozen() -> Dates:
    return read_dates(REPO / DATES_DIR)


@cache
def product() -> Replay:
    return open_replay(REPO / DATES_DIR)


def toy() -> Dates:
    days = [FIRST + timedelta(days=k) for k in range(3)]
    game = GameData(
        appid=MANOR,
        name="Manor Lords",
        genres="Simulation, Strategy",
        days=tuple(DayRow(d, 8, 10, sale=False, discount=20 if d == days[2] else None)
                   for d in days),
        aspects=tuple(AspectRow(d, code, 1, 2, 3, 8) for d in days
                      for code in sorted([*ASPECTS, NO_REASON])),
        buckets=tuple(BucketRow(d, "lt_2h", 8, 10) for d in days),
        patches=(),
        estimates=(),
        mentions=tuple(MentionRow(d, 2, 1, 8, 0) for d in days),
        events=(
            GameEvent(EventKind.FREE_DAYS, days[0], days[2], "11"),
            GameEvent(EventKind.NEW_PRICE, days[1], None, "12"),
        ),
    )  # fmt: skip
    return Dates(
        games=(game,),
        updates={MANOR: (FIRST,), 220200: (date(2015, 5, 1),)},
        cases=(
            DateCase("update", MANOR, FIRST),
            DateCase("late", MANOR, FIRST, hides=days[2]),
        ),
    )


def test_what_is_written_is_what_is_read(tmp_path: Path) -> None:
    write_dates(tmp_path, toy())

    assert read_dates(tmp_path) == toy()
    assert {p.name for p in tmp_path.iterdir()} == FILES


def test_counts_of_another_word_list_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_dates(tmp_path, toy())
    monkeypatch.setattr("patchpulse.evals.verdict_dates.WORDS_VERSION", "w2")

    with pytest.raises(ValueError, match=r"words w1.*code has w2"):
        read_dates(tmp_path)


def test_counts_of_other_topics_are_refused(tmp_path: Path) -> None:
    write_dates(tmp_path, toy())
    topics = pd.read_parquet(tmp_path / "topics.parquet")
    topics.drop(columns=ASPECTS[0]).to_parquet(tmp_path / "topics.parquet", index=False)

    with pytest.raises(ValueError, match="topics"):
        read_dates(tmp_path)


def test_every_tested_date_is_in_the_repository() -> None:
    cases = frozen().cases

    assert pd.Series([c.group for c in cases]).value_counts().to_dict() == COUNTS
    assert len(set(cases)) == sum(COUNTS.values())
    assert all((c.hides is not None) == (c.group == "late") for c in cases)
    assert {c.appid for c in cases} <= {g.appid for g in frozen().games}


def test_the_events_beside_the_updates_are_in_the_repository() -> None:
    """The 16 read by hand in the studios' own posts: three went on with no last day."""
    games = {g.appid: g.events for g in frozen().games if g.events}

    assert {appid: len(events) for appid, events in games.items()} == {
        PATH2: 4, BATTLEFIELD: 9, WILDS: 1, NO_MANS_SKY: 1, CITIES: 1
    }  # fmt: skip
    assert [(e.kind.value, e.first) for events in games.values() for e in events if not e.last] == [
        ("free_days", date(2026, 11, 12)),
        ("new_price", date(2026, 8, 4)),
        ("free_to_play", date(2026, 12, 11)),
    ]


def test_the_files_hold_counts_and_nothing_a_player_wrote() -> None:
    """The repository is public: the only words are a playtime group's name."""
    folder = REPO / DATES_DIR
    assert {p.name for p in folder.iterdir()} == FILES
    days = {"appid", "date"}
    expected = {
        "daily": {"positives", "reviews", "discount"},
        "playtime": {"playtime", "positives", "reviews"},
        "topics": {"voted_up", "scored", *ASPECTS, NO_REASON},
        "mentions": {"negative", "negative_mentions", "positive", "positive_mentions"},
    }
    for name, columns in expected.items():
        table = pd.read_parquet(folder / f"{name}.parquet")
        assert set(table.columns) == days | columns, name
        words = table.select_dtypes(exclude=["number", "bool"]).columns
        assert set(words) <= {"date", "playtime"}, name
    assert set(pd.read_parquet(folder / "playtime.parquet").playtime) == {
        "lt_2h", "2h_10h", "10h_50h", "50h_200h", "200h_plus"
    }  # fmt: skip
    assert list(pd.read_csv(folder / "updates.csv").columns) == ["appid", "date"]
    assert list(pd.read_csv(folder / "cases.csv").columns) == ["group", "appid", "start", "hides"]
    events = pd.read_csv(folder / "events.csv")
    assert list(events.columns) == ["appid", "kind", "first", "last", "gid"]
    assert set(events.kind) <= {kind.value for kind in EventKind}
    for path in folder.iterdir():
        assert path.stat().st_size < 500 * 1024, path.name  # pre-commit's limit


@pytest.mark.parametrize(
    ("appid", "start", "title", "started"),
    [
        (HELLDIVERS, date(2026, 4, 28), "Positive reviews fell from 70% to 27%", "2026-04-26"),
        (PATH2, date(2025, 4, 4), "Positive reviews fell from 78% to 50%", "2025-04-05"),
        # The review bomb of 23 September, eight days after an update it was once blamed on.
        (CITIES, date(2026, 9, 15), "Positive reviews fell from 70% to 27%", "2026-09-23"),
        # Up again after another review bomb, which had begun ten days before.
        (HELLDIVERS, date(2025, 6, 10), "Back to its usual level", "2025-05-31"),
    ],
)
def test_known_changes_are_dated(appid: int, start: date, title: str, started: str) -> None:
    found = product().verdict(DateCase("update", appid, start))

    assert found.title == title
    assert found.start_first is not None
    assert found.start_last is not None
    assert found.start_first <= date.fromisoformat(started) <= found.start_last


def test_free_days_beside_an_update_are_listed_with_it() -> None:
    found = product().verdict(DateCase("update", PATH2, date(2025, 12, 12)))

    assert {a.kind for a in found.around} >= {"update", "free_days"}


def test_a_late_event_isnt_dated_to_the_day_before_it() -> None:
    """Helldivers 2's fall of 28 April 2026, with a pretend update eight days earlier."""
    case = DateCase("late", HELLDIVERS, date(2026, 4, 20), hides=date(2026, 4, 28))

    assert case in frozen().cases
    found = product().verdict(case)
    assert found.start_first is not None
    assert found.start_first > case.start
    assert "update" not in {a.kind for a in found.around}


def test_the_hidden_update_is_really_hidden() -> None:
    """With the real update left in, a date just before it is judged by its first 7 days only."""
    case = DateCase("late", HELLDIVERS, date(2026, 1, 13), hides=date(2026, 1, 22))

    assert "14 days" in product().verdict(case).lede
    assert "7 days" in product().verdict(replace(case, group="quiet", hides=None)).lede


def test_a_date_that_fails_is_counted_as_failed() -> None:
    """Past the last day of the data there is nothing to judge: no verdict, never a pass."""
    broken = DateCase("quiet", MANOR, date(2027, 1, 1))
    good = DateCase("update", PATH2, date(2025, 4, 4))

    failed, kept = replay_all(REPO / DATES_DIR, [broken, good], workers=1)

    assert (failed.case, failed.level) == (broken, None)
    assert failed.error
    assert (kept.case, kept.level, kept.error) == (good, "clear", None)


def test_processes_dont_change_a_verdict() -> None:
    cases = [c for g in ("update", *NO_UPDATE) for c in frozen().cases if c.group == g][::1500]

    assert replay_all(REPO / DATES_DIR, cases, workers=2) == replay_all(
        REPO / DATES_DIR, cases, workers=1
    )


def test_an_outcome_keeps_what_the_report_would_say() -> None:
    case = DateCase("update", PATH2, date(2025, 4, 4))

    [found] = replay_all(REPO / DATES_DIR, [case], workers=1)

    assert found.verdict == product().verdict(case)
