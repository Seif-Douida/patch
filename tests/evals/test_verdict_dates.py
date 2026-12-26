"""The verdict check's dates (ADR-031): the frozen files hold counts only, and each date goes
through the product's own code."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import pandas as pd
import pytest
import yaml

from patchpulse.agent.bundle import AspectRow, BucketRow, DayRow, GameData, MentionRow
from patchpulse.evals.frozen import DATES_DIR
from patchpulse.evals.verdict_dates import (
    GAMES_NAME,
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
    ("appid", "start"),
    [(HELLDIVERS, date(2025, 9, 2)), (HELLDIVERS, date(2026, 4, 28)), (PATH2, date(2025, 4, 4))],
)
def test_the_established_updates(appid: int, start: date) -> None:
    assert product().verdict(DateCase("update", appid, start)).level == "established"


@pytest.mark.parametrize(
    ("appid", "start", "title"),
    [
        (PATH2, date(2025, 12, 12), "the free weekend that came with it"),
        (PATH2, date(2026, 5, 29), "the free weekend that came with it"),
        (PATH2, date(2026, 12, 11), "the game going free to play"),
        (WILDS, date(2026, 8, 3), "the new price that came with it"),
    ],
)
def test_an_update_beside_another_event_isnt_credited(appid: int, start: date, title: str) -> None:
    found = product().verdict(DateCase("update", appid, start))

    assert (found.level, found.title) == ("clear", f"A clear change: the update, or {title}")


def test_a_late_event_isnt_blamed_on_the_date_before_it() -> None:
    """Helldivers 2's fall of 28 April 2026, with a pretend update eight days earlier."""
    case = DateCase("late", HELLDIVERS, date(2026, 4, 20), hides=date(2026, 4, 28))

    assert case in frozen().cases
    assert product().verdict(case).level not in ("established", "likely")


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
    assert (kept.case, kept.level, kept.error) == (good, "established", None)


def test_processes_dont_change_a_verdict() -> None:
    cases = [c for g in ("update", *NO_UPDATE) for c in frozen().cases if c.group == g][::1500]

    assert replay_all(REPO / DATES_DIR, cases, workers=2) == replay_all(
        REPO / DATES_DIR, cases, workers=1
    )


# A folder with games of its own (the test on new games): counts per day and nothing else.


def counts_only(folder: Path, dates: Dates) -> Path:
    """The same dates as a folder with its own games, none of them a comparison game."""
    write_dates(folder, dates)
    for name in ("playtime", "topics", "mentions"):
        (folder / f"{name}.parquet").unlink()
    (folder / "about.yaml").unlink()
    daily = pd.read_parquet(folder / "daily.parquet").drop(columns="discount")
    daily.to_parquet(folder / "daily.parquet", index=False)
    games = [
        {"appid": g.appid, "name": g.name, "genres": g.genres.split(", "), "role": "tracked",
         "backfill_start": g.days[0].date}
        for g in dates.games
    ]  # fmt: skip
    text = yaml.safe_dump({"games": games}, sort_keys=False, allow_unicode=True)
    (folder / GAMES_NAME).write_text(text, encoding="utf-8")
    return folder


def test_a_folder_with_its_own_games_needs_only_daily_counts(tmp_path: Path) -> None:
    read = read_dates(counts_only(tmp_path, toy()))
    game = read.games[0]

    assert [g.appid for g in read.own] == [MANOR]
    assert (game.name, game.genres) == ("Manor Lords", "Simulation, Strategy")
    assert [(d.positives, d.totals, d.discount) for d in game.days] == [(8, 10, None)] * 3
    assert (game.aspects, game.mentions) == ((), ())
    assert [(b.bucket, b.positives, b.totals) for b in game.buckets] == [("lt_2h", 8, 10)] * 3
    assert (read.cases, read.updates, game.events) == (
        toy().cases, toy().updates, toy().games[0].events
    )  # fmt: skip


def test_the_daily_counts_alone_name_the_same_updates(tmp_path: Path) -> None:
    """Why the new games need no review text: every real update a level credits, and a few of every
    other kind. All 8,998 dates were compared once, by hand (docs of the test on new games)."""
    named = [
        (HELLDIVERS, date(2025, 9, 2)),
        (HELLDIVERS, date(2026, 4, 28)),
        (PATH2, date(2025, 4, 4)),
    ]
    cases = [DateCase("update", *n) for n in named]
    cases += [c for g in ("update", *NO_UPDATE) for c in frozen().cases if c.group == g][::900]
    folder = counts_only(tmp_path, frozen())

    full = replay_all(REPO / DATES_DIR, cases, workers=1)
    alone = replay_all(folder, cases, workers=1)

    credited = ("established", "likely")
    assert [o.level in credited for o in alone] == [o.level in credited for o in full]
    assert [o.level for o in alone[:3]] == ["likely"] * 3  # nothing says what the reviews mention


def test_an_outcome_keeps_what_the_report_would_say() -> None:
    case = DateCase("update", PATH2, date(2025, 4, 4))

    [found] = replay_all(REPO / DATES_DIR, [case], workers=1)

    assert found.verdict == product().verdict(case)
    assert found.old_rule is False  # ADR-030's reason: a burst of reviews used to count against
