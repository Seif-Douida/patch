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
from patchpulse.labeling.taxonomy import ASPECTS, NO_REASON

REPO = Path(__file__).resolve().parents[2]
FILES = {
    "about.yaml",
    "cases.csv",
    "daily.parquet",
    "mentions.parquet",
    "playtime.parquet",
    "topics.parquet",
    "updates.csv",
}
COUNTS = {"update": 181, "quiet": 7_358, "awards": 575, "late": 884}
FIRST = date(2026, 9, 1)
MANOR, HELLDIVERS, PATH2, CITIES = 1363080, 553850, 2694490, 949230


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
    for path in folder.iterdir():
        assert path.stat().st_size < 500 * 1024, path.name  # pre-commit's limit


@pytest.mark.parametrize(
    ("appid", "start"),
    [(HELLDIVERS, date(2025, 9, 2)), (HELLDIVERS, date(2026, 4, 28)), (PATH2, date(2025, 4, 4))],
)
def test_the_established_updates(appid: int, start: date) -> None:
    assert product().verdict(DateCase("update", appid, start)).level == "established"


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
