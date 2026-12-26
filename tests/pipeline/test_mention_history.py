"""How many reviews mention an update, on chosen days of games the project doesn't follow: read on
GitHub runners, counted there, and only the counts are kept."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from fake_steam import FakeSteam

from patchpulse.ingest.http import SteamUnavailableError
from patchpulse.pipeline.donor_history import PAUSE_S
from patchpulse.pipeline.mention_history import (
    COLUMNS,
    DayMentions,
    count_day,
    fetch_mentions,
    mention_plan,
    merge_mentions,
    read_days,
    write_mentions_csv,
)

APP = 1245620
D1 = date(2025, 3, 1)


def day(offset: int) -> date:
    return D1 + timedelta(days=offset)


def review(
    steam: FakeSteam,
    rid: int,
    text: str,
    *,
    on: int = 0,
    up: bool = False,
    language: str = "english",
    edited_after: int = 0,
) -> None:
    created = datetime(2025, 3, 1, 12, tzinfo=UTC) + timedelta(days=on)
    steam.add_review(APP, rid, created, voted_up=up)
    last = steam.reviews[APP][-1]
    last["review"], last["language"] = text, language
    last["timestamp_updated"] = int((created + timedelta(days=edited_after)).timestamp())


def days_file(path: Path, rows: list[tuple[int, date, int]]) -> Path:
    pd.DataFrame(rows, columns=["appid", "date", "reviews"]).to_csv(path, index=False)
    return path


def test_a_day_counts_the_mentions_of_each_side() -> None:
    steam = FakeSteam()
    review(steam, 1, "the last update broke my save")
    review(steam, 2, "not for me")
    review(steam, 3, "Nach dem Update läuft es", up=True, language="german")
    review(steam, 4, "the patch of tomorrow", on=1)
    review(steam, 5, "Season 6 is a paid DLC")

    found = count_day(steam.http(), APP, day(0))

    assert found == DayMentions(
        APP,
        day(0),
        negative=3,
        negative_mentions=1,
        negative_wide=2,
        positive=1,
        positive_mentions=1,
        positive_wide=1,
        reviews=4,
    )


def test_a_review_edited_later_than_the_nightly_count_allows_is_left_out() -> None:
    steam = FakeSteam()
    review(steam, 1, "the update", edited_after=2)
    review(steam, 2, "edited after the next update", edited_after=3)

    found = count_day(steam.http(), APP, day(0))

    assert (found.negative, found.negative_mentions, found.reviews) == (1, 1, 2)


def test_every_page_of_a_day_is_read_and_no_review_counts_twice() -> None:
    steam = FakeSteam()
    steam.page_size = 2
    for rid in range(1, 6):
        review(steam, rid, "update")
    steam.reviews[APP].append(dict(steam.reviews[APP][0]))  # Steam repeats one

    assert count_day(steam.http(), APP, day(0)).negative == 5


def test_the_chosen_days_are_read_in_order_and_a_refusal_waits() -> None:
    steam = FakeSteam()
    review(steam, 1, "update", on=4)
    steam.rate_limit_after = 1
    pauses: list[float] = []

    def wait(seconds: float) -> None:
        pauses.append(seconds)
        steam.rate_limit_after = None

    rows = fetch_mentions(steam.http(), APP, [day(4), day(0)], sleep=wait)

    assert [(r.day, r.negative) for r in rows] == [(day(0), 0), (day(4), 1)]
    assert pauses == [PAUSE_S]


def test_it_gives_up_when_steam_keeps_refusing() -> None:
    steam = FakeSteam()
    steam.rate_limit_after = 0

    with pytest.raises(SteamUnavailableError):
        fetch_mentions(steam.http(), APP, [day(0)], sleep=lambda _: None)


def test_the_plan_starts_the_longest_game_first(tmp_path: Path) -> None:
    path = days_file(tmp_path / "days.csv", [(1, day(0), 90), (2, day(0), 900), (2, day(1), 10)])

    assert mention_plan(path, done=False) == [f"matrix={json.dumps([{'appid': 2}, {'appid': 1}])}"]
    assert mention_plan(path, done=True) == ["matrix=[]"]
    assert read_days(path, 2) == [day(0), day(1)]


def row(appid: int, offset: int, reviews: int = 10) -> DayMentions:
    return DayMentions(appid, day(offset), 4, 1, 2, 6, 2, 3, reviews)


def test_the_files_become_one_table_of_counts(tmp_path: Path) -> None:
    path = days_file(tmp_path / "days.csv", [(2, day(0), 10), (1, day(0), 10), (1, day(1), 10)])
    write_mentions_csv([row(1, 0), row(1, 1)], tmp_path / "a" / "mentions-1.csv")
    write_mentions_csv([row(2, 0)], tmp_path / "mentions-2.csv")

    merged = merge_mentions(tmp_path, path)

    assert merged.columns.tolist() == list(COLUMNS)
    assert merged[["appid", "date"]].to_numpy().tolist() == [[1, day(0)], [1, day(1)], [2, day(0)]]


def test_a_missing_day_or_a_game_read_in_part_stops_the_merge(tmp_path: Path) -> None:
    path = days_file(
        tmp_path / "days.csv",
        [(1, day(0), 10), (1, day(1), 10), (2, day(0), 100), (3, day(0), 10)],
    )
    write_mentions_csv([row(1, 0), row(1, 0)], tmp_path / "mentions-1.csv")
    write_mentions_csv([row(2, 0, reviews=80)], tmp_path / "mentions-2.csv")

    with pytest.raises(ValueError, match="don't check out") as refused:
        merge_mentions(tmp_path, path)

    message = str(refused.value)
    assert "1: missing 2025-03-02" in message
    assert "1: duplicate 2025-03-01" in message
    assert "2: 80 of 100 reviews" in message
    assert "3: no mentions-3.csv" in message
