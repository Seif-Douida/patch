"""The test on new games: the games, dates and lock written before the download, the counts, and
what is refused."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from new_games_fixtures import locked_checkout

from patchpulse.causal.awards import after_awards, is_awards_day
from patchpulse.causal.bundles import Patch, bundle_patches
from patchpulse.evals.new_games import (
    ANSWERS,
    AWARDS_A_GAME,
    BEFORE_COUNTS,
    CAUSE_LIST,
    COUNTS,
    FOLDER,
    HARNESS,
    LAST_DAY,
    LATE_DAYS,
    LEVELS,
    LOCK,
    QUIET_A_GAME,
    busy_enough,
    download_plan,
    draw,
    draw_folder,
    events_said,
    lock,
    merge_counts,
    require_locked,
    updates_said,
)
from patchpulse.evals.verdict_dates import DateCase, read_cases, read_updates
from patchpulse.ingest.day_counts import DayCounts
from patchpulse.ingest.events import EventKind
from patchpulse.ingest.games import GAMES_FILE, Game, Role, load_games
from patchpulse.ingest.models import NewsItem
from patchpulse.ingest.patches import OFFICIAL_FEED
from patchpulse.pipeline.donor_history import write_history_csv

REPO = Path(__file__).resolve().parents[2]
APP = 990001
FIRST = date(2025, 1, 1)
DAY = timedelta(days=1)


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)


def game(appid: int = APP, first: date = FIRST) -> Game:
    return Game(
        appid=appid, name="Invented", genres=["Action"], role=Role.TRACKED, backfill_start=first
    )


def post(title: str, day: date, *, tags: tuple[str, ...] = (), body: str = "") -> NewsItem:
    return NewsItem.from_steam(
        {
            "gid": f"{day:%Y%m%d}{len(title)}",
            "appid": APP,
            "title": title,
            "url": "https://example.com",
            "contents": body,
            "date": int(datetime(day.year, day.month, day.day, 12, tzinfo=UTC).timestamp()),
            "feedname": OFFICIAL_FEED,
            "feedlabel": "",
            "tags": list(tags),
        }
    )


# Drawing.

UPDATES = (date(2025, 1, 20), date(2025, 3, 10), date(2025, 3, 13), date(2025, 3, 22),
           date(2025, 9, 2), LAST_DAY - timedelta(days=3))  # fmt: skip


def drawn(group: str) -> list[DateCase]:
    return [c for c in draw(game(), UPDATES) if c.group == group]


def test_real_updates_need_four_weeks_before_and_a_week_after() -> None:
    """The first came 19 days after the launch, the last has three days after it; the one of 13
    March belongs to the update of the 10th."""
    assert [c.start for c in drawn("update")] == [
        date(2025, 3, 10), date(2025, 3, 22), date(2025, 9, 2)
    ]  # fmt: skip


def test_a_date_without_an_update_is_a_week_away_from_every_update() -> None:
    dates = [c.start for g in ("quiet", "awards") for c in drawn(g)]

    assert len(drawn("quiet")) == QUIET_A_GAME
    assert len(set(dates)) == len(dates)
    for day in dates:
        assert FIRST + 28 * DAY <= day <= LAST_DAY - 6 * DAY
        assert not any(day - 7 * DAY <= u <= day + 6 * DAY for u in UPDATES)


def test_the_awards_dates_are_in_or_just_after_an_awards_week() -> None:
    found = drawn("awards")

    assert 0 < len(found) <= AWARDS_A_GAME
    assert all(is_awards_day(c.start) or after_awards(c.start) for c in found)


def test_a_late_date_hides_its_update_and_crosses_no_other() -> None:
    """The updates of 22 and 13 March are too close for a pretend one between them; the one of 10
    March has all four."""
    found = drawn("late")
    march = [c for c in found if c.hides == date(2025, 3, 10)]

    assert [(c.hides - c.start).days for c in march if c.hides] == list(LATE_DAYS)
    for case in found:
        assert case.hides is not None
        hidden = next(b for b in bundle_patches([Patch(str(u), APP, u) for u in UPDATES])
                      if b.start == case.hides)  # fmt: skip
        others = [u for u in UPDATES if str(u) not in hidden.patch_ids]
        assert not any(case.start - 7 * DAY <= u < case.hides for u in others)


def test_the_same_seed_draws_the_same_dates() -> None:
    assert draw(game(), UPDATES) == draw(game(), UPDATES)
    other = [c.start for c in draw(game(APP + 1), UPDATES) if c.group == "quiet"]
    assert other != [c.start for c in drawn("quiet")]


# Reading the posts, as the nightly job does.


def test_updates_are_the_release_days_of_the_posts() -> None:
    posts = [
        post("Patch 1.2 is live", date(2025, 3, 1)),
        post("Small fixes", date(2025, 3, 5), tags=("patchnotes",)),
        post("Hotfix 1.2.1", date(2025, 3, 6)),
        post("Winter sale", date(2025, 3, 7)),
        post("Patch 1.2 on consoles", date(2025, 3, 1)),
    ]

    assert updates_said(APP, posts) == (date(2025, 3, 1), date(2025, 3, 5))


def test_events_are_the_ones_the_posts_say_together() -> None:
    body = "Play Invented for free on Steam from March 6 to March 9, 2025."
    found = events_said("Invented", [post("Invented free weekend", date(2025, 3, 5), body=body)])

    assert [(e.kind, e.first, e.last) for e in found] == [
        (EventKind.FREE_DAYS, date(2025, 3, 6), date(2025, 3, 9))
    ]


# The files committed before the download.


def test_the_new_games_are_new() -> None:
    ours = {g.appid for g in load_games(GAMES_FILE)}
    new = load_games(FOLDER / "games.yaml")

    assert not ours & {g.appid for g in new}
    assert all(g.role is Role.TRACKED and g.backfill_start >= date(2024, 1, 1) for g in new)
    assert "Early Access" not in {genre for g in new for genre in g.genres}


def test_the_committed_dates_are_the_drawn_ones() -> None:
    """Nobody picked a date: drawing again from the update list gives the file."""
    assert list(read_cases(FOLDER)) == draw_folder(FOLDER)


def test_every_new_game_has_at_least_five_updates_to_test() -> None:
    cases = read_cases(FOLDER)
    for info in load_games(FOLDER / "games.yaml"):
        assert sum(c.group == "update" and c.appid == info.appid for c in cases) >= 5, info.name


def test_the_comparison_games_updates_are_the_ones_known_before() -> None:
    new, old = read_updates(FOLDER), read_updates(REPO / "evals" / "dates")
    for info in load_games(GAMES_FILE):
        if info.donor:
            assert new.get(info.appid) == old.get(info.appid)


def test_the_folder_holds_games_dates_and_counts_only() -> None:
    """The repository is public: nothing a player or a studio wrote."""
    allowed = {*BEFORE_COUNTS, LOCK, COUNTS, LEVELS, CAUSE_LIST, ANSWERS}
    pages = {"README.md", "cause-reader.md"}
    found = {p.name for p in FOLDER.iterdir()}

    assert found <= allowed | pages
    assert pd.read_csv(FOLDER / "updates.csv").columns.tolist() == ["appid", "date"]
    events = pd.read_csv(FOLDER / "events.csv", dtype=str)
    assert events.columns.tolist() == ["appid", "kind", "first", "last", "gid"]
    assert events.gid.str.fullmatch(r"\d+").all()
    if "daily.parquet" in found:
        daily = pd.read_parquet(FOLDER / "daily.parquet")
        assert daily.columns.tolist() == ["appid", "date", "positives", "reviews"]
    for path in FOLDER.iterdir():
        assert path.stat().st_size < 500 * 1024, path.name  # pre-commit's limit


# The lock.


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return locked_checkout(tmp_path, monkeypatch)


def test_the_lock_holds(checkout: Path) -> None:
    assert require_locked() == []


def test_a_fix_to_the_code_that_runs_the_test_is_named_not_refused(checkout: Path) -> None:
    with (checkout / HARNESS[0]).open("ab") as handle:
        handle.write(b" ")

    assert require_locked() == [HARNESS[0].as_posix()]


@pytest.mark.parametrize(
    "name",
    [
        "src/patchpulse/agent/verdict.py",
        "src/patchpulse/causal/its.py",
        "src/patchpulse/ingest/events.py",
        "src/patchpulse/ingest/patches.py",
        "config/causal.yaml",
        "dbt/seeds/steam_sale_calendar.csv",
        "evals/newgames/marks.yaml",
        "evals/newgames/cases.csv",
    ],
)
def test_one_changed_byte_stops_the_test(checkout: Path, name: str) -> None:
    with (checkout / name).open("ab") as handle:
        handle.write(b" ")

    with pytest.raises(ValueError, match=Path(name).name):
        require_locked()


def test_a_new_rule_file_stops_it_too(checkout: Path) -> None:
    (checkout / "src/patchpulse/agent/extra.py").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match=r"extra\.py"):
        require_locked()


def test_nothing_is_locked_or_drawn_again_once_the_counts_are_there(checkout: Path) -> None:
    (checkout / FOLDER / "daily.parquet").write_bytes(b"")

    with pytest.raises(ValueError, match="already"):
        lock()


# The download.


def test_the_plan_asks_for_the_new_games_longest_first(checkout: Path) -> None:
    lines = dict(line.split("=", 1) for line in download_plan())
    matrix = json.loads(lines["matrix"])
    games = {g.appid: g for g in load_games(FOLDER / "games.yaml")}

    assert lines["last_day"] == LAST_DAY.isoformat()
    assert {m["appid"] for m in matrix} == set(games)
    assert [m["first"] for m in matrix] == sorted(m["first"] for m in matrix)
    assert all(m["first"] == games[m["appid"]].backfill_start.isoformat() for m in matrix)


def test_nothing_is_downloaded_twice(checkout: Path) -> None:
    """A rebase pushes the games' file again; the counts are there by then."""
    (checkout / FOLDER / "daily.parquet").write_bytes(b"")

    assert "matrix=[]" in download_plan()


def counts(folder: Path, appid: int, days: list[date]) -> None:
    rows = [DayCounts(appid, d, 3, 1) for d in days]
    write_history_csv(rows, folder / f"counts-{appid}" / f"counts-{appid}.csv")


def test_the_counts_of_every_day_become_one_file(tmp_path: Path) -> None:
    last = FIRST + 2 * DAY
    counts(tmp_path, APP, [FIRST, FIRST + DAY, last])

    merged = merge_counts(tmp_path, [game()], last)

    assert merged.columns.tolist() == ["appid", "date", "positives", "reviews"]
    assert merged.to_numpy().tolist()[0] == [APP, FIRST, 3, 4]
    assert len(merged) == 3


def test_a_missing_day_or_game_is_refused(tmp_path: Path) -> None:
    last = FIRST + 2 * DAY
    counts(tmp_path, APP, [FIRST, last])

    with pytest.raises(ValueError, match=r"990001: missing 2025-01-02[\s\S]*990002: no counts-"):
        merge_counts(tmp_path, [game(), game(APP + 1)], last)


def test_a_game_with_few_reviews_leaves_the_test() -> None:
    """The median day decides, not the mean: a launch week doesn't save a silent game."""
    days = [FIRST + k * DAY for k in range(5)]
    daily = pd.DataFrame(
        [(APP, d, 1, n) for d, n in zip(days, [900, 19, 19, 19, 900], strict=True)]
        + [(APP + 1, d, 1, 20) for d in days],
        columns=["appid", "date", "positives", "reviews"],
    )

    assert busy_enough(daily, 20) == {APP + 1}
