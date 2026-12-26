"""`dbt build` end to end on the SQL Server container, running as the least-privilege writer.

Two small games are loaded through the real loaders, then dbt builds stg / core / mart and runs
every data test. A second load then edits a review and dbt runs again, incrementally.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, text

from patchpulse.causal.config import CausalConfig, write_causal_config
from patchpulse.causal.estimate import EFFECTS_VERSION, Estimate, Method, Sample
from patchpulse.causal.store import write_estimates
from patchpulse.config import Settings
from patchpulse.db.engine import make_engine
from patchpulse.db.migrate import upgrade_to_head
from patchpulse.db.provision import WRITER_USER, provision_writer
from patchpulse.export.site import build_site_export
from patchpulse.ingest.games import Game, Role
from patchpulse.ingest.load import (
    upsert_classifications,
    upsert_games,
    upsert_news,
    upsert_prices,
    upsert_reviews,
)
from patchpulse.ingest.models import NewsItem, PriceSnapshot, ReviewRecord
from patchpulse.ingest.patches import classify
from patchpulse.pipeline.dbt import DbtResult, run_dbt

pytestmark = pytest.mark.integration

TODAY = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
DAY1, DAY2, DAY3 = (TODAY - timedelta(days=d) for d in (6, 5, 4))
GAME_A, GAME_B = 553850, 949230
WRITER_PASSWORD = "Writer-Build-1"


def date_key(moment: datetime) -> int:
    return int(moment.strftime("%Y%m%d"))


def review(
    rid: int,
    appid: int,
    created: datetime,
    *,
    voted_up: bool = True,
    edited: datetime | None = None,
) -> ReviewRecord:
    return ReviewRecord(
        recommendation_id=rid,
        appid=appid,
        author_hash=f"{rid:064d}",
        author_num_games_owned=10,
        author_num_reviews=2,
        author_playtime_forever=900,
        author_playtime_at_review=60 if rid % 2 else 600,
        author_playtime_last_two_weeks=0,
        language="english" if rid != 4 else "french",
        review_text="A fine game with good patches",
        timestamp_created=created,
        timestamp_updated=edited or created,
        voted_up=voted_up,
        votes_up=1,
        votes_funny=0,
        weighted_vote_score=0.5,
        comment_count=0,
        steam_purchase=True,
        received_for_free=False,
        written_during_early_access=False,
    )


def news(
    gid: str,
    title: str,
    feedname: str,
    tags: list[str],
    *,
    appid: int = GAME_A,
    published_at: datetime = DAY2,
) -> NewsItem:
    return NewsItem(
        gid=gid,
        appid=appid,
        title=title,
        url="https://example.com",
        contents="",
        published_at=published_at,
        feedname=feedname,
        feedlabel="",
        tags=tags,
    )


@dataclass
class Built:
    admin: Engine
    writer: Settings
    target: Path
    first: DbtResult

    def rows(self, sql: str) -> list[Any]:
        with self.admin.connect() as connection:
            return list(connection.execute(text(sql)))


@pytest.fixture(scope="module")
def built(new_database: Callable[[], Settings], tmp_path_factory: pytest.TempPathFactory) -> Built:
    admin_settings = new_database()
    admin = make_engine(admin_settings)
    upgrade_to_head(admin)
    games = [
        Game(appid=GAME_A, name="Helldivers 2", genres=["Action"], role=Role.TRACKED,
             backfill_start=(TODAY - timedelta(days=30)).date()),
        Game(appid=GAME_B, name="Cities: Skylines II", genres=["Simulation"], role=Role.TRACKED,
             backfill_start=(TODAY - timedelta(days=30)).date()),
    ]  # fmt: skip
    items = [
        news("100", "Devoid of Liberty: 7.1.1", "steam_community_announcements", ["patchnotes"]),
        news("101", "Helldivers 2 gets a hotfix, says press", "PC Gamer", []),
        # The patch-history fix (4 Nov 2026): the day before GAME_B's history starts, and its
        # first day (backfill_start is TODAY - 30 days for both games).
        news("102", "Patch 1.0.9", "steam_community_announcements", ["patchnotes"],
             appid=GAME_B, published_at=TODAY - timedelta(days=31)),
        news("103", "Patch 1.1.0", "steam_community_announcements", ["patchnotes"],
             appid=GAME_B, published_at=TODAY - timedelta(days=30)),
        # rules-v3: posted 10 days ago and shipped 8 days ago; posted today, shipping in 3 days.
        news("104", "Patch 1.2.0", "steam_community_announcements", ["patchnotes"],
             appid=GAME_B, published_at=TODAY - timedelta(days=10)),
        news("105", "Patch 1.3.0", "steam_community_announcements", ["patchnotes"],
             appid=GAME_B, published_at=TODAY),
    ]  # fmt: skip
    labels = {i.gid: classify(i) for i in items}
    for gid, days in (("104", -8), ("105", 3)):
        labels[gid] = replace(labels[gid], release_day=(TODAY + timedelta(days=days)).date())
    with admin.begin() as connection:
        provision_writer(connection, password=WRITER_PASSWORD)
        upsert_games(connection, games, run_id=1)
        upsert_reviews(
            connection,
            [
                review(1, GAME_A, DAY1),
                review(2, GAME_A, DAY1),
                review(3, GAME_A, DAY1, voted_up=False),
                review(4, GAME_A, DAY3),
                review(5, GAME_B, DAY2),
            ],
            run_id=1,
        )
        upsert_news(connection, items, run_id=1)
        upsert_classifications(connection, labels, run_id=1)
        upsert_prices(
            connection,
            {GAME_A: PriceSnapshot(currency="USD", initial=3999, final=1999, discount_percent=50)},
            snapshot_date=TODAY.date(),
            run_id=1,
        )
    writer = admin_settings.model_copy(
        update={"db_user": WRITER_USER, "db_password": SecretStr(WRITER_PASSWORD)}
    )
    target = tmp_path_factory.mktemp("dbt-target")
    return Built(admin, writer, target, run_dbt(["build"], settings=writer, target_path=target))


def test_dbt_build_passes_every_model_and_test_as_the_writer(built: Built) -> None:
    assert built.first.ok, built.first.failures
    assert built.first.counts.get("error", 0) == 0
    assert built.first.counts.get("fail", 0) == 0


def test_daily_sentiment_counts_and_bounds(built: Built) -> None:
    (day,) = built.rows(
        "SELECT n_reviews, n_positive, pos_share, pos_lo90, pos_hi90, share_new_players "
        f"FROM mart.daily_game_sentiment WHERE game_key = {GAME_A} AND date_key = {date_key(DAY1)}"
    )
    assert (day.n_reviews, day.n_positive) == (3, 2)
    assert day.pos_share == pytest.approx(2 / 3)
    assert day.pos_lo90 < day.pos_share < day.pos_hi90
    assert day.share_new_players == pytest.approx(2 / 3)  # reviews 1 and 3 had 60 minutes


def test_day_without_reviews_has_null_share_not_an_error(built: Built) -> None:
    (day,) = built.rows(
        "SELECT n_reviews, pos_share, pos_lo90 FROM mart.daily_game_sentiment "
        f"WHERE game_key = {GAME_A} AND date_key = {date_key(DAY2)}"
    )
    assert tuple(day) == (0, None, None)


def test_sale_and_discount_columns_come_from_the_calendar_and_prices(built: Built) -> None:
    (today,) = built.rows(
        "SELECT discount_pct FROM mart.daily_game_sentiment "
        f"WHERE game_key = {GAME_A} AND date_key = {date_key(TODAY)}"
    )
    assert today.discount_pct == 50


def test_press_items_are_not_patches(built: Built) -> None:
    patches = built.rows("SELECT patch_id, patch_type FROM core.fact_patch WHERE patch_id = '100'")
    assert [tuple(p) for p in patches] == [("100", "patch")]
    assert not built.rows("SELECT patch_id FROM core.fact_patch WHERE patch_id = '101'")


def test_patches_before_the_history_are_not_candidates(built: Built) -> None:
    # A post before the game's backfill start has no reviews to compare: listed, never a bundle.
    patches = built.rows(
        "SELECT patch_id, is_treatment_candidate FROM core.fact_patch ORDER BY patch_id"
    )
    assert [tuple(p) for p in patches if p.patch_id < "104"] == [
        ("100", True),
        ("102", False),
        ("103", True),
    ]


def test_a_patch_posted_early_counts_from_the_day_it_ships(built: Built) -> None:
    shipped, pending = built.rows(
        "SELECT patch_id, cast(published_at as date) AS [day], date_key, is_treatment_candidate "
        "FROM core.fact_patch WHERE patch_id IN ('104', '105') ORDER BY patch_id"
    )
    day = TODAY - timedelta(days=8)
    assert tuple(shipped) == ("104", day.date(), date_key(day), True)
    # Not out yet: listed on the day of its post, and never compared until it ships.
    assert tuple(pending) == ("105", TODAY.date(), date_key(TODAY), False)


def test_patch_window_describes_treatment_candidates(built: Built) -> None:
    (window,) = built.rows(
        "SELECT patch_id, n_pre, n_post FROM mart.patch_window WHERE patch_id = '100'"
    )
    assert (window.patch_id, window.n_pre, window.n_post) == ("100", 3, 1)
    windows = {r.patch_id for r in built.rows("SELECT patch_id FROM mart.patch_window")}
    assert windows == {"100", "103", "104"}


def test_site_export_reads_the_marts(built: Built) -> None:
    with built.admin.connect() as connection:
        files = build_site_export(connection, data_version=1, generated_at=TODAY)

    index = json.loads(files["index.json"])
    assert [g["appid"] for g in index["games"]] == [GAME_B, GAME_A]  # sorted by name
    game = json.loads(files[f"games/{GAME_A}.json"])
    first = next(p for p in game["series"] if p["date"] == DAY1.date().isoformat())
    assert (first["n"], first["pos"]) == (3, 2)
    assert [(p["title"], p["type"], p["treatment"]) for p in game["patches"]] == [
        ("Devoid of Liberty: 7.1.1", "patch", True)
    ]


TOO_FEW = "too few comparison games without their own patch (3 of 5 needed)"


def estimate(horizon: int, method: Method, effect: float | None, **values: Any) -> Estimate:
    return Estimate(
        bundle_id="100",
        patch_ids=("100",),
        appid=GAME_A,
        outcome=values.get("outcome", "positive_share"),
        sample=values.get("sample", Sample.ALL),
        horizon=horizon,
        method=method,
        effect=effect,
        lo90=None if effect is None else effect - 2,
        hi90=None if effect is None else effect + 2,
        p_value=None,
        pre_fit_rmse=None,
        donors=(),
        flags=frozenset(),
        reason=values.get("reason"),
        fingerprint=f"{horizon}{method}{values}".ljust(64, "0")[:64],
        version=EFFECTS_VERSION,
    )


def test_site_export_serves_the_stored_estimates(built: Built, tmp_path: Path) -> None:
    # Phase 4 schema 3: the default method's positive-share row per horizon, or interrupted time
    # series with the default's reason where the default has none; other outcomes and samples
    # never reach the site.
    synth_default = tmp_path / "causal.yaml"
    write_causal_config(
        CausalConfig("synth", EFFECTS_VERSION, "ab" * 32, validated=True, names_causes=True),
        synth_default,
    )
    later = TODAY + timedelta(days=30)  # both windows after patch 100 (DAY2) have ended
    rows = [
        estimate(7, Method.SYNTH, -4.0),
        estimate(7, Method.ITS, -3.0),
        estimate(14, Method.SYNTH, None, reason=TOO_FEW),
        estimate(14, Method.ITS, -2.5),
        estimate(14, Method.ITS, -9.0, sample=Sample.ESTABLISHED),
        estimate(7, Method.SYNTH, 12.0, outcome="volume"),
    ]
    with built.admin.begin() as connection:
        write_estimates(connection, rows, run_id=1, computed_at=TODAY)
        files = build_site_export(
            connection, data_version=1, generated_at=later, causal_config_path=synth_default
        )

    assert json.loads(files["index.json"])["causal"] == {
        "default_method": "synth",
        "effects_version": EFFECTS_VERSION,
        "benchmark_report": "reports/causal/benchmark.md",
        "validated": True,
    }
    (patch,) = json.loads(files[f"games/{GAME_A}.json"])["patches"]
    served = [
        (h["days"], h["method"], h["effect"], h["reason"]) for h in patch["effect"]["horizons"]
    ]
    assert served == [(7, "synth", -4.0, None), (14, "its", -2.5, TOO_FEW)]


def test_a_changed_sale_calendar_reaches_past_days(built: Built) -> None:
    # A sale added to the calendar for a past day (Black Friday 2025, 4 Nov 2026) must reach the
    # mart, though the day has no new reviews and is older than the last 4 days. A stored flag
    # that disagrees with the calendar stands in for the calendar changing.
    where = f"WHERE game_key = {GAME_A} AND date_key = {date_key(DAY2)}"
    (calendar,) = built.rows(
        f"SELECT is_steam_sale FROM core.dim_date WHERE date_key = {date_key(DAY2)}"
    )
    with built.admin.begin() as connection:
        connection.execute(
            text(f"UPDATE mart.daily_game_sentiment SET is_sale = :stale {where}"),
            {"stale": not calendar.is_steam_sale},
        )

    again = run_dbt(["build"], settings=built.writer, target_path=built.target)

    assert again.ok, again.failures
    (day,) = built.rows(f"SELECT is_sale, n_reviews FROM mart.daily_game_sentiment {where}")
    assert (day.is_sale, day.n_reviews) == (calendar.is_steam_sale, 0)


def test_reloading_an_edited_review_updates_not_duplicates(built: Built) -> None:
    # Runs last in this module: it changes the data the other tests read.
    with built.admin.begin() as connection:
        upsert_reviews(connection, [review(3, GAME_A, DAY1, voted_up=True, edited=DAY3)], run_id=2)
    again = run_dbt(["build"], settings=built.writer, target_path=built.target)

    assert again.ok, again.failures
    stored = built.rows("SELECT voted_up FROM core.fact_review WHERE review_id = 3")
    assert [r.voted_up for r in stored] == [True]
    (day,) = built.rows(
        "SELECT n_positive FROM mart.daily_game_sentiment "
        f"WHERE game_key = {GAME_A} AND date_key = {date_key(DAY1)}"
    )
    assert day.n_positive == 3
