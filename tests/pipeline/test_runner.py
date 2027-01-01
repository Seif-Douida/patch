"""The nightly stage runner (plan Task 8), on the SQL Server container with a fake Steam."""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
from agent_fixtures import SAMPLE_QUOTE, make_bundle, sample_report, sample_verdict
from fake_steam import FakeSteam
from pydantic import SecretStr
from qdrant_client import QdrantClient
from review_index import create_index_tables, index_row, write_target, write_texts
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import ProgrammingError
from tiny_encoder import write_tiny_embedder
from toy_reviews import SMALL_S0, toy_reviews

from patchpulse.agent.bundle import Bundle, load_bundle
from patchpulse.agent.graph import ReportRequest
from patchpulse.agent.report import Report
from patchpulse.agent.said import SAID_VERSION, Point, Said
from patchpulse.agent.said_store import falls, write_said
from patchpulse.agent.store import latest_reports, write_report
from patchpulse.agent.verdict import Verdict
from patchpulse.config import Settings, SettingsError
from patchpulse.db.engine import make_engine
from patchpulse.db.migrate import upgrade_to_head
from patchpulse.export.site import AspectModel
from patchpulse.ingest.coverage import REREAD, start_of_day
from patchpulse.ingest.http import SteamHttp
from patchpulse.ingest.patches import CLASSIFIER_VERSION
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.artifact import record_metrics
from patchpulse.models.s0 import save_s0, train_s0
from patchpulse.pipeline import runner
from patchpulse.pipeline.dbt import DbtResult
from patchpulse.pipeline.effects import EffectsOutcome, run_effects
from patchpulse.pipeline.indexing import IndexOutcome, run_index
from patchpulse.pipeline.reports import ReportsOutcome, run_reports
from patchpulse.pipeline.runner import (
    BASIC_REPORTS,
    BUNDLE_GRACE_S,
    DBT_RETRY_WAIT_S,
    HISTORY_RESERVE_S,
    INDEX_RESERVE_S,
    NIGHT_RESERVE_S,
    NIGHT_SECONDS,
    REPORTS_RESERVE_S,
    SAID_RESERVE_S,
    SCORE_RESERVE_S,
    TOPICS_PENDING,
    PipelineError,
    run_due_reports,
    run_history,
    run_index_only,
    run_nightly,
    run_said,
    run_score,
)
from patchpulse.pipeline.said import SaidOutcome
from patchpulse.retrieval.embedders import CANDIDATES
from patchpulse.retrieval.pin import pin_for, write_pin
from patchpulse.retrieval.qdrant import ensure_collection
from patchpulse.retrieval.reconcile import Reconciliation, RepairStats
from patchpulse.retrieval.sync import SyncStats

pytestmark = pytest.mark.integration

NOW = datetime.now(UTC).replace(microsecond=0)
GAME_A, GAME_B = 553850, 949230
BACKFILL_START = (NOW - timedelta(days=20)).date()


@dataclass
class RecordingPublisher:
    calls: list[tuple[dict[str, bytes], int]] = field(default_factory=list)
    branches: list[tuple[str, dict[str, bytes], int]] = field(default_factory=list)
    reports: list[tuple[int, str, str | None]] = field(default_factory=list)
    alerts: list[tuple[str, str]] = field(default_factory=list)
    resolved: list[tuple[str, str]] = field(default_factory=list)
    report_fails: bool = False
    branch_error: str | None = None
    dispatches: list[tuple[str, dict[str, Any], int]] = field(default_factory=list)

    def publish(self, files: Mapping[str, bytes], *, data_version: int) -> None:
        self.calls.append((dict(files), data_version))

    def publish_branch(self, branch: str, files: Mapping[str, bytes], *, data_version: int) -> None:
        if self.branch_error is not None:
            raise RuntimeError(self.branch_error)
        self.branches.append((branch, dict(files), data_version))

    def report(self, *, run_id: int, status: str, error: str | None) -> None:
        if self.report_fails:
            raise RuntimeError("GitHub is down")
        self.reports.append((run_id, status, error))

    def alert(self, *, title: str, body: str, label: str = "alert") -> None:
        self.alerts.append((title, body))

    def resolve(self, *, title: str, comment: str, label: str = "alert") -> None:
        self.resolved.append((title, comment))

    def dispatch(self, event: str, payload: Mapping[str, Any]) -> None:
        # Phase 7: the retrain request, after the publish (the order is checked below).
        self.dispatches.append((event, dict(payload), len(self.calls)))


def ok_dbt(args: Any, **_: Any) -> DbtResult:
    return DbtResult(0, {"success": 1})


def failing_dbt(args: Any, **_: Any) -> DbtResult:
    return DbtResult(1, {"error": 1}, ["model.patchpulse.fact_review: boom"])


def stub_export(
    connection: Connection,
    *,
    data_version: int,
    generated_at: datetime,
    aspect_model: AspectModel | None = None,
    verdicts: Mapping[str, Verdict] | None = None,
    said: Mapping[str, Said] | None = None,
) -> dict[str, bytes]:
    return {"index.json": b"{}\n"}


@dataclass
class RecordingExport:
    models: list[AspectModel | None] = field(default_factory=list)
    verdicts: list[dict[str, str]] = field(default_factory=list)  # bundle id -> level, each night
    said: list[dict[str, Said]] = field(default_factory=list)

    def __call__(
        self,
        connection: Connection,
        *,
        data_version: int,
        generated_at: datetime,
        aspect_model: AspectModel | None = None,
        verdicts: Mapping[str, Verdict] | None = None,
        said: Mapping[str, Said] | None = None,
    ) -> dict[str, bytes]:
        self.models.append(aspect_model)
        self.said.append(dict(said or {}))
        self.verdicts.append({b: v.level for b, v in (verdicts or {}).items()})
        return {"index.json": b"{}\n"}


@dataclass
class Env:
    settings: Settings
    engine: Engine
    games_file: Path
    steam: FakeSteam
    target_root: Path
    publisher: RecordingPublisher = field(default_factory=RecordingPublisher)

    def run(self, **overrides: Any) -> Any:
        arguments: dict[str, Any] = {
            "engine": self.engine,
            "steam": self.steam.http(),
            "games_file": self.games_file,
            "now": NOW,
            "publisher": self.publisher,
            "target_root": self.target_root,
        }
        arguments.update(overrides)
        settings = arguments.pop("settings", self.settings)
        return run_nightly(settings, **arguments)

    def rows(self, sql: str) -> list[Any]:
        with self.engine.connect() as connection:
            return list(connection.execute(text(sql)))


@pytest.fixture
def env(new_database: Callable[[], Settings], tmp_path: Path) -> Env:
    settings = new_database().model_copy(
        update={"author_hash_salt": "test-salt", "backfill_budget_minutes": 30}
    )
    settings = Settings.model_validate(settings.model_dump())  # re-validate the salt as a secret
    engine = make_engine(settings)
    upgrade_to_head(engine)
    games_file = tmp_path / "games.yaml"
    games_file.write_text(
        "games:\n"
        f"  - {{appid: {GAME_A}, name: Helldivers 2, genres: [Action], role: tracked, "
        f"backfill_start: {BACKFILL_START}}}\n"
        f"  - {{appid: {GAME_B}, name: 'Cities: Skylines II', genres: [Simulation], "
        f"role: tracked, backfill_start: {BACKFILL_START}}}\n",
        encoding="utf-8",
    )
    steam = FakeSteam()
    for rid in range(1, 6):
        steam.add_review(GAME_A, rid, NOW - timedelta(days=1, hours=rid))
    for rid in range(6, 9):
        steam.add_review(GAME_A, rid, NOW - timedelta(days=10, hours=rid), voted_up=False)
    steam.add_review(GAME_B, 20, NOW - timedelta(days=1))
    steam.add_review(GAME_B, 21, NOW - timedelta(days=15))
    steam.add_news(GAME_A, "900", "Patch 1.2.3", NOW - timedelta(days=2))
    steam.prices[GAME_A] = {
        "currency": "USD",
        "initial": 3999,
        "final": 3999,
        "discount_percent": 0,
    }
    return Env(settings, engine, games_file, steam, tmp_path / "dbt-target")


def test_nightly_end_to_end_with_mocked_steam(env: Env) -> None:
    # The real estimates too, though config/causal.yaml turns them off (the test below).
    result = env.run(effects=run_effects)

    assert result.status == "succeeded"
    ((files, version),) = env.publisher.calls
    assert version == result.run_id
    assert json.loads(files["index.json"])["data_version"] == result.run_id
    assert len(json.loads(files[f"games/{GAME_A}.json"])["series"]) >= 10
    assert env.rows("SELECT COUNT(*) FROM core.fact_review")[0][0] == 10
    assert env.rows("SELECT COUNT(*) FROM core.fact_patch")[0][0] == 1
    coverage = {
        r.appid: (r.covered_from, r.covered_to) for r in env.rows("SELECT * FROM ops.ingest_state")
    }
    floor = start_of_day(BACKFILL_START).replace(tzinfo=None)
    assert coverage == {
        GAME_A: (floor, NOW.replace(tzinfo=None)),
        GAME_B: (floor, NOW.replace(tzinfo=None)),
    }
    (run,) = env.rows("SELECT status, stages FROM ops.pipeline_run")
    assert run.status == "succeeded"
    stages = json.loads(run.stages)
    assert {"reviews", "news", "prices", "backfill", "dbt", "export", "durations_s"} <= set(stages)
    assert stages["reviews"]["new_versions"] + stages["backfill"]["new_versions"] == 10
    # The real stage on the real marts: the one patch is 2 days old, so no window is complete.
    assert stages["effects"] == {
        "estimated": 0,
        "written": 0,
        "unchanged": 0,
        "remaining": 0,
        "failed": 0,
    }


DONOR = 1245620
DONOR_2 = 2050650
YESTERDAY = NOW.date() - timedelta(days=1)


def add_donor(env: Env, appid: int = DONOR, name: str = "Elden Ring") -> None:
    with env.games_file.open("a", encoding="utf-8") as games:
        games.write(
            f"  - {{appid: {appid}, name: {name}, genres: [Action, RPG], role: donor, "
            f"backfill_start: {BACKFILL_START}}}\n"
        )


def review_query(request: Any) -> dict[str, Any] | None:
    """A GetAppReviews request's input_json, or None for any other request."""
    url = urlsplit(str(request.url))
    if url.path != "/IUserReviewsService/GetAppReviews/v1/":
        return None
    query: dict[str, Any] = json.loads(parse_qs(url.query)["input_json"][0])
    return query


def ago(days: int) -> date:
    return YESTERDAY - timedelta(days=days)


def noon(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 12, tzinfo=UTC)


def store_count(env: Env, appid: int, day: date) -> None:
    with env.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO raw.steam_review_daily "
                "(appid, [day], positive, negative, fetched_run_id, fetched_at) "
                "VALUES (:appid, :day, 0, 0, 0, '2026-01-01')"
            ),
            {"appid": appid, "day": day},
        )


def count_days(env: Env, appid: int) -> list[tuple[date, int, int]]:
    return [
        (r.day, r.positive, r.negative)
        for r in env.rows(
            "SELECT [day], positive, negative FROM raw.steam_review_daily "
            f"WHERE appid = {appid} ORDER BY [day]"
        )
    ]


def test_a_donor_never_reaches_reviews_backfill_prices_or_the_site(env: Env) -> None:
    # Phase 4: a comparison game gets its news (patch dates) and nothing else of the review
    # pipeline; review text, prices and the site are for tracked games only.
    add_donor(env)
    env.steam.add_review(DONOR, 900, NOW - timedelta(days=1))
    env.steam.add_review(DONOR, 901, NOW - timedelta(days=20))
    env.steam.add_news(DONOR, "950", "Patch 1.16", NOW - timedelta(days=3))
    env.steam.prices[DONOR] = {
        "currency": "USD",
        "initial": 5999,
        "final": 5999,
        "discount_percent": 0,
    }

    result = env.run()

    assert result.status == "succeeded"
    urls = [str(request.url) for request in env.steam.requests]
    # Its reviews are only ever counted: one a page, read for the counts and dropped.
    asked = [q for q in map(review_query, env.steam.requests) if q and q["appid"] == DONOR]
    assert asked
    assert {q["num_per_page"] for q in asked} == {1}
    assert not [u for u in urls if "appids=" in u and str(DONOR) in u]
    assert [u for u in urls if "GetNewsForApp" in u and f"appid={DONOR}" in u]
    ((files, _),) = env.publisher.calls
    assert f"games/{DONOR}.json" not in files
    assert DONOR not in {g["appid"] for g in json.loads(files["index.json"])["games"]}
    assert DONOR not in [r.appid for r in env.rows("SELECT appid FROM ops.ingest_state")]
    assert [r.appid for r in env.rows("SELECT appid FROM raw.steam_review")].count(DONOR) == 0


def test_watermark_moves_only_after_a_successful_run(env: Env) -> None:
    with pytest.raises(PipelineError, match="dbt"):
        env.run(dbt=failing_dbt, export=stub_export)

    assert env.rows("SELECT COUNT(*) FROM ops.ingest_state")[0][0] == 0
    assert env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0] == 10  # the data is kept
    (run,) = env.rows("SELECT status, error FROM ops.pipeline_run")
    assert run.status == "failed"
    assert "fact_review" in run.error
    assert env.publisher.calls == []


def test_one_game_failing_does_not_stop_the_others_but_fails_the_run(env: Env) -> None:
    env.steam.failing.add(GAME_B)

    with pytest.raises(PipelineError, match=str(GAME_B)):
        env.run(dbt=ok_dbt, export=stub_export)

    assert [r.appid for r in env.rows("SELECT appid FROM ops.ingest_state")] == [GAME_A]
    assert len(env.publisher.calls) == 1  # the healthy game's data still ships
    (run,) = env.rows("SELECT status FROM ops.pipeline_run")
    assert run.status == "failed"


def test_steam_rate_limit_during_backfill_stops_the_backfill_not_the_run(env: Env) -> None:
    # Backfill is best effort: a blocked night keeps its fresh data and resumes history tomorrow.
    env.steam.rate_limit_after = 4  # the incremental windows' 4 requests succeed; then HTTP 429

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["backfill"]["stopped"].startswith("SteamUnavailableError")
    coverage = {r.appid: r.covered_from for r in env.rows("SELECT * FROM ops.ingest_state")}
    assert coverage == {game: (NOW - REREAD).replace(tzinfo=None) for game in (GAME_A, GAME_B)}
    checks = {(r.check_name, r.severity) for r in env.rows("SELECT * FROM ops.data_quality_result")}
    assert ("backfill_stopped", "warn") in checks
    assert not any(severity == "error" for _, severity in checks)


def test_steam_refusing_prices_is_recorded_not_fatal(env: Env) -> None:
    env.steam.prices_down = True

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["prices"]["error"].startswith("SteamUnavailableError")
    checks = {(r.check_name, r.severity) for r in env.rows("SELECT * FROM ops.data_quality_result")}
    assert ("prices_unavailable", "warn") in checks


def test_a_malformed_post_or_price_costs_a_warning_never_the_night(env: Env) -> None:
    env.steam.add_news(GAME_A, "901", "Patch 1.2.4", NOW - timedelta(days=1))
    env.steam.news[GAME_A][-1]["title"] = None
    env.steam.prices[GAME_A] = {"currency": "USD", "initial": 3999, "discount_percent": 0}

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["prices"]["failed"] == [GAME_A]
    assert [r.gid for r in env.rows("SELECT gid FROM raw.steam_news")] == ["900"]
    checks = {(r.check_name, r.severity) for r in env.rows("SELECT * FROM ops.data_quality_result")}
    assert {("invalid_news", "warn"), ("price_unavailable", "warn")} <= checks


def test_publisher_hears_the_outcome_of_every_run(env: Env) -> None:
    # In Azure the outcome becomes a GitHub issue on failure, closed by the next success.
    ok = env.run(dbt=ok_dbt, export=stub_export)
    with pytest.raises(PipelineError):
        env.run(dbt=failing_dbt, export=stub_export)

    assert env.publisher.reports[0] == (ok.run_id, "succeeded", None)
    failed_run, status, error = env.publisher.reports[1]
    assert (failed_run, status) == (ok.run_id + 1, "failed")
    assert error is not None
    assert "dbt build failed" in error


def test_a_reporting_failure_never_hides_the_run_result(env: Env) -> None:
    env.publisher.report_fails = True

    assert env.run(dbt=ok_dbt, export=stub_export).status == "succeeded"
    with pytest.raises(PipelineError, match="dbt"):
        env.run(dbt=failing_dbt, export=stub_export)


def test_backfill_respects_the_time_budget(env: Env) -> None:
    no_budget = env.settings.model_copy(update={"backfill_budget_minutes": 0})

    result = env.run(settings=no_budget, dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    (coverage,) = env.rows(f"SELECT covered_from FROM ops.ingest_state WHERE appid = {GAME_A}")
    assert coverage.covered_from == (NOW - REREAD).replace(tzinfo=None)
    loaded = env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0]
    assert loaded == 6  # the last 3 days only: 5 for A, 1 for B


class LateClock:
    """The run starts at 0; every later reading is `later` seconds into the night."""

    def __init__(self, later: float) -> None:
        self.later = later
        self.readings = 0

    def __call__(self) -> float:
        self.readings += 1
        return 0.0 if self.readings == 1 else self.later


NIGHT_END = NIGHT_SECONDS - NIGHT_RESERVE_S


def test_backfill_stops_at_the_night_deadline(env: Env) -> None:
    # 30 minutes of budget, but the night has used its time by the backfill (the clock jumps once
    # the prices, the stage before it, are in): export and publish keep theirs.
    def clock() -> float:
        priced = any("appdetails" in str(request.url) for request in env.steam.requests)
        return NIGHT_END + 1 if priced else 0.0

    result = env.run(dbt=ok_dbt, export=stub_export, clock=clock)

    assert result.status == "succeeded"
    assert result.stages["backfill"]["pages"] == 0
    assert env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0] == 6  # the last 3 days only


def test_an_early_empty_page_does_not_end_a_games_history(env: Env) -> None:
    # 20 Oct 2026: Steam answered empty pages long before the counts it reported for three games'
    # windows (282,709 reviews for Helldivers 2), and the backfill took them as the end of history.
    env.steam.page_size = 1
    env.steam.cut_short[GAME_A] = 1  # one review of the window's three, then empty pages
    floor = start_of_day(BACKFILL_START).replace(tzinfo=None)

    first = env.run(dbt=ok_dbt, export=stub_export)

    assert GAME_A not in first.stages["backfill"]["complete"]
    (coverage,) = env.rows(f"SELECT covered_from FROM ops.ingest_state WHERE appid = {GAME_A}")
    assert coverage.covered_from > floor  # resumes from its oldest review, not marked complete
    env.steam.cut_short.clear()

    second = env.run(dbt=ok_dbt, export=stub_export)

    assert GAME_A in second.stages["backfill"]["complete"]
    (coverage,) = env.rows(f"SELECT covered_from FROM ops.ingest_state WHERE appid = {GAME_A}")
    assert coverage.covered_from == floor
    assert env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0] == 10


def test_a_second_night_resumes_the_backfill_where_the_first_stopped(env: Env) -> None:
    no_budget = env.settings.model_copy(update={"backfill_budget_minutes": 0})
    env.run(settings=no_budget, dbt=ok_dbt, export=stub_export)

    env.run(dbt=ok_dbt, export=stub_export)

    assert env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0] == 10
    (coverage,) = env.rows(f"SELECT covered_from FROM ops.ingest_state WHERE appid = {GAME_A}")
    assert coverage.covered_from == start_of_day(BACKFILL_START).replace(tzinfo=None)


def fill_history(env: Env, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "engine": env.engine,
        "steam": env.steam.http(),
        "games_file": env.games_file,
        "now": NOW,
    }
    return run_history(env.settings, **{**arguments, **overrides})


def coverage_of(env: Env, appid: int) -> tuple[datetime, datetime]:
    (row,) = env.rows(
        f"SELECT covered_from, covered_to FROM ops.ingest_state WHERE appid = {appid}"
    )
    return row.covered_from, row.covered_to


FLOOR = start_of_day(BACKFILL_START).replace(tzinfo=None)


def test_a_history_run_downloads_reviews_and_nothing_else(env: Env) -> None:
    # A new game's history, faster than nights can fill it: no news, prices, dbt, export or
    # publish, whatever the nightly's backfill budget is.
    env.settings = env.settings.model_copy(update={"backfill_budget_minutes": 0})

    result = fill_history(env)

    assert result.status == "succeeded"
    assert result.stages["backfill"]["complete"] == sorted((GAME_A, GAME_B))
    assert env.rows("SELECT COUNT(*) FROM raw.steam_review")[0][0] == 10
    assert coverage_of(env, GAME_A) == (FLOOR, NOW.replace(tzinfo=None))
    assert all("GetAppReviews" in str(r.url) for r in env.steam.requests)
    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("history", "succeeded")  # the Monitoring page counts nightlies only


def test_a_history_run_resumes_and_leaves_the_new_reviews_to_the_night(env: Env) -> None:
    yesterday = NOW - timedelta(days=1)
    no_budget = env.settings.model_copy(update={"backfill_budget_minutes": 0})
    env.run(settings=no_budget, now=yesterday, dbt=ok_dbt, export=stub_export)

    fill_history(env)

    # The older reviews are in; the next night still reads from its own watermark.
    assert coverage_of(env, GAME_A) == (FLOOR, yesterday.replace(tzinfo=None))
    env.steam.requests.clear()

    again = fill_history(env)

    assert again.status == "succeeded"
    assert env.steam.requests == []  # every history is complete


def test_a_history_run_stops_before_the_job_is_killed(env: Env) -> None:
    clock = LateClock(NIGHT_SECONDS - HISTORY_RESERVE_S + 1)

    result = fill_history(env, clock=clock)

    assert result.status == "succeeded"
    assert result.stages["backfill"]["pages"] == 0
    # The last 3 days are in, and the next run goes on from there.
    assert coverage_of(env, GAME_A)[0] == (NOW - REREAD).replace(tzinfo=None)


def test_a_game_failing_in_a_history_run_keeps_the_others_progress(env: Env) -> None:
    env.steam.failing.add(GAME_A)

    with pytest.raises(PipelineError, match=str(GAME_A)):
        fill_history(env)

    assert coverage_of(env, GAME_B) == (FLOOR, NOW.replace(tzinfo=None))
    assert not env.rows(f"SELECT 1 AS x FROM ops.ingest_state WHERE appid = {GAME_A}")
    (run,) = env.rows("SELECT status FROM ops.pipeline_run")
    assert run.status == "failed"


def toy_s0(directory: Path) -> Path:
    texts, labels = toy_reviews(200, seed=41)
    save_s0(
        train_s0(texts, labels, params=SMALL_S0),
        directory,
        thresholds=np.full(len(ASPECTS), 0.5),
        version="20261013T0",
    )
    return directory


def test_no_model_skips_scoring(env: Env) -> None:
    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["score"] == {"skipped": "no model (PP_MODEL_DIR unset)"}


def test_broken_model_is_a_warning_and_the_night_succeeds(env: Env, tmp_path: Path) -> None:
    broken = toy_s0(tmp_path / "model")
    (broken / "s0.joblib").write_bytes(b"not the model")
    settings = env.settings.model_copy(update={"model_dir": broken})

    result = env.run(settings=settings, dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["score"]["skipped"].startswith("ArtifactError")
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'scoring_skipped'"
    )
    assert finding.severity == "warn"
    assert "checksum" in finding.detail


def test_the_night_scores_its_reviews_between_backfill_and_dbt(env: Env, tmp_path: Path) -> None:
    settings = env.settings.model_copy(update={"model_dir": toy_s0(tmp_path / "model")})

    result = env.run(settings=settings, dbt=ok_dbt, export=stub_export)

    assert result.stages["score"]["scored"] == 10
    assert result.stages["score"]["remaining"] == 0
    assert result.stages["score"]["model_version"] == "s0-20261013T0"
    assert env.rows("SELECT COUNT(*) FROM raw.review_aspect_score")[0][0] == 10
    order = list(result.stages["durations_s"])
    assert order.index("backfill") < order.index("score") < order.index("dbt")


class RecordingDbt:
    """A dbt that only records what it was asked for."""

    def __init__(self) -> None:
        self.asked: list[list[str]] = []

    def __call__(self, args: Any, **_: Any) -> DbtResult:
        self.asked.append(list(args))
        return DbtResult(0, {"success": 1})


def old_taxonomy_site(env: Env, tmp_path: Path) -> Settings:
    """The site as the first taxonomy left it: every review scored by its champion, and its
    aspects in the site's table. Returns the settings of a night with the next model."""
    settings = env.settings.model_copy(update={"model_dir": toy_s0(tmp_path / "model")})
    env.run(settings=settings, dbt=ok_dbt, export=stub_export)
    env.publisher.calls.clear()
    env.publisher.resolved.clear()
    with env.engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE raw.review_aspect_score SET model_version = 's0-old', p_enjoyment = NULL, "
                "l_enjoyment = NULL, l_off_topic = 1; "
                "CREATE TABLE mart.daily_aspect_share (aspect_key nvarchar(32) NOT NULL); "
                "INSERT INTO mart.daily_aspect_share VALUES ('off_topic')"
            )
        )
    return settings


def test_the_site_waits_until_every_review_has_the_new_topics(env: Env, tmp_path: Path) -> None:
    settings = old_taxonomy_site(env, tmp_path).model_copy(update={"score_budget_minutes": 0})
    dbt, stages = RecordingDbt(), monitoring()

    result = env.run(settings=settings, dbt=dbt, export=stub_export, **stages)

    assert result.status == "succeeded"
    assert dbt.asked == [["build", "--exclude", "bridge_review_aspect", "daily_aspect_share"]]
    assert result.stages["waiting"] == "10 reviews are scored in the old topics only"
    # The reviews are stored and covered; nothing the site or the API shows has moved.
    assert coverage_of(env, GAME_A) == (FLOOR, NOW.replace(tzinfo=None))
    assert env.publisher.calls == []
    assert env.publisher.branches == []
    assert stages["monitor"].deadlines == []
    assert not {"effects", "index", "reports", "export"} & set(result.stages)
    ((title, body),) = env.publisher.alerts
    assert title == TOPICS_PENDING
    assert "10 reviews" in body
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'topics_pending'"
    )
    assert (finding.severity, finding.detail) == ("warn", result.stages["waiting"])


def test_the_site_waits_when_the_new_model_cant_score(env: Env, tmp_path: Path) -> None:
    old_taxonomy_site(env, tmp_path)
    with env.engine.begin() as connection:
        connection.execute(text("DELETE FROM raw.review_aspect_score"))  # none left to wait for

    result = env.run(dbt=ok_dbt, export=stub_export)  # no model

    assert result.stages["waiting"] == "the reviews couldn't be scored tonight"
    assert env.publisher.calls == []


def test_the_night_that_finds_none_left_rebuilds_the_site(env: Env, tmp_path: Path) -> None:
    settings = old_taxonomy_site(env, tmp_path)
    dbt = RecordingDbt()

    result = env.run(settings=settings, dbt=dbt, export=stub_export)

    assert result.stages["score"]["scored"] == 10
    assert dbt.asked == [["build", "--vars", "{rebuild_aspects: true}"]]
    assert "waiting" not in result.stages
    assert len(env.publisher.calls) == 1
    assert TOPICS_PENDING in [title for title, _ in env.publisher.resolved]

    # The next night is ordinary again: dbt has replaced the table.
    with env.engine.begin() as connection:
        connection.execute(text("UPDATE mart.daily_aspect_share SET aspect_key = 'performance'"))
    env.run(settings=settings, dbt=dbt, export=stub_export)
    assert dbt.asked[1:] == [["build"]]


def score_only(env: Env, settings: Settings, **overrides: Any) -> Any:
    return run_score(settings, engine=env.engine, **overrides)


def test_a_score_run_scores_reviews_and_nothing_else(env: Env, tmp_path: Path) -> None:
    # A new model's pass over the history, whatever the nightly's scoring budget is.
    settings = old_taxonomy_site(env, tmp_path).model_copy(update={"score_budget_minutes": 0})
    env.steam.requests.clear()

    result = score_only(env, settings)

    assert (result.stages["score"]["scored"], result.stages["score"]["remaining"]) == (10, 0)
    assert env.steam.requests == []
    assert env.publisher.calls == []
    run = env.rows("SELECT TOP 1 kind, status FROM ops.pipeline_run ORDER BY run_id DESC")[0]
    assert tuple(run) == ("score", "succeeded")


def test_a_score_run_stops_before_the_job_is_killed(env: Env, tmp_path: Path) -> None:
    settings = old_taxonomy_site(env, tmp_path)

    result = score_only(env, settings, clock=LateClock(NIGHT_SECONDS - SCORE_RESERVE_S + 1))

    assert (result.stages["score"]["scored"], result.stages["score"]["remaining"]) == (0, 10)


def test_a_score_run_fails_when_it_cant_score(env: Env, tmp_path: Path) -> None:
    broken = toy_s0(tmp_path / "broken")
    (broken / "s0.joblib").write_bytes(b"not the model")

    with pytest.raises(PipelineError, match="ArtifactError"):
        score_only(env, env.settings.model_copy(update={"model_dir": broken}))
    with pytest.raises(SettingsError, match="PP_MODEL_DIR"):
        score_only(env, env.settings)

    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("score", "failed")


def test_the_export_names_the_model_from_pp_model_dir(env: Env, tmp_path: Path) -> None:
    model = toy_s0(tmp_path / "model")
    record_metrics(model, {"test_macro_f1": 0.61})
    with_model, without = RecordingExport(), RecordingExport()

    env.run(
        settings=env.settings.model_copy(update={"model_dir": model}),
        dbt=ok_dbt,
        export=with_model,
    )
    env.run(dbt=ok_dbt, export=without)

    assert with_model.models == [AspectModel("s0", "20261013T0", 0.61)]
    assert without.models == [None]


# The index stage (Phase 3 plan Task 15, design D5).

QDRANT_TEST_URL = os.environ.get("PP_TEST_QDRANT_URL", "http://localhost:6333")
UNREACHABLE, SKIPPED, OUT_OF_SYNC = (
    "Qdrant unreachable",
    "index stage skipped",
    "Qdrant out of sync",
)
TINY = replace(CANDIDATES["e5-small"], name="tiny-index", dims=8, max_tokens=32)


def with_qdrant(settings: Settings, encoder_dir: Path, url: str = "https://qdrant.invalid") -> Any:
    return settings.model_copy(update={"qdrant_url": url, "encoder_dir": encoder_dir})


def outcome(*, difference: int = 0, target: int = 1000) -> IndexOutcome:
    return IndexOutcome(
        collection="reviews_v1",
        adopted=0,
        repaired=RepairStats(days=0, missing=0, extra=0),
        sync=SyncStats(upserted=12, updated=3, deleted=1, remaining=0),
        reconciliation=Reconciliation(
            target=target,
            qdrant=target - difference,
            difference=difference,
            days_off=1 if difference else 0,
        ),
        health_hits=5,
        seconds={"sync": 1.5},
    )


@dataclass
class FakeIndex:
    """The index stage's work, replaced: each call returns (or raises) the next outcome."""

    outcomes: list[IndexOutcome | Exception]
    calls: list[tuple[int, int]] = field(default_factory=list)
    deadlines: list[float] = field(default_factory=list)

    def __call__(
        self,
        engine: Engine,
        settings: Settings,
        *,
        run_id: int,
        health_appid: int,
        clock: Callable[[], float],
        deadline: float,
    ) -> IndexOutcome:
        self.calls.append((run_id, health_appid))
        self.deadlines.append(deadline)
        next_outcome = self.outcomes.pop(0)
        if isinstance(next_outcome, Exception):
            raise next_outcome
        return next_outcome


def test_index_stage_runs_between_dbt_and_export(env: Env, tmp_path: Path) -> None:
    index = FakeIndex([outcome()])

    result = env.run(
        settings=with_qdrant(env.settings, tmp_path), dbt=ok_dbt, export=stub_export, index=index
    )

    assert result.status == "succeeded"
    order = list(result.stages["durations_s"])
    assert order.index("dbt") < order.index("index") < order.index("export")
    assert index.calls == [(result.run_id, GAME_A)]  # the health query searches the first game
    record = result.stages["index"]
    assert (record["upserted"], record["updated"], record["deleted"]) == (12, 3, 1)
    assert record["mismatch"] == 0


@pytest.mark.parametrize(
    ("later", "deadline"),
    [(0.0, 5 * 60), (NIGHT_END - 60, NIGHT_END)],
    ids=["early: its own 5 minutes", "late: the night's end"],
)
def test_index_stage_gets_its_budget_within_the_night(
    env: Env, tmp_path: Path, later: float, deadline: float
) -> None:
    index = FakeIndex([outcome()])

    env.run(
        settings=with_qdrant(env.settings, tmp_path),
        dbt=ok_dbt,
        export=stub_export,
        index=index,
        clock=LateClock(later),
    )

    assert index.deadlines == [deadline]


def test_the_index_leaves_the_reports_their_time(env: Env, tmp_path: Path) -> None:
    # A new list of topics left the index 990,000 reviews behind (Dec 2026): it would have taken
    # every night's last minutes, and the reports none.
    settings = with_gemini(with_qdrant(env.settings, tmp_path), reports_budget_minutes=3)
    late, too_late = FakeIndex([outcome()]), FakeIndex([outcome()])

    def night(index: FakeIndex, later: float) -> Any:
        return env.run(
            settings=settings,
            dbt=ok_dbt,
            export=stub_export,
            index=index,
            bundle=fixture_bundle,
            reports=FakeReports([tonight()]),
            clock=LateClock(later),
        )

    night(late, NIGHT_END - 200)
    skipped = night(too_late, NIGHT_END - 180)

    assert late.deadlines == [NIGHT_END - 180]
    assert too_late.deadlines == []
    assert skipped.stages["index"] == {"skipped": "no time left tonight"}


@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"encoder_dir": Path("encoder")}, "no Qdrant (PP_QDRANT_URL unset)"),
        ({"qdrant_url": "https://qdrant.invalid"}, "no encoder (PP_ENCODER_DIR unset)"),
        (
            {
                "qdrant_url": "https://qdrant.invalid",
                "encoder_dir": Path("e"),
                "index_budget_minutes": 0,
            },
            "turned off (PP_INDEX_BUDGET_MINUTES is 0)",
        ),
    ],
)
def test_index_is_skipped_without_qdrant_settings(
    env: Env, update: dict[str, Any], reason: str
) -> None:
    index = FakeIndex([])

    result = env.run(
        settings=env.settings.model_copy(update=update), dbt=ok_dbt, export=stub_export, index=index
    )

    assert result.status == "succeeded"
    assert result.stages["index"] == {"skipped": reason}
    assert index.calls == []
    assert (env.publisher.alerts, env.publisher.resolved) == ([], [])


@pytest.mark.parametrize(
    ("error", "title"),
    [
        (ConnectionError("Qdrant didn't answer at https://qdrant.invalid"), UNREACHABLE),
        (ValueError("collection reviews_v1 doesn't exist"), SKIPPED),
    ],
)
def test_qdrant_down_is_a_warning_and_the_night_publishes(
    env: Env, tmp_path: Path, error: Exception, title: str
) -> None:
    result = env.run(
        settings=with_qdrant(env.settings, tmp_path),
        dbt=ok_dbt,
        export=stub_export,
        index=FakeIndex([error]),
    )

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1  # the site still goes out
    kind = type(error).__name__
    assert result.stages["index"]["skipped"].startswith(kind)
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'index_skipped'"
    )
    assert finding.severity == "warn"
    assert finding.detail.startswith(kind)
    assert "qdrant.invalid" not in finding.detail  # the cluster's URL is a secret
    ((alerted, body),) = env.publisher.alerts
    assert alerted == title
    assert f"run {result.run_id}" in body
    assert kind in body
    assert "qdrant.invalid" not in body
    assert env.publisher.resolved == []


def index_only(env: Env, settings: Settings, index: FakeIndex, **overrides: Any) -> Any:
    return run_index_only(
        settings, engine=env.engine, games_file=env.games_file, index=index, **overrides
    )


def test_an_index_run_syncs_the_index_and_nothing_else(env: Env, tmp_path: Path) -> None:
    # A new list of topics left 737,708 points to update: weeks of nights at 5 minutes each. The
    # run has the job's whole time, and keeps none for reports it doesn't write.
    settings = with_gemini(with_qdrant(env.settings, tmp_path), reports_budget_minutes=3)
    index = FakeIndex([outcome()])

    result = index_only(
        env, settings.model_copy(update={"index_budget_minutes": 0}), index, clock=LateClock(0)
    )

    assert index.calls == [(result.run_id, GAME_A)]
    assert index.deadlines == [NIGHT_SECONDS - INDEX_RESERVE_S]
    assert set(result.stages) == {"durations_s", "index"}
    assert env.steam.requests == []
    assert env.publisher.calls == []
    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("index", "succeeded")


def test_an_index_run_fails_when_qdrant_doesnt_answer(env: Env, tmp_path: Path) -> None:
    index = FakeIndex([ConnectionError("Qdrant didn't answer at https://qdrant.invalid")])

    with pytest.raises(PipelineError, match="ConnectionError") as failed:
        index_only(env, with_qdrant(env.settings, tmp_path), index)
    with pytest.raises(SettingsError, match="PP_QDRANT_URL and PP_ENCODER_DIR"):
        index_only(env, env.settings, FakeIndex([]))

    assert "qdrant.invalid" not in str(failed.value)  # the address is a secret
    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("index", "failed")


def test_mismatch_over_half_a_percent_alerts_and_a_clean_night_resolves(
    env: Env, tmp_path: Path
) -> None:
    settings = with_qdrant(env.settings, tmp_path)
    index = FakeIndex([outcome(difference=6), outcome(difference=5)])  # 0.6%, then 0.5%

    first = env.run(settings=settings, dbt=ok_dbt, export=stub_export, index=index)

    assert first.stages["index"]["mismatch"] == pytest.approx(0.006)
    ((title, body),) = env.publisher.alerts
    assert title == OUT_OF_SYNC
    assert f"run {first.run_id}" in body
    (finding,) = env.rows(
        "SELECT severity FROM ops.data_quality_result WHERE check_name = 'qdrant_mismatch'"
    )
    assert finding.severity == "warn"
    assert env.publisher.resolved == []

    second = env.run(settings=settings, dbt=ok_dbt, export=stub_export, index=index)

    assert len(env.publisher.alerts) == 1
    assert {title for title, _ in env.publisher.resolved} == {OUT_OF_SYNC, SKIPPED, UNREACHABLE}
    assert all(f"run {second.run_id}" in comment for _, comment in env.publisher.resolved)


@pytest.mark.qdrant
def test_index_stage_end_to_end_on_both_containers(
    env: Env, qdrant: QdrantClient, new_collection: Callable[[], str], tmp_path: Path
) -> None:
    create_index_tables(env.engine)  # dbt's tables; the stubbed dbt doesn't build them
    created = NOW.replace(tzinfo=None) - timedelta(days=1)
    rows = [
        index_row(rid, created=created - timedelta(days=rid % 2), appid=GAME_A)
        for rid in range(1, 6)
    ]
    rows += [index_row(rid, created=created, appid=GAME_B) for rid in (20, 21)]
    write_target(env.engine, rows)
    write_texts(env.engine, {int(row["review_id"]): "good game" for row in rows})
    encoder = tmp_path / "encoder"
    write_tiny_embedder(encoder, TINY, dim=TINY.dims)
    collection = new_collection()
    ensure_collection(qdrant, collection, TINY.dims)
    pin = tmp_path / "retrieval.yaml"
    write_pin(pin_for(encoder, 1).model_copy(update={"collection": collection}), pin)
    settings = with_qdrant(env.settings, encoder, url=QDRANT_TEST_URL)
    index = functools.partial(run_index, pin_path=pin)

    first = env.run(settings=settings, dbt=ok_dbt, export=stub_export, index=index)

    assert first.status == "succeeded"
    record = first.stages["index"]
    assert (record["collection"], record["upserted"], record["remaining"]) == (collection, 7, 0)
    assert (record["mismatch"], record["health_hits"]) == (0, 5)
    assert qdrant.count(collection, exact=True).count == 7
    stored = env.rows(
        f"SELECT appid, [day], sql_count, qdrant_count FROM ops.qdrant_reconciliation "
        f"WHERE run_id = {first.run_id}"
    )
    assert sorted((r.appid, r.sql_count) for r in stored) == [(GAME_A, 2), (GAME_A, 3), (GAME_B, 2)]
    assert all(r.sql_count == r.qdrant_count for r in stored)
    assert {title for title, _ in env.publisher.resolved} == {OUT_OF_SYNC, SKIPPED, UNREACHABLE}

    second = env.run(settings=settings, dbt=ok_dbt, export=stub_export, index=index)

    assert (second.stages["index"]["upserted"], second.stages["index"]["mismatch"]) == (0, 0)
    assert env.publisher.alerts == []


def test_counts_stage_catches_up_and_stops_cleanly(env: Env) -> None:
    # Review focus 5: Steam stops answering mid-stage; the night still publishes, and the next
    # night fills the gap without duplicates.
    add_donor(env)
    store_count(env, DONOR, ago(6))
    env.steam.add_review(DONOR, 900, noon(ago(5)))
    env.steam.add_review(DONOR, 901, noon(ago(5)), voted_up=False)
    env.steam.add_review(DONOR, 902, noon(ago(0)))
    env.steam.rate_limit_after = 4 + 2  # the reviews stage's 4 requests, then 2 days of counts

    first = env.run(dbt=ok_dbt, export=stub_export)

    assert first.status == "succeeded"
    assert len(env.publisher.calls) == 1
    counts = first.stages["counts"]
    assert (counts["requests"], counts["days"], counts["behind"]) == (3, 2, 1)
    assert counts["stopped"].startswith("SteamUnavailableError")
    checks = {(r.check_name, r.severity) for r in env.rows("SELECT * FROM ops.data_quality_result")}
    assert ("counts_stopped", "warn") in checks

    env.steam.rate_limit_after = None
    second = env.run(dbt=ok_dbt, export=stub_export)
    third = env.run(dbt=ok_dbt, export=stub_export)

    assert second.stages["counts"] == {"requests": 4, "days": 4, "behind": 0, "stopped": None}
    assert third.stages["counts"] == {"requests": 0, "days": 0, "behind": 0, "stopped": None}
    assert count_days(env, DONOR) == [
        (ago(6), 0, 0),
        (ago(5), 1, 1),
        (ago(4), 0, 0),
        (ago(3), 0, 0),
        (ago(2), 0, 0),
        (ago(1), 0, 0),
        (ago(0), 1, 0),
    ]


def test_counts_start_after_the_seed_or_at_the_backfill_start(env: Env) -> None:
    add_donor(env)
    add_donor(env, DONOR_2, "Monster Hunter Wilds")
    with env.engine.begin() as connection:  # what `dbt seed` loads into core
        connection.execute(
            text(
                "CREATE TABLE core.donor_daily_counts "
                "(appid int, [day] date, positive int, negative int)"
            )
        )
        connection.execute(
            text("INSERT INTO core.donor_daily_counts VALUES (:appid, :day, 5, 1)"),
            {"appid": DONOR, "day": ago(2)},
        )

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert [d for d, _, _ in count_days(env, DONOR)] == [ago(1), ago(0)]
    # No seed and nothing stored: from its backfill start, 4 days a night (20 to fetch).
    assert [d for d, _, _ in count_days(env, DONOR_2)] == [
        BACKFILL_START + timedelta(days=k) for k in range(4)
    ]
    assert result.stages["counts"]["behind"] == 1


def test_a_broken_count_fails_that_donor_only(env: Env) -> None:
    add_donor(env)
    add_donor(env, DONOR_2, "Monster Hunter Wilds")
    for appid in (DONOR, DONOR_2):
        store_count(env, appid, ago(2))
    env.steam.day_counts_broken[DONOR] = "no response"

    with pytest.raises(PipelineError, match=str(DONOR)):
        env.run(dbt=ok_dbt, export=stub_export)

    assert [d for d, _, _ in count_days(env, DONOR)] == [ago(2)]
    assert [d for d, _, _ in count_days(env, DONOR_2)] == [ago(2), ago(1), ago(0)]
    assert len(env.publisher.calls) == 1  # the night still ships


def test_counts_stage_stops_at_the_night_deadline(env: Env) -> None:
    add_donor(env)
    store_count(env, DONOR, ago(3))

    def clock() -> float:  # the night's time is used up once the prices (the stage before) are in
        priced = any("appdetails" in str(request.url) for request in env.steam.requests)
        return NIGHT_END + 1 if priced else 0.0

    result = env.run(dbt=ok_dbt, export=stub_export, clock=clock)

    assert result.status == "succeeded"
    assert result.stages["counts"] == {
        "requests": 0,
        "days": 0,
        "behind": 1,
        "stopped": "night deadline",
    }


@dataclass
class FakeEffects:
    """The effects stage's work, replaced: each call returns (or raises) the next outcome."""

    outcomes: list[EffectsOutcome | Exception]
    limits: list[tuple[float, float]] = field(default_factory=list)  # (budget_s, night_end)

    def __call__(
        self,
        engine: Engine,
        *,
        run_id: int,
        now: datetime,
        clock: Callable[[], float],
        budget_s: float,
        night_end: float,
    ) -> EffectsOutcome:
        self.limits.append((budget_s, night_end))
        next_outcome = self.outcomes.pop(0)
        if isinstance(next_outcome, Exception):
            raise next_outcome
        return next_outcome


def test_the_night_counts_the_mentions_before_the_bundle_is_built(env: Env) -> None:
    result = env.run(dbt=ok_dbt, export=stub_export, bundle=fixture_bundle)

    order = list(result.stages["durations_s"])
    assert order.index("dbt") < order.index("mentions") < order.index("bundle")
    counted = result.stages["mentions"]
    # Every complete day both games cover: the 20 days of backfill, today left out.
    assert (counted["days"], counted["reviews"], counted["remaining"]) == (40, 10, 0)
    assert env.rows("SELECT COUNT(*) FROM app.update_mentions")[0][0] == 40


def test_failing_mentions_are_a_warning_and_the_night_publishes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("Invalid object name 'app.update_mentions'")

    monkeypatch.setattr("patchpulse.pipeline.mentions.count_mentions", broken)

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1
    assert result.stages["mentions"]["skipped"].startswith("RuntimeError: Invalid object name")
    (finding,) = env.rows(
        "SELECT severity FROM ops.data_quality_result WHERE check_name = 'mentions_skipped'"
    )
    assert finding.severity == "warn"


def test_no_estimate_is_made_while_no_report_may_name_a_cause(env: Env) -> None:
    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert result.stages["effects"]["skipped"].startswith("reports name no cause")
    assert not env.rows(
        "SELECT * FROM ops.data_quality_result WHERE check_name = 'effects_skipped'"
    )  # a choice, not a fault


def test_effects_failure_is_a_warning_and_the_night_publishes(env: Env) -> None:
    # Review focus 4: the estimates lag a night; the site still goes out.
    effects = FakeEffects([RuntimeError("Invalid object name 'mart.daily_game_sentiment'")])

    result = env.run(dbt=ok_dbt, export=stub_export, effects=effects)

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1
    order = list(result.stages["durations_s"])
    assert order.index("dbt") < order.index("effects") < order.index("index")
    assert result.stages["effects"]["skipped"].startswith("RuntimeError: Invalid object name")
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'effects_skipped'"
    )
    assert finding.severity == "warn"
    assert finding.detail.startswith("RuntimeError")


def test_effects_stage_gets_its_budget_and_the_nights_end(env: Env) -> None:
    # The stage sets its own deadline once its inputs are read (pipeline/effects.py), never past
    # the night's end.
    effects = FakeEffects(
        [EffectsOutcome(estimated=3, written=45, unchanged=1, remaining=0, failed=0)]
    )

    result = env.run(dbt=ok_dbt, export=stub_export, effects=effects, clock=LateClock(600.0))

    assert effects.limits == [(2 * 60, NIGHT_END)]
    assert result.stages["effects"] == {
        "estimated": 3,
        "written": 45,
        "unchanged": 1,
        "remaining": 0,
        "failed": 0,
    }


def test_a_late_night_starts_neither_the_estimates_nor_the_index(env: Env, tmp_path: Path) -> None:
    # Run 91 (23 Dec 2026): dbt ended past the night's end, both stages still read their inputs for
    # minutes, and Azure killed the job before the site went out.
    effects, index = FakeEffects([]), FakeIndex([])

    result = env.run(
        settings=with_qdrant(env.settings, tmp_path),
        dbt=ok_dbt,
        export=stub_export,
        effects=effects,
        index=index,
        clock=LateClock(NIGHT_END),
    )

    assert result.status == "succeeded"
    assert (effects.limits, index.calls) == ([], [])
    late = {"skipped": "no time left tonight"}
    assert (result.stages["effects"], result.stages["index"]) == (late, late)
    findings = env.rows("SELECT check_name, severity FROM ops.data_quality_result")
    assert {("effects_skipped", "warn"), ("index_skipped", "warn")} <= {tuple(f) for f in findings}
    assert env.publisher.alerts == []  # nothing is wrong with Qdrant
    assert len(env.publisher.calls) == 1


def test_effects_stage_is_off_at_a_budget_of_0(env: Env) -> None:
    effects = FakeEffects([])

    result = env.run(
        settings=env.settings.model_copy(update={"effects_budget_minutes": 0}),
        dbt=ok_dbt,
        export=stub_export,
        effects=effects,
    )

    assert result.status == "succeeded"
    assert result.stages["effects"] == {"skipped": "turned off (PP_EFFECTS_BUDGET_MINUTES is 0)"}
    assert effects.limits == []


def test_no_estimate_is_made_while_no_report_names_a_cause(env: Env) -> None:
    result = env.run(dbt=ok_dbt, export=stub_export, effects=None)

    assert result.stages["effects"]["skipped"].startswith("reports name no cause")
    checks = {row.check_name for row in env.rows("SELECT check_name FROM ops.data_quality_result")}
    assert "effects_skipped" not in checks  # nothing went wrong


# Phase 5 (plan Task 12, design D10): the agent's data bundle and the nightly reports.


def fixture_bundle(connection: Connection, *, run_id: int, today: date) -> Bundle:
    """The agent tests' bundle, as if built from tonight's marts (the stubbed dbt builds none)."""
    return replace(make_bundle(), data_version=run_id, built_on=today)


def failing_bundle(connection: Connection, *, run_id: int, today: date) -> Bundle:
    raise RuntimeError("Invalid object name 'mart.daily_aspect_share'")


def with_gemini(settings: Settings, **changes: Any) -> Settings:
    """A key for the reports stage. The spot-check and the online evals would ask Google for real
    with it (and their limiter wait out a minute): they stay off unless a test turns them on."""
    off = {"spotcheck_budget_minutes": 0, "online_eval_budget_minutes": 0}
    return settings.model_copy(
        update={"gemini_api_key": SecretStr("test-gemini-key"), **off, **changes}
    )


def tonight(**counts: int) -> ReportsOutcome:
    values = {"due": 0, "written": 0, "basic": 0, "failed": 0, "remaining": 0}
    values.update(counts)
    return ReportsOutcome(
        due=values["due"],
        written=values["written"],
        basic=values["basic"],
        failed=values["failed"],
        remaining=values["remaining"],
    )


@dataclass
class FakeReports:
    """The reports stage's work, replaced: each call returns (or raises) the next outcome, after
    storing that night's reports from `stores`, if any."""

    outcomes: list[ReportsOutcome | Exception]
    stores: list[list[Report]] = field(default_factory=list)
    bundles: list[Bundle] = field(default_factory=list)
    deadlines: list[float] = field(default_factory=list)

    def __call__(
        self,
        engine: Engine,
        settings: Settings,
        bundle: Bundle,
        *,
        run_id: int,
        steam: Any,
        clock: Callable[[], float],
        deadline: float,
    ) -> ReportsOutcome:
        self.bundles.append(bundle)
        self.deadlines.append(deadline)
        for report in self.stores.pop(0) if self.stores else []:
            with engine.begin() as connection:
                write_report(connection, report, fingerprint="0" * 64, run_id=run_id)
        next_outcome = self.outcomes.pop(0)
        if isinstance(next_outcome, Exception):
            raise next_outcome
        return next_outcome


def reports_only(env: Env, reports: FakeReports, settings: Settings, **changes: Any) -> Any:
    return run_due_reports(
        settings,
        engine=env.engine,
        steam=cast(SteamHttp, None),  # the agent's, which FakeReports replaces
        now=NOW,
        bundle=fixture_bundle,
        reports=reports,
        **changes,
    )


def test_a_reports_run_writes_the_due_reports_and_nothing_else(env: Env) -> None:
    # A new kind of report makes every one due: a night's three minutes write about 25.
    reports = FakeReports([tonight(due=293, written=250, remaining=43)])
    settings = with_gemini(env.settings, reports_budget_minutes=3)

    result = reports_only(env, reports, settings, clock=lambda: 0.0)

    assert (result.stages["reports"]["written"], result.stages["reports"]["remaining"]) == (250, 43)
    assert reports.deadlines == [NIGHT_SECONDS - REPORTS_RESERVE_S]
    assert (env.steam.requests, env.publisher.calls) == ([], [])
    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("reports", "succeeded")


def test_a_reports_run_fails_when_it_cant_write(env: Env) -> None:
    settings = with_gemini(env.settings)

    with pytest.raises(PipelineError, match="RuntimeError: boom"):
        reports_only(env, FakeReports([RuntimeError("boom")]), settings)
    with pytest.raises(SettingsError, match="PP_GEMINI_API_KEY"):
        reports_only(env, FakeReports([]), env.settings)

    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("reports", "failed")


def test_bundle_and_reports_run_after_effects(env: Env) -> None:
    effects = FakeEffects(
        [EffectsOutcome(estimated=1, written=8, unchanged=0, remaining=0, failed=0)]
    )
    reports = FakeReports([tonight(due=2, written=2)])

    result = env.run(
        settings=with_gemini(env.settings),
        dbt=ok_dbt,
        export=stub_export,
        effects=effects,
        bundle=fixture_bundle,
        reports=reports,
    )

    assert result.status == "succeeded"
    order = list(result.stages["durations_s"])
    stages = ["effects", "index", "bundle", "reports", "agent_data", "export", "publish"]
    assert [order.index(name) for name in stages] == sorted(order.index(name) for name in stages)
    (bundle,) = reports.bundles
    assert bundle.data_version == result.run_id
    built = result.stages["bundle"]
    assert (built["games"], built["patches"], built["estimates"]) == (2, 4, 8)
    assert result.stages["reports"] == {
        "due": 2,
        "written": 2,
        "basic": 0,
        "failed": 0,
        "remaining": 0,
    }
    # The API's data: tonight's bundle and the reports with the patch-to-bundle map.
    ((branch, files, version),) = env.publisher.branches
    assert (branch, version) == ("agent-data", result.run_id)
    assert built["bytes"] == len(files["bundle.json.gz"])
    assert load_bundle(files["bundle.json.gz"]) == bundle
    assert json.loads(files["reports.json"]) == {
        "data_version": result.run_id,
        "reports": {},
        "patches": {"p0": "p0", "p1": "p1", "p2": "p1"},
    }
    assert len(env.publisher.calls) == 1


@pytest.mark.parametrize(("past", "built"), [(0, True), (1, False)], ids=["fits", "too late"])
def test_the_bundle_only_starts_if_the_site_can_still_go_out(
    env: Env, past: float, built: bool
) -> None:
    reports = FakeReports([tonight()])

    result = env.run(
        settings=with_gemini(env.settings),
        dbt=ok_dbt,
        export=stub_export,
        bundle=fixture_bundle,
        reports=reports,
        clock=LateClock(NIGHT_END + BUNDLE_GRACE_S + past),
    )

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1
    assert (len(reports.bundles), len(env.publisher.branches)) == ((1, 1) if built else (0, 0))
    if not built:
        assert result.stages["bundle"] == {"skipped": "no time left tonight"}


def test_a_failing_report_is_a_warning_and_the_night_publishes(env: Env) -> None:
    def agent(request: ReportRequest) -> Report:
        if request.horizon == 14:
            raise RuntimeError("the draft step failed")
        return sample_report(str(request.bundle_id), int(request.horizon or 0))

    result = env.run(
        settings=with_gemini(env.settings),
        dbt=ok_dbt,
        export=stub_export,
        bundle=fixture_bundle,
        reports=functools.partial(run_reports, agent=agent),
    )

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1
    assert result.stages["reports"] == {
        "due": 2,
        "written": 1,
        "basic": 0,
        "failed": 1,
        "remaining": 0,
    }
    (finding,) = env.rows(
        "SELECT appid, severity, detail FROM ops.data_quality_result "
        "WHERE check_name = 'report_failed'"
    )
    assert (finding.appid, finding.severity) == (553850, "warn")
    assert finding.detail == "p1-14d: RuntimeError: the draft step failed"
    with env.engine.connect() as connection:
        assert set(latest_reports(connection)) == {("p1", 7)}
    ((_, files, _),) = env.publisher.branches
    shown = json.loads(files["reports.json"])["reports"]
    assert list(shown) == ["p1"]
    assert shown["p1"]["horizon"] == 7
    assert SAMPLE_QUOTE not in files["reports.json"].decode("utf-8")


def test_basic_reports_raise_and_resolve_the_alert(env: Env) -> None:
    # Design D8: a basic report is written without a model. The alert stays open while the site
    # shows one: a night whose budget doesn't reach it leaves the alert open.
    reports = FakeReports(
        [
            tonight(due=3, written=3, basic=2),
            tonight(due=2, written=1, remaining=1),
            tonight(due=1, written=1),
        ],
        stores=[
            [sample_report("p0", 7, basic=True), sample_report("p1", 7, basic=True)],
            [sample_report("p0", 7)],  # p1's report waits for the next night
            [sample_report("p1", 7)],
        ],
    )
    settings = with_gemini(env.settings)

    def night() -> Any:
        return env.run(
            settings=settings,
            dbt=ok_dbt,
            export=stub_export,
            bundle=fixture_bundle,
            reports=reports,
        )

    first = night()

    ((title, body),) = env.publisher.alerts
    assert title == BASIC_REPORTS
    assert f"run {first.run_id}" in body
    assert "2 of the 3 reports" in body
    (finding,) = env.rows(
        "SELECT severity FROM ops.data_quality_result WHERE check_name = 'report_basic'"
    )
    assert finding.severity == "warn"

    night()
    assert env.publisher.resolved == []

    third = night()
    ((resolved, comment),) = env.publisher.resolved
    assert resolved == BASIC_REPORTS
    assert f"run {third.run_id}" in comment
    assert len(env.publisher.alerts) == 1


@pytest.mark.parametrize(
    ("later", "deadline"),
    [(0.0, 3 * 60), (NIGHT_END - 60, NIGHT_END)],
    ids=["early: its own 3 minutes", "late: the night's end"],
)
def test_reports_stage_gets_its_budget_within_the_night(
    env: Env, later: float, deadline: float
) -> None:
    reports = FakeReports([tonight()])

    env.run(
        settings=with_gemini(env.settings),
        dbt=ok_dbt,
        export=stub_export,
        bundle=fixture_bundle,
        reports=reports,
        clock=LateClock(later),
    )

    assert reports.deadlines == [deadline]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"gemini_api_key": None}, "no Gemini key (PP_GEMINI_API_KEY unset)"),
        ({"reports_budget_minutes": 0}, "turned off (PP_REPORTS_BUDGET_MINUTES is 0)"),
    ],
    ids=["no key", "budget 0"],
)
def test_reports_are_skipped_without_a_key_or_a_budget(
    env: Env, changes: dict[str, Any], reason: str
) -> None:
    reports = FakeReports([])

    result = env.run(
        settings=with_gemini(env.settings, **changes),
        dbt=ok_dbt,
        export=stub_export,
        bundle=fixture_bundle,
        reports=reports,
    )

    assert result.status == "succeeded"
    assert result.stages["reports"] == {"skipped": reason}
    assert reports.bundles == []
    ((branch, _, _),) = env.publisher.branches  # the API still gets tonight's bundle
    assert branch == "agent-data"
    assert (env.publisher.alerts, env.publisher.resolved) == ([], [])


def test_a_failing_bundle_is_a_warning_and_the_night_publishes(env: Env) -> None:
    reports = FakeReports([])

    result = env.run(
        settings=with_gemini(env.settings),
        dbt=ok_dbt,
        export=stub_export,
        bundle=failing_bundle,
        reports=reports,
    )

    assert result.status == "succeeded"
    assert result.stages["bundle"]["skipped"].startswith("RuntimeError: Invalid object name")
    assert result.stages["reports"] == {"skipped": "no bundle tonight"}
    assert reports.bundles == []
    assert env.publisher.branches == []  # the API keeps yesterday's data
    assert len(env.publisher.calls) == 1
    (finding,) = env.rows(
        "SELECT severity FROM ops.data_quality_result WHERE check_name = 'bundle_skipped'"
    )
    assert finding.severity == "warn"


def test_the_site_gets_tonights_verdicts(env: Env) -> None:
    export = RecordingExport()

    result = env.run(settings=env.settings, dbt=ok_dbt, export=export, bundle=fixture_bundle)

    ((level,),) = [list(night.values()) for night in export.verdicts]
    assert level in ("clear", "back", "none", "no_data")
    assert list(export.verdicts[0]) == ["p1"]  # whether or not its report is written yet
    assert result.stages["export"]["verdicts"] == 1


def test_failing_verdicts_are_a_warning_and_the_night_publishes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(bundle: Bundle) -> dict[str, Verdict]:
        raise ValueError("no sentence for the doubt x")

    monkeypatch.setattr("patchpulse.agent.store.bundle_verdicts", broken)
    export = RecordingExport()

    result = env.run(dbt=ok_dbt, export=export, bundle=fixture_bundle)

    assert result.status == "succeeded"
    assert export.verdicts == [{}]
    assert len(env.publisher.calls) == 1
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'verdicts_skipped'"
    )
    assert finding.severity == "warn"
    assert finding.detail.startswith("ValueError: no sentence")


# "What players say" (pipeline/said.py), off until it passes its test.


SECTION = Said(
    version=SAID_VERSION,
    points=(Point(text="The game crashes when a mission starts.", share=35, before=4),),
    counted=500,
    total=900,
    counted_before=151,
    total_before=151,
)


@dataclass
class FakeSaid:
    """The step's work, replaced: stores a section for each fall, or raises."""

    error: Exception | None = None
    deadlines: list[float] = field(default_factory=list)

    def __call__(
        self,
        engine: Engine,
        settings: Settings,
        bundle: Bundle,
        verdicts: Mapping[str, Verdict],
        *,
        run_id: int,
        clock: Callable[[], float],
        deadline: float,
    ) -> SaidOutcome:
        self.deadlines.append(deadline)
        if self.error is not None:
            raise self.error
        tonight = falls(bundle, verdicts)
        with engine.begin() as connection:
            for fall in tonight:
                write_said(connection, fall, SECTION, behind={}, run_id=run_id)
        return SaidOutcome(len(tonight), len(tonight), len(tonight), 0, 0, 0)


def always_a_fall(bundle: Bundle) -> dict[str, Verdict]:
    return {"p1": sample_verdict()}


def test_the_site_gets_what_players_say(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("patchpulse.agent.store.bundle_verdicts", always_a_fall)
    export, said = RecordingExport(), FakeSaid()

    result = env.run(
        settings=env.settings.model_copy(update={"said_budget_minutes": 12}),
        dbt=ok_dbt,
        export=export,
        bundle=fixture_bundle,
        said=said,
        clock=LateClock(100.0),
    )

    assert said.deadlines == [100.0 + 12 * 60]
    assert export.said == [{"p1": SECTION}]
    assert result.stages["said"]["written"] == 1
    assert result.stages["export"]["said"] == 1


def test_what_players_say_is_off_by_default(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("patchpulse.agent.store.bundle_verdicts", always_a_fall)
    export, said = RecordingExport(), FakeSaid()

    result = env.run(dbt=ok_dbt, export=export, bundle=fixture_bundle, said=said)

    assert said.deadlines == []
    assert export.said == [{}]
    assert result.stages["said"] == {"skipped": "turned off (PP_SAID_BUDGET_MINUTES is 0)"}


def test_a_failing_said_step_is_a_warning_and_the_stored_sections_stay(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("patchpulse.agent.store.bundle_verdicts", always_a_fall)
    settings = with_gemini(env.settings, said_budget_minutes=12, reports_budget_minutes=0)
    export = RecordingExport()
    arguments = {"settings": settings, "dbt": ok_dbt, "export": export, "bundle": fixture_bundle}

    env.run(**arguments, said=FakeSaid())
    result = env.run(**arguments, said=FakeSaid(RuntimeError("no answer for test-gemini-key")))

    assert result.status == "succeeded"
    assert export.said == [{"p1": SECTION}, {"p1": SECTION}]
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'said_skipped'"
    )
    assert finding.severity == "warn"
    assert finding.detail.startswith("RuntimeError: no answer")
    assert "test-gemini-key" not in finding.detail


def test_a_said_run_writes_the_sections_and_nothing_else(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("patchpulse.agent.store.bundle_verdicts", always_a_fall)
    settings, said = env.settings.model_copy(update={"said_budget_minutes": 12}), FakeSaid()

    result = run_said(
        settings,
        engine=env.engine,
        now=NOW,
        clock=lambda: 0.0,
        bundle=fixture_bundle,
        said=said,
    )

    assert said.deadlines == [NIGHT_SECONDS - SAID_RESERVE_S]  # the whole job, not a night's 12
    assert result.stages["said"]["written"] == 1
    assert (env.steam.requests, env.publisher.calls) == ([], [])
    (run,) = env.rows("SELECT kind, status FROM ops.pipeline_run")
    assert tuple(run) == ("said", "succeeded")
    with pytest.raises(SettingsError, match="turned off"):
        run_said(env.settings, engine=env.engine, now=NOW)


def test_a_failing_reports_stage_is_a_warning_without_secrets(env: Env) -> None:
    settings = with_gemini(env.settings, qdrant_url="https://qdrant.invalid:6333")
    reports = FakeReports(
        [RuntimeError("search failed at https://qdrant.invalid:6333 with key test-gemini-key")]
    )

    result = env.run(
        settings=settings, dbt=ok_dbt, export=stub_export, bundle=fixture_bundle, reports=reports
    )

    assert result.status == "succeeded"
    skipped = result.stages["reports"]["skipped"]
    assert skipped.startswith("RuntimeError: search failed")
    assert "qdrant.invalid" not in skipped
    assert "test-gemini-key" not in skipped
    (finding,) = env.rows(
        "SELECT severity, detail FROM ops.data_quality_result WHERE check_name = 'reports_skipped'"
    )
    assert finding.severity == "warn"
    assert "qdrant.invalid" not in finding.detail
    assert len(env.publisher.branches) == 1  # the bundle and the stored reports still go out
    assert (env.publisher.alerts, env.publisher.resolved) == ([], [])


SECRET_DETAIL = "failed at https://qdrant.invalid:6333 with key test-gemini-key"


def leaky_bundle(connection: Connection, *, run_id: int, today: date) -> Bundle:
    raise RuntimeError(f"bundle read {SECRET_DETAIL}")


def test_bundle_and_agent_data_failures_keep_secrets_out(env: Env) -> None:
    # The review's minor 8: a stage's error can carry the cluster's URL or a key.
    settings = with_gemini(env.settings, qdrant_url="https://qdrant.invalid:6333")
    first = env.run(settings=settings, dbt=ok_dbt, export=stub_export, bundle=leaky_bundle,
                    reports=FakeReports([]))  # fmt: skip
    env.publisher.branch_error = f"push {SECRET_DETAIL}"
    second = env.run(settings=settings, dbt=ok_dbt, export=stub_export, bundle=fixture_bundle,
                     reports=FakeReports([]))  # fmt: skip

    details = [first.stages["bundle"]["skipped"], second.stages["agent_data"]["skipped"]]
    details += [r.detail for r in env.rows(
        "SELECT detail FROM ops.data_quality_result "
        "WHERE check_name IN ('bundle_skipped', 'agent_data_skipped')"
    )]  # fmt: skip
    assert len(details) == 4
    assert all("qdrant.invalid" not in d and "test-gemini-key" not in d for d in details)


# Run 41 (31 Oct 2026): Azure SQL was briefly unavailable after dbt, as mssql-python reports it.
UNAVAILABLE = (
    "Driver Error: Syntax error or access violation; DDBC Error: [Microsoft][SQL Server]Database "
    "'patchpulse' on server 'sql-patchpulse' is not currently available.  Please retry the "
    "connection later."
)


def unrecordable(*args: Any, **kwargs: Any) -> None:
    raise ProgrammingError("UPDATE ops.pipeline_run", None, Exception(UNAVAILABLE))


def test_a_failed_run_is_reported_even_when_it_cant_be_recorded(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run 41's failure couldn't be written to ops.pipeline_run either, and that error replaced
    # it: no GitHub issue was opened.
    monkeypatch.setattr(runner, "finish_run", unrecordable)

    with pytest.raises(PipelineError, match="dbt build failed"):
        env.run(dbt=failing_dbt, export=stub_export)

    ((_, status, error),) = env.publisher.reports
    assert status == "failed"
    assert error is not None
    assert "dbt build failed" in error
    assert "the run couldn't be recorded: ProgrammingError" in error


def test_a_run_that_cant_be_recorded_is_reported_as_failed(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "finish_run", unrecordable)

    with pytest.raises(PipelineError, match="the run couldn't be recorded"):
        env.run(dbt=ok_dbt, export=stub_export)

    assert len(env.publisher.calls) == 1  # the site still went out
    ((_, status, error),) = env.publisher.reports
    assert status == "failed"
    assert error is not None
    assert error.startswith("the run couldn't be recorded: ProgrammingError")


@dataclass
class FlakyDbt:
    """dbt failing with each message in turn, then succeeding."""

    failures: list[str]
    calls: int = 0

    def __call__(self, args: Any, **_: Any) -> DbtResult:
        self.calls += 1
        if self.failures:
            return DbtResult(1, {"error": 1}, [self.failures.pop(0)])
        return DbtResult(0, {"success": 1})


@dataclass
class Sleeps:
    waits: list[float] = field(default_factory=list)

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


TRANSIENT_DBT = f"model.patchpulse.daily_game_sentiment: Database Error: {UNAVAILABLE}"


def test_dbt_is_tried_again_after_a_transient_database_error(env: Env) -> None:
    dbt, sleeps = FlakyDbt([TRANSIENT_DBT]), Sleeps()

    result = env.run(dbt=dbt, export=stub_export, sleep=sleeps)

    assert result.status == "succeeded"
    assert dbt.calls == 2
    assert sleeps.waits == [DBT_RETRY_WAIT_S]
    assert result.stages["dbt"] == {"success": 1}
    assert result.stages["dbt_retried"] == TRANSIENT_DBT


def test_dbt_is_not_tried_again_after_other_failures(env: Env) -> None:
    sleeps = Sleeps()
    dbt = FlakyDbt(["model.patchpulse.fact_review: boom"])

    with pytest.raises(PipelineError, match="dbt build failed"):
        env.run(dbt=dbt, export=stub_export, sleep=sleeps)

    assert dbt.calls == 1
    assert sleeps.waits == []


def test_dbt_is_tried_again_only_once(env: Env) -> None:
    sleeps = Sleeps()
    dbt = FlakyDbt([TRANSIENT_DBT, TRANSIENT_DBT])

    with pytest.raises(PipelineError, match="dbt build failed"):
        env.run(dbt=dbt, export=stub_export, sleep=sleeps)

    assert dbt.calls == 2
    assert sleeps.waits == [DBT_RETRY_WAIT_S]


# The patch-history fix (4 Nov 2026): the nightly pages back to each game's start.


def every_three_hours(env: Env, count: int = 200) -> list[tuple[str, datetime]]:
    """Official posts for GAME_A every 3 hours back from a day ago (25.9 days in all), titled so
    rules-v1 says `other`: the newest 100 reach 13.4 days back, short of BACKFILL_START."""
    posts = [(f"h{i}", NOW - timedelta(days=1, hours=3 * i)) for i in range(count)]
    for gid, at in posts:
        env.steam.add_news(GAME_A, gid, f"Community update {gid}", at, tags=())
    return posts


def history_requests(env: Env) -> list[str]:
    return [
        url
        for url in (str(request.url) for request in env.steam.requests)
        if "GetNewsForApp" in url and "enddate=" in url
    ]


def stored_gids(env: Env, appid: int) -> set[str]:
    return {r.gid for r in env.rows(f"SELECT gid FROM raw.steam_news WHERE appid = {appid}")}


def news_stage(env: Env) -> dict[str, int]:
    *_, last = env.rows("SELECT stages FROM ops.pipeline_run ORDER BY run_id")
    stage: dict[str, int] = json.loads(last.stages)["news"]
    return stage


def test_stored_posts_are_reclassified_when_steam_is_down(env: Env) -> None:
    # A classifier version bump (rules-v2, 8 Nov 2026) relabels every stored post once, at the
    # stage's start and from the database alone: core.fact_patch inner-joins the current
    # version's labels, so a post left without one would drop out of the patch list.
    stress = "Community Update #31 - Patch 8 Stress Test - Register Now!"
    env.steam.add_news(GAME_A, "931", stress, NOW - timedelta(days=3), tags=())
    env.run(export=stub_export)
    with env.engine.begin() as connection:  # as rules-v1 left them: the stress test a patch
        connection.execute(text("DELETE FROM raw.news_classification"))
        connection.execute(
            text(
                "INSERT INTO raw.news_classification (gid, classifier_version, patch_type, "
                "is_treatment_candidate, [rule], ambiguous, run_id) "
                "SELECT gid, 'rules-v1', 'patch', 1, 'patch_signal', 0, 1 FROM raw.steam_news"
            )
        )
    env.steam.news_failing.add(GAME_A)

    with pytest.raises(PipelineError, match=str(GAME_A)):
        env.run(export=stub_export)

    stored = env.rows("SELECT COUNT(*) FROM raw.steam_news")[0][0]
    current = env.rows(
        f"SELECT COUNT(*) FROM raw.news_classification WHERE classifier_version = "
        f"'{CLASSIFIER_VERSION}'"
    )[0][0]
    assert (stored, current) == (2, 2)
    assert news_stage(env)["reclassified"] == 2
    candidates = {r.gid: r.is_treatment_candidate for r in env.rows(
        "SELECT gid, is_treatment_candidate FROM core.fact_patch"
    )}  # fmt: skip
    assert candidates == {"900": True, "931": False}

    env.steam.news_failing.clear()
    env.run(dbt=ok_dbt, export=stub_export)

    assert news_stage(env)["reclassified"] == 0


def test_the_night_reads_its_posts_for_events_and_older_ones_once(env: Env) -> None:
    # An older post stored before the finder existed, and one of tonight's.
    old = "[p]Our game's price will increase on May 5.[/p]"
    env.run(dbt=ok_dbt, export=stub_export)
    with env.engine.begin() as connection:
        connection.execute(text("DELETE FROM raw.news_event"))
        connection.execute(
            text(
                "INSERT INTO raw.steam_news (gid, appid, title, url, contents, published_at, "
                "feedname, feedlabel, tags, first_seen_run_id, last_seen_run_id) VALUES "
                "('old', :appid, 'News', '', :body, '2024-05-01', "
                "'steam_community_announcements', '', '[]', 1, 1)"
            ),
            {"appid": GAME_A, "body": old},
        )
    name = env.rows(f"SELECT name FROM raw.game WHERE appid = {GAME_A}")[0][0]
    env.steam.add_news(GAME_A, "932", f"{name} Free Weekend Live Now", NOW - timedelta(days=1))

    first = env.run(dbt=ok_dbt, export=stub_export)
    second = env.run(dbt=ok_dbt, export=stub_export)

    assert (first.stages["events"]["older"], second.stages["events"]["older"]) == (1, 0)
    assert first.stages["events"]["posts"] == second.stages["events"]["posts"] + 1
    stored = {r.gid: json.loads(r.events) for r in env.rows(
        "SELECT gid, events FROM raw.news_event"
    )}  # fmt: skip
    assert [e["kind"] for e in stored["932"]] == ["free_days"]
    assert len(stored) == first.stages["events"]["posts"]
    order = list(first.stages["durations_s"])
    assert order.index("news") < order.index("events") < order.index("dbt")


def test_failing_events_are_a_warning_and_the_night_publishes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("Invalid object name 'raw.news_event'")

    monkeypatch.setattr("patchpulse.pipeline.events.read_events", broken)

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert len(env.publisher.calls) == 1
    assert result.stages["events"]["skipped"].startswith("RuntimeError: Invalid object name")
    (finding,) = env.rows(
        "SELECT severity FROM ops.data_quality_result WHERE check_name = 'events_skipped'"
    )
    assert finding.severity == "warn"


def test_news_history_pages_back_to_the_backfill_start(env: Env) -> None:
    posts = every_three_hours(env)

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    since_start = {gid for gid, at in posts if at.date() >= BACKFILL_START}
    assert len(since_start) > 100  # more than the latest page holds
    assert since_start <= stored_gids(env, GAME_A)
    assert news_stage(env)["history_pages"] == 1
    assert not [url for url in history_requests(env) if f"appid={GAME_B}" in url]


def test_news_history_stops_once_it_reaches_the_start(env: Env) -> None:
    every_three_hours(env)
    env.run(dbt=ok_dbt, export=stub_export)
    asked = len(history_requests(env))

    env.run(dbt=ok_dbt, export=stub_export)

    assert asked == 1
    assert len(history_requests(env)) == asked
    assert news_stage(env)["history_pages"] == 0


def test_a_failing_history_page_keeps_the_night(env: Env) -> None:
    posts = every_three_hours(env)
    env.steam.news_history_status = 503

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"  # GAME_A wasn't failed: that fails the run
    stored = stored_gids(env, GAME_A)
    assert len(stored) == 100  # the latest page only (the fixture's patch post "900" is one)
    assert "h0" in stored
    assert not {gid for gid, at in posts if at.date() < BACKFILL_START} & stored
    assert news_stage(env)["history_failed"] == 1

    env.steam.news_history_status = None
    env.run(dbt=ok_dbt, export=stub_export)

    assert {gid for gid, at in posts if at.date() >= BACKFILL_START} <= stored_gids(env, GAME_A)


def test_a_basic_report_of_a_vanished_bundle_doesnt_hold_the_alert(env: Env) -> None:
    # A bundle gone from tonight's data isn't on the site, so its basic report can't keep the
    # alert open (the patch-history fix, 4 Nov 2026).
    reports = FakeReports(
        [tonight(due=1, written=1, basic=1), tonight(due=1, written=1)],
        stores=[
            [sample_report("p1", 7, basic=True), sample_report("p9", 7, basic=True)],
            [sample_report("p1", 7)],
        ],
    )
    settings = with_gemini(env.settings)

    def night() -> Any:
        return env.run(
            settings=settings,
            dbt=ok_dbt,
            export=stub_export,
            bundle=fixture_bundle,
            reports=reports,
        )

    night()
    assert len(env.publisher.alerts) == 1

    second = night()

    ((resolved, comment),) = env.publisher.resolved
    assert resolved == BASIC_REPORTS
    assert f"run {second.run_id}" in comment


def test_a_rate_limited_history_page_doesnt_fail_the_other_games(env: Env) -> None:
    # A 429 refuses the run's later Steam requests; history comes after every game's latest
    # posts, so it costs only history and the stages after it (the final review, 4 Nov 2026).
    every_three_hours(env)
    env.steam.add_news(GAME_B, "950", "Patch 2.0.1", NOW - timedelta(days=3))
    env.steam.news_history_status = 429

    result = env.run(dbt=ok_dbt, export=stub_export)

    assert result.status == "succeeded"
    assert "950" in stored_gids(env, GAME_B)
    assert news_stage(env)["history_failed"] == 2  # GAME_B's history wasn't asked: refused


def test_news_history_fetches_the_rest_of_the_start_day(env: Env) -> None:
    # The latest page ends on the backfill start day at 15:00; a patch posted at 09:00 that
    # day is a treatment candidate too, so history still asks (the final review, 4 Nov 2026).
    for i in range(98):  # with the fixture's "900", 99 posts newer than the start day
        env.steam.add_news(GAME_A, f"h{i}", f"Community update {i}",
                           NOW - timedelta(days=1, hours=3 * i), tags=())  # fmt: skip
    start = datetime.combine(BACKFILL_START, time(), UTC)
    env.steam.add_news(
        GAME_A, "start-15h", "Community update", start + timedelta(hours=15), tags=()
    )
    env.steam.add_news(GAME_A, "start-9h", "Patch 1.0.1", start + timedelta(hours=9))
    env.steam.add_news(GAME_A, "before", "Community update", start - timedelta(hours=12), tags=())

    env.run(dbt=ok_dbt, export=stub_export)

    assert {"start-15h", "start-9h"} <= stored_gids(env, GAME_A)
    assert news_stage(env)["history_pages"] == 1


# --- Phase 7 Task 8: the monitoring stages and the retrain request -------------------------------


@dataclass
class FakeStage:
    """A monitoring stage replaced: records its deadline, returns or raises `result`."""

    result: Any
    deadlines: list[float] = field(default_factory=list)
    runs: list[Any] = field(default_factory=list)

    def __call__(self, *args: Any, deadline: float, **kwargs: Any) -> Any:
        self.deadlines.append(deadline)
        if len(args) > 2:  # the online evals get the night's scored runs
            self.runs.append(args[2])
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def monitoring(
    *, spot: Any = None, monitor: Any = None, online: Any = None
) -> dict[str, FakeStage]:
    from patchpulse.pipeline.monitor import MonitorOutcome
    from patchpulse.pipeline.online_eval import OnlineOutcome
    from patchpulse.pipeline.spotcheck import SpotcheckOutcome

    return {
        "spotcheck": FakeStage(spot or SpotcheckOutcome(100, 100, 0, None)),
        "monitor": FakeStage(monitor or MonitorOutcome(ran=True)),
        "online_eval": FakeStage(online or OnlineOutcome(0, 0, False)),
    }


def test_the_new_stages_run_in_order(env: Env) -> None:
    stages = monitoring()
    result = env.run(dbt=ok_dbt, export=stub_export, **stages)

    assert result.status == "succeeded"
    order = list(result.stages["durations_s"])
    names = ["score", "dbt", "index", "monitor", "reports", "online_eval", "export"]
    assert [order.index(n) for n in names] == sorted(order.index(n) for n in names)
    assert result.stages["spotcheck"] == {
        "drawn": 100,
        "labeled": 100,
        "refused": 0,
        "stopped": None,
    }


@pytest.mark.parametrize("failing", ["spotcheck", "monitor", "online_eval"])
def test_a_failing_monitoring_stage_is_a_warning_and_the_night_succeeds(
    env: Env, failing: str
) -> None:
    stages = monitoring()
    stages[failing].result = RuntimeError("PP_GEMINI_API_KEY=test-gemini-key broke")
    settings = with_gemini(env.settings, spotcheck_budget_minutes=4, online_eval_budget_minutes=2)
    result = env.run(settings=settings, dbt=ok_dbt, export=stub_export, **stages)

    assert result.status == "succeeded"
    assert "skipped" in result.stages[failing]
    assert "test-gemini-key" not in json.dumps(result.stages)
    checks = {r[0] for r in env.rows("SELECT check_name FROM ops.data_quality_result")}
    assert f"{failing}_failed" in checks
    assert len(env.publisher.calls) == 1


def test_each_new_stage_stops_at_its_budget(env: Env) -> None:
    stages = monitoring()
    env.run(dbt=ok_dbt, export=stub_export, clock=lambda: 0.0, **stages)

    assert stages["spotcheck"].deadlines == [6 * 60]
    assert stages["monitor"].deadlines == [2 * 60]


def test_the_reports_stage_record_never_holds_its_runs(env: Env) -> None:
    from patchpulse.agent.graph import RunRecord
    from patchpulse.agent.tools import Trace
    from patchpulse.pipeline.reports import ScoredRun

    record = RunRecord(
        sample_report("p1", 7), None, [], None, Trace(retrieved={1: "secret review"}), False
    )
    night = replace(tonight(due=1, written=1), runs=(ScoredRun("p1-7d", record, "t1"),))
    stages = monitoring()
    result = env.run(
        settings=with_gemini(env.settings, online_eval_budget_minutes=2), dbt=ok_dbt,
        export=stub_export, bundle=fixture_bundle, reports=FakeReports([night]), **stages,
    )  # fmt: skip

    assert "runs" not in result.stages["reports"]
    assert "secret review" not in json.dumps(result.stages, default=str)
    (runs,) = stages["online_eval"].runs
    assert [r.report_id for r in runs] == ["p1-7d"]


def test_the_spotcheck_is_skipped_without_a_teacher(env: Env) -> None:
    settings = with_gemini(env.settings, gemini_api_key=None, spotcheck_budget_minutes=4)

    result = env.run(settings=settings, dbt=ok_dbt, export=stub_export)

    assert result.stages["spotcheck"] == {"skipped": "no teacher (PP_GEMINI_API_KEY unset)"}


def test_retrain_reason() -> None:
    from patchpulse.pipeline.runner import retrain_reason

    day = date(2026, 11, 23)
    assert retrain_reason(today=day, new_drift=True, last_request=day) == "drift"
    assert retrain_reason(today=day, new_drift=False, last_request=date(2026, 11, 1)) is None
    assert retrain_reason(today=day, new_drift=False, last_request=date(2026, 10, 30)) == "monthly"
    assert retrain_reason(today=day, new_drift=False, last_request=None) == "monthly"


def test_a_lasting_drift_asks_for_a_retrain_once(env: Env) -> None:
    from patchpulse.pipeline.monitor import MonitorOutcome

    env.run(
        dbt=ok_dbt,
        export=stub_export,
        **monitoring(monitor=MonitorOutcome(ran=True, new_drift=True)),
    )
    env.run(
        dbt=ok_dbt,
        export=stub_export,
        **monitoring(monitor=MonitorOutcome(ran=True, new_drift=False)),
    )

    reasons = [payload["reason"] for _, payload, _ in env.publisher.dispatches]
    assert reasons == ["drift"]  # the monthly request is covered by the drift one this month


def storing_a_breach(engine: Engine, *args: Any, run_id: int, today: date, **_: Any) -> Any:
    """The monitor stage, as far as SQL sees it: a stored week whose language mix breaches."""
    from patchpulse.monitoring.store import MetricRow, write_metrics
    from patchpulse.pipeline.monitor import MonitorOutcome, week_window

    start, end = week_window(today)
    row = MetricRow("drift", "language_psi", "week", start, end, 9.0, None, None, 1000)
    with engine.begin() as connection:
        write_metrics(connection, [row], run_id=run_id)
    return MonitorOutcome(ran=True, new_drift=True)


def test_a_drift_request_lost_to_a_failed_night_is_asked_the_next_night(env: Env) -> None:
    # Final review I1 (18 Nov): the new drift lived only in memory, so a night that failed after
    # storing the week never asked, and the next night saw a lasting drift.
    from patchpulse.pipeline.monitor import MonitorOutcome

    env.steam.failing.add(GAME_B)
    with pytest.raises(PipelineError):
        env.run(dbt=ok_dbt, export=stub_export, **(monitoring() | {"monitor": storing_a_breach}))
    assert env.publisher.dispatches == []

    env.steam.failing.discard(GAME_B)
    quiet = monitoring(monitor=MonitorOutcome(ran=False, skipped="not due"))
    env.run(dbt=ok_dbt, export=stub_export, **quiet)
    pp_retrain_decides(env.engine)
    env.run(dbt=ok_dbt, export=stub_export, **quiet)

    reasons = [payload["reason"] for _, payload, _ in env.publisher.dispatches]
    assert reasons == ["drift"]


def pp_retrain_decides(engine: Engine) -> None:
    """pp-retrain's last step (models/retrain.py): its decision, after the request it answered."""
    from patchpulse.monitoring.store import MetricRow, write_metrics

    row = MetricRow("retrain", "decision.keep", "run", NOW.date(), NOW.date(), 0.0, None, None, 9)
    with engine.begin() as connection:
        write_metrics(connection, [row], run_id=None)


def test_a_drift_request_that_got_no_decision_is_asked_once_more(env: Env) -> None:
    # 19 Nov: retrain.yml refuses a second pp-retrain within 12 hours, and the nightly had already
    # recorded the request, so a drift found that close to a retrain was never asked about again.
    # Once more only: a pp-retrain that keeps failing would spend the SQL allowance every night.
    from patchpulse.pipeline.monitor import MonitorOutcome

    env.run(dbt=ok_dbt, export=stub_export, **(monitoring() | {"monitor": storing_a_breach}))
    quiet = monitoring(monitor=MonitorOutcome(ran=False, skipped="not due"))
    env.run(dbt=ok_dbt, export=stub_export, **quiet)
    env.run(dbt=ok_dbt, export=stub_export, **quiet)

    reasons = [payload["reason"] for _, payload, _ in env.publisher.dispatches]
    assert reasons == ["drift", "drift"]


def test_the_request_is_sent_after_publish_and_only_on_success(env: Env) -> None:
    from patchpulse.pipeline.monitor import MonitorOutcome

    drifting = MonitorOutcome(ran=True, new_drift=True)
    result = env.run(dbt=ok_dbt, export=stub_export, **monitoring(monitor=drifting))
    ((event, payload, published),) = env.publisher.dispatches
    assert (event, payload) == ("retrain-requested", {"reason": "drift", "run_id": result.run_id})
    assert published == 1  # after the night's publish

    env.steam.failing.add(GAME_B)  # a failed night asks for nothing
    with pytest.raises(PipelineError):
        env.run(dbt=ok_dbt, export=stub_export, **monitoring(monitor=drifting))
    assert len(env.publisher.dispatches) == 1


def test_the_export_adds_the_monitoring_file(env: Env) -> None:
    # Phase 7 Task 15 (design D10): the Monitoring page's data, published with the rest.
    env.run()
    second = env.run()

    files = env.publisher.calls[-1][0]
    monitoring = json.loads(files["monitoring.json"])
    assert monitoring["schema_version"] == 1
    # The night being exported is still running: the page shows the nights before it.
    assert [r["run_id"] for r in monitoring["pipeline"]] == [second.run_id - 1]
    assert monitoring["champion"]["family"] == "s0"


def test_a_failing_monitoring_file_costs_only_the_file(env: Env) -> None:
    def broken(connection: Any, *, generated_at: datetime) -> bytes:
        raise RuntimeError("monitoring broke")

    result = env.run(monitoring_file=broken)

    assert result.status == "succeeded"
    files = env.publisher.calls[-1][0]
    assert "monitoring.json" not in files
    assert "index.json" in files
    checks = [r[0] for r in env.rows("SELECT check_name FROM ops.data_quality_result")]
    assert "monitoring_export_failed" in checks
