"""The nightly run (spec §5, plan Decision 3): ingest → classify → score → dbt → index → export →
publish.

1. Start an ops.pipeline_run; its id is the data_version.
2. Upsert the games from config/games.yaml.
3. Per tracked game: reviews in the incremental window (the last 3 days to now); then news for
   every game, comparison games too, classified. A game that fails is recorded and skipped; the
   others carry on. Then the events (ADR-030): free days, going free to play and new prices, read
   in the tracked games' own posts (pipeline/events.py). A failure is an `events_skipped` warning,
   and the reports keep what was read before.
4. Prices for every tracked game, in batches. Then the comparison games' review counts per day
   (Phase 4, design D4): the days after each one's last stored or seeded day through yesterday,
   at most 4 a night. If Steam stops answering, the stage stops with a `counts_stopped` warning
   and the night goes on.
5. Backfill: history older than each game's coverage, newest first, round-robin across games
   until the time budget runs out, so every game's history fills in together. If Steam stops
   answering (a rate limit), backfill stops for the night with a warning; the run still succeeds.
6. Score (Phase 2, design D8): aspect scores from the champion in PP_MODEL_DIR for each review's
   latest version not yet scored by it, newest first, within PP_SCORE_BUDGET_MINUTES. No model
   is an INFO line; a model that won't load or a scoring error is a `scoring_skipped` warning,
   and the night goes on without fresh aspects.
   After a change of taxonomy, a night that finds reviews still scored only in the old one builds
   everything but the two aspect tables, then stops there with a `topics_pending` warning and an
   alert: the site and the API keep the last complete night. The night after the last of them is
   scored rebuilds both tables (dbt's `rebuild_aspects`) and goes on as usual.
   The teacher's spot-check (Phase 7, design D3) starts here and runs beside step 7: it mostly
   waits for the labeller, within PP_SPOTCHECK_BUDGET_MINUTES. A failure is a warning.
7. dbt build (models and data tests). One that fails on a transient Azure SQL error runs once
   more after DBT_RETRY_WAIT_S. Only if it succeeds is each healthy game's coverage advanced, so
   a failed night leaves no gap: the next one re-reads from the old watermark.
   Then the mentions (ADR-030): how many reviews of each finished day mention an update, newest days
   first, for at most MENTIONS_BUDGET_S (pipeline/mentions.py). A failure is a `mentions_skipped`
   warning: until a day is counted, the reports around it don't say how many mention one.
8. Effects (Phase 4, design D10): estimate the patch bundles whose window has ended or whose
   inputs changed, newest first, for PP_EFFECTS_BUDGET_MINUTES once its inputs are read
   (pipeline/effects.py); what's left waits a night. A budget of 0, or `names_causes: false` in
   config/causal.yaml (no report names a cause, so nothing reads an estimate), is an INFO line; any
   failure is an `effects_skipped` warning, the stored estimates stay as they were, and the night
   goes on.
9. Index (Phase 3, design D5): keep the Qdrant collection in step with core.review_index within
   PP_INDEX_BUDGET_MINUTES, reconcile the counts per game and day, and check that a search
   answers (pipeline/indexing.py). No PP_QDRANT_URL or PP_ENCODER_DIR, or a budget of 0, is an
   INFO line. Any failure is an `index_skipped` warning and an alert ("Qdrant unreachable" when
   Qdrant didn't answer); counts more than 0.5% apart are a `qdrant_mismatch` warning and an
   alert. A clean night closes all three alerts. The night goes on either way.
10. Bundle (Phase 5, design D2): the agent's aggregates-only data, built from the marts. A
    failure is a `bundle_skipped` warning; the reports wait a night and the API keeps yesterday's.
11. Reports (Phase 5, design D10): write the due reports, newest first, within
    PP_REPORTS_BUDGET_MINUTES (pipeline/reports.py), after the index so tonight's reviews are
    searchable. No PP_GEMINI_API_KEY, or a budget of 0, is an INFO line; a failure is a
    `reports_skipped` warning. Basic reports (no model answered) are a `report_basic` warning and
    an alert, closed by a night that leaves no basic report shown.
    Then every update's verdict from tonight's bundle (a failure there is a `verdicts_skipped`
    warning, and the site keeps the verdicts its reports were written with).
12. Said: "What players say" on each clear fall that has none yet, latest first, within
    PP_SAID_BUDGET_MINUTES (pipeline/said.py). A budget of 0 is an INFO line, and the site shows
    none; any failure is a `said_skipped` warning, and the site shows the sections already stored.
13. Publish the agent's data to the orphan `agent-data` branch for the API: the bundle and the
    reports each bundle shows. A failure is an `agent_data_skipped` warning.
14. Export the site JSON and publish it; purge raw payloads older than 30 days; finish the run.
15. Report the outcome to the publisher (in Azure: a GitHub issue on failure, closed by the next
    success). A failure to report is logged and never changes the run's own result. A run that
    can't be recorded in ops.pipeline_run (the database gone for good mid-run) is still reported,
    as failed.

A night that runs late skips steps 8 and 9 once its budgeted time is over (NIGHT_RESERVE_S before
the job's end), and steps 10 to 13 from BUNDLE_GRACE_S later: each is a warning, and the site still
goes out before Azure stops the job.

Raw data is committed page by page, so what was fetched is kept even when a later stage fails.

`run_history` is the nightly's step 5 alone, for a new game's history: started by hand, back to
back, between two nights. It spends the job's whole time on Steam and changes nothing on the site.
`run_score` is step 6 alone, in the same way: a new model scores the whole history in a few runs
instead of a week of nights. `run_index_only` is step 9 alone, for what follows: each review scored
again is a change to the search index. `run_due_reports` is steps 10 and 11 alone: a new kind of
report makes every one due, and a night writes about 25. `run_said` is step 12 alone, for the first
sections of the falls already on the site: a night has room for one or two.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from sqlalchemy import Connection, Engine

from patchpulse.config import Settings, SettingsError, scrub_secrets
from patchpulse.db.engine import is_transient_text
from patchpulse.export.site import AspectModel, build_site_export, read_aspect_model
from patchpulse.ingest.coverage import Coverage, Windows, advance, plan_windows
from patchpulse.ingest.day_counts import fetch_day_counts
from patchpulse.ingest.games import GAMES_FILE, Game, load_games
from patchpulse.ingest.http import SteamError, SteamHttp, SteamUnavailableError
from patchpulse.ingest.load import (
    last_count_days,
    oldest_official_post,
    purge_raw_pages,
    read_coverage,
    record_dq,
    record_page,
    store_day_counts,
    stored_news_without,
    upsert_classifications,
    upsert_games,
    upsert_news,
    upsert_prices,
    upsert_reviews,
    write_coverage,
)
from patchpulse.ingest.models import NewsItem
from patchpulse.ingest.news import NewsFetch, fetch_news, fetch_news_history
from patchpulse.ingest.patches import CLASSIFIER_VERSION, classify
from patchpulse.ingest.prices import PriceFetch, fetch_prices
from patchpulse.ingest.reviews import ReviewPage, StopReason, fetch_review_pages
from patchpulse.pipeline.dbt import DbtResult, run_dbt
from patchpulse.pipeline.runs import finish_run, start_run
from patchpulse.pipeline.taxonomy_switch import scored_in_old_taxonomy_only, switch_pending

if TYPE_CHECKING:
    from patchpulse.agent.bundle import Bundle
    from patchpulse.agent.said import Said
    from patchpulse.agent.verdict import Verdict
    from patchpulse.pipeline.effects import EffectsOutcome
    from patchpulse.pipeline.indexing import IndexOutcome
    from patchpulse.pipeline.reports import ReportsOutcome
    from patchpulse.pipeline.said import SaidOutcome

log = logging.getLogger("patchpulse.pipeline")

# Older official posts asked for a game a night until its news reaches its backfill start: two
# pages reach 1 Oct 2024 for every tracked game (the 4 Nov 2026 probe).
NEWS_HISTORY_PAGES = 2

RAW_RETENTION = timedelta(days=30)
# A night has a few days to count, in seconds. The two years of history, about 3 million reviews,
# take what this allows each night until they're done.
MENTIONS_BUDGET_S = 180
# Days a comparison game's counts may catch up a night: one request a day, so 30 games behind by
# weeks cost at most 120 requests (~5 minutes at the pipeline's pace) and close the gap in a few
# nights; a game up to date costs one.
COUNT_DAYS_A_NIGHT = 4
# Stored posts relabelled per statement batch after a classifier version bump.
RECLASSIFY_CHUNK = 1_000
# pp-nightly's replicaTimeout (infra/modules/jobs.bicep; a guard test keeps them equal). The
# budgeted stages (backfill, score, effects, index) stop at NIGHT_SECONDS - NIGHT_RESERVE_S,
# whatever their own budgets, and effects and index don't start after it: a killed job takes the
# night's export and publish with it, as run 91 did (23 Dec 2026, dbt 1,141 s after three games'
# history arrived). Measured 9-21 Dec with 12 games: the job's start before the run's clock 90 s,
# the index's last batch and reconciliation up to ~110 s, bundle through publish up to 350 s
# (outside the reports' and online evals' own budgets), with room for 15 games. 60 minutes since
# "What players say", whose big falls take about 13 to count (ADR-017 amendment, 27 Dec 2026).
NIGHT_SECONDS = 3_600
NIGHT_RESERVE_S = 720
JOB_START_S = 90
LAST_STAGES_S = 420  # bundle through publish
# The bundle may start this long after the night's end; later, the site goes out without it.
BUNDLE_GRACE_S = NIGHT_RESERVE_S - JOB_START_S - LAST_STAGES_S
# A history run has nothing to do after its download but record it: this covers the job's start
# (about 90 s before the run's clock) and the last page.
HISTORY_RESERVE_S = 240
REPORTS_RESERVE_S = 240  # the same, and the last report
SCORE_RESERVE_S = 240  # the same, and the last page of scores
SAID_RESERVE_S = 240
INDEX_RESERVE_S = 360  # the same, and its last batch and reconciliation (up to ~110 s)
# dbt meeting a transient Azure SQL error (one a failover or a resume can give) runs once more
# after this pause; its adapter retries a failed connection only seconds apart, and not at all
# when mssql-python calls 40613 a ProgrammingError, as it does.
DBT_RETRY_WAIT_S = 60.0
# The index stage's alerts (design D5): one GitHub issue per title.
OUT_OF_SYNC = "Qdrant out of sync"
INDEX_SKIPPED = "index stage skipped"
QDRANT_UNREACHABLE = "Qdrant unreachable"
MISMATCH_LIMIT = 0.005
# The reports stage's alert (Phase 5, design D8): reports written without a model.
BASIC_REPORTS = "Basic reports published"
# A change of taxonomy: the site waits until every review is scored in the new one.
TOPICS_PENDING = "Site waiting for the new topics"
ASPECT_TABLES = ("bridge_review_aspect", "daily_aspect_share")  # dbt models
REBUILD_ASPECTS = ("--vars", "{rebuild_aspects: true}")


class PipelineError(RuntimeError):
    """The run failed; ops.pipeline_run has the details."""


class Publisher(Protocol):
    def publish(self, files: Mapping[str, bytes], *, data_version: int) -> None: ...

    def publish_branch(
        self, branch: str, files: Mapping[str, bytes], *, data_version: int
    ) -> None: ...

    def report(self, *, run_id: int, status: str, error: str | None) -> None: ...

    def alert(self, *, title: str, body: str, label: str = ...) -> None: ...

    def resolve(self, *, title: str, comment: str, label: str = ...) -> None: ...

    def dispatch(self, event: str, payload: Mapping[str, Any]) -> None: ...


class NoPublisher:
    """Local runs: the export is built but not pushed anywhere."""

    def publish(self, files: Mapping[str, bytes], *, data_version: int) -> None:
        log.info("publish skipped (local run): %d files, data_version %d", len(files), data_version)

    def publish_branch(self, branch: str, files: Mapping[str, bytes], *, data_version: int) -> None:
        log.info("publish to %s skipped (local run): %d files", branch, len(files))

    def report(self, *, run_id: int, status: str, error: str | None) -> None:
        log.info("run %d %s (not reported: local run)", run_id, status)

    def alert(self, *, title: str, body: str, label: str = "alert") -> None:
        log.warning("alert (not raised: local run): %s: %s", title, body)

    def resolve(self, *, title: str, comment: str, label: str = "alert") -> None:
        log.info("alert resolved (local run): %s", title)

    def dispatch(self, event: str, payload: Mapping[str, Any]) -> None:
        log.info("dispatch skipped (local run): %s %s", event, dict(payload))


class DbtRunner(Protocol):
    def __call__(
        self, args: Sequence[str], *, settings: Settings, target_path: Path
    ) -> DbtResult: ...


class IndexStage(Protocol):
    """The index stage's work: pipeline.indexing.run_index, or a fake in tests."""

    def __call__(
        self,
        engine: Engine,
        settings: Settings,
        *,
        run_id: int,
        health_appid: int,
        clock: Callable[[], float],
        deadline: float,
    ) -> IndexOutcome: ...


class EffectsStage(Protocol):
    """The effects stage's work: pipeline.effects.run_effects, or a fake in tests."""

    def __call__(
        self,
        engine: Engine,
        *,
        run_id: int,
        now: datetime,
        clock: Callable[[], float],
        budget_s: float,
        night_end: float,
    ) -> EffectsOutcome: ...


class BundleBuilder(Protocol):
    """Builds the agent's data bundle: agent.bundle.build_bundle, or a fake in tests."""

    def __call__(self, connection: Connection, *, run_id: int, today: date) -> Bundle: ...


class ReportsStage(Protocol):
    """The reports stage's work: pipeline.reports.run_reports, or a fake in tests."""

    def __call__(
        self,
        engine: Engine,
        settings: Settings,
        bundle: Bundle,
        *,
        run_id: int,
        steam: SteamHttp,
        clock: Callable[[], float],
        deadline: float,
    ) -> ReportsOutcome: ...


class SaidStage(Protocol):
    """pipeline.said.write_sections, or a fake in tests."""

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
    ) -> SaidOutcome: ...


class Exporter(Protocol):
    def __call__(
        self,
        connection: Connection,
        *,
        data_version: int,
        generated_at: datetime,
        aspect_model: AspectModel | None = None,
        verdicts: Mapping[str, Verdict] | None = None,
        said: Mapping[str, Said] | None = None,
    ) -> dict[str, bytes]: ...


@dataclass(frozen=True)
class RunResult:
    run_id: int
    status: str
    stages: dict[str, Any]


class _Run:
    """The state of one run: counters for ops.pipeline_run.stages and per-game failures."""

    def __init__(self, engine: Engine, run_id: int, salt: str, *, night_end: float) -> None:
        self.engine = engine
        self.run_id = run_id
        self.salt = salt
        self.night_end = night_end
        self.stages: dict[str, Any] = {"durations_s": {}}
        self.errors: dict[int, str] = {}
        self.posts: list[NewsItem] = []  # tonight's news, for the events stage
        # Phase 7: the reports written tonight with their run records (for the online evals,
        # never stored), and whether the drift stage opened a new drift issue.
        self.scored: tuple[Any, ...] = ()
        self.new_drift = False

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.monotonic()
        yield
        self.stages["durations_s"][name] = round(time.monotonic() - started, 1)
        log.info("stage %s done in %.1f s", name, self.stages["durations_s"][name])

    def deadline(self, budget_s: float, clock: Callable[[], float]) -> float:
        """A budgeted stage's deadline: its own budget from now, but never past the night's end."""
        return min(clock() + budget_s, self.night_end)

    def fail_game(self, appid: int, error: Exception) -> None:
        self.errors[appid] = f"{appid}: {type(error).__name__}: {error}"
        log.warning("game %d failed: %s", appid, error)
        with self.engine.begin() as connection:
            record_dq(
                connection,
                run_id=self.run_id,
                check="game_failed",
                appid=appid,
                severity="error",
                detail=str(error),
            )

    def store_page(self, page: ReviewPage, counters: dict[str, int]) -> None:
        """Commit one page of reviews and its data-quality findings."""
        appid = page.raw.appid
        with self.engine.begin() as connection:
            record_page(connection, page.raw, run_id=self.run_id)
            counters["new_versions"] += upsert_reviews(connection, page.records, run_id=self.run_id)
            for check, detail in (
                ("schema_drift", ", ".join(sorted(page.drift))),
                ("invalid_review", f"{page.invalid} unusable review(s)" if page.invalid else ""),
                (
                    "cursor_repeat",
                    "Steam repeated a cursor" if page.next_stop is StopReason.CURSOR_REPEAT else "",
                ),
            ):
                if detail:
                    record_dq(
                        connection,
                        run_id=self.run_id,
                        check=check,
                        appid=appid,
                        severity="warn",
                        detail=detail,
                    )
        counters["pages"] += 1
        counters["reviews"] += len(page.records)


@contextmanager
def _beside(work: Callable[[], None]) -> Iterator[None]:
    """Run `work` in a thread while the body runs. Both have ended when this exits, whether the
    body raised or not, so no stage outlives the run it belongs to."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="beside") as pool:
        task = pool.submit(work)
        yield
    task.result()


def run_nightly(
    settings: Settings,
    *,
    engine: Engine,
    steam: SteamHttp,
    now: datetime,
    publisher: Publisher,
    target_root: Path,
    games_file: Path = GAMES_FILE,
    dbt: DbtRunner = run_dbt,
    export: Exporter = build_site_export,
    clock: Callable[[], float] = time.monotonic,
    index: IndexStage | None = None,
    effects: EffectsStage | None = None,
    bundle: BundleBuilder | None = None,
    reports: ReportsStage | None = None,
    sleep: Callable[[float], None] = time.sleep,
    spotcheck: Callable[..., Any] | None = None,
    monitor: Callable[..., Any] | None = None,
    online_eval: Callable[..., Any] | None = None,
    monitoring_file: Callable[..., bytes] | None = None,
    said: SaidStage | None = None,
) -> RunResult:
    """`index`, `effects`, `bundle`, `reports` and `said` replace those stages' work in tests; by
    default each is imported when needed."""
    if settings.author_hash_salt is None:
        raise SettingsError("missing or invalid settings: PP_AUTHOR_HASH_SALT")
    night_end = clock() + NIGHT_SECONDS - NIGHT_RESERVE_S
    with engine.begin() as connection:
        run_id = start_run(connection, kind="nightly", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, settings.author_hash_salt.get_secret_value(), night_end=night_end)
    log.info("nightly run %d started", run_id)
    try:
        _run_stages(
            run,
            settings,
            steam,
            now,
            publisher,
            target_root,
            games_file,
            dbt,
            export,
            clock,
            index,
            effects,
            bundle,
            reports,
            sleep,
            spotcheck,
            monitor,
            online_eval,
            monitoring_file,
            said,
        )
    except Exception as error:
        unrecorded = _finish(run, "failed", str(error))
        detail = str(error) if unrecorded is None else f"{error}; {unrecorded}"
        _report(publisher, run_id, "failed", detail)
        if isinstance(error, PipelineError):
            raise
        raise PipelineError(f"run {run_id} failed: {error}") from error

    status = "failed" if run.errors else "succeeded"
    error_text = "; ".join(run.errors.values()) or None
    unrecorded = _finish(run, status, error_text)
    if unrecorded is not None:
        status, error_text = "failed", "; ".join(filter(None, (unrecorded, error_text)))
    log.info("nightly run %d %s", run_id, status)
    _report(publisher, run_id, status, error_text)
    if status == "succeeded":
        _request_retrain(run, publisher, now.date())
    if unrecorded is not None:
        raise PipelineError(f"run {run_id}: {error_text}")
    if run.errors:
        raise PipelineError(f"run {run_id}: {len(run.errors)} game(s) failed: {error_text}")
    return RunResult(run_id, status, run.stages)


def run_due_reports(
    settings: Settings,
    *,
    engine: Engine,
    steam: SteamHttp,
    now: datetime,
    clock: Callable[[], float] = time.monotonic,
    bundle: BundleBuilder | None = None,
    reports: ReportsStage | None = None,
) -> RunResult:
    """Write the reports that are due until the job's time runs out; the next night puts them on
    the site, and rewrites any that came out basic (Google's free quota is about 1,000 answers a
    day, two or three a report)."""
    if settings.gemini_api_key is None:
        raise SettingsError("the reports need PP_GEMINI_API_KEY: the models that write them")
    with engine.begin() as connection:
        run_id = start_run(connection, kind="reports", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, "", night_end=clock() + NIGHT_SECONDS - REPORTS_RESERVE_S)
    log.info("reports run %d started", run_id)
    whole_run = settings.model_copy(update={"reports_budget_minutes": NIGHT_SECONDS // 60})
    with run.stage("bundle"):
        built, _, run.stages["bundle"] = _bundle(run, bundle, now, settings, clock)
    with run.stage("reports"):
        run.stages["reports"] = _reports(
            run, whole_run, NoPublisher(), reports, built, steam, clock
        )
    error = run.stages["reports"].get("skipped")
    unrecorded = _finish(run, "failed" if error else "succeeded", error)
    if error or unrecorded:
        raise PipelineError(f"reports run {run_id} failed: {error or unrecorded}")
    log.info("reports run %d succeeded: %d left", run_id, run.stages["reports"]["remaining"])
    return RunResult(run_id, "succeeded", run.stages)


def run_history(
    settings: Settings,
    *,
    engine: Engine,
    steam: SteamHttp,
    now: datetime,
    games_file: Path = GAMES_FILE,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Download the tracked games' missing history until the job's time runs out, and record how far
    each got. Nothing is rebuilt, estimated or published, and an open failure issue stays the
    nightly's to close. Don't start one that a night would overlap: both would ask Steam at once."""
    if settings.author_hash_salt is None:
        raise SettingsError("missing or invalid settings: PP_AUTHOR_HASH_SALT")
    night_end = clock() + NIGHT_SECONDS - HISTORY_RESERVE_S
    with engine.begin() as connection:
        run_id = start_run(connection, kind="history", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, settings.author_hash_salt.get_secret_value(), night_end=night_end)
    log.info("history run %d started", run_id)
    try:
        _download_history(run, settings, steam, now, games_file, clock)
    except Exception as error:
        _finish(run, "failed", str(error))
        raise PipelineError(f"history run {run_id} failed: {error}") from error
    status = "failed" if run.errors else "succeeded"
    error_text = "; ".join(run.errors.values()) or None
    unrecorded = _finish(run, status, error_text)
    if unrecorded is not None or error_text is not None:
        raise PipelineError(f"history run {run_id}: {unrecorded or error_text}")
    log.info("history run %d succeeded", run_id)
    return RunResult(run_id, status, run.stages)


def run_score(
    settings: Settings, *, engine: Engine, clock: Callable[[], float] = time.monotonic
) -> RunResult:
    """Score reviews with the champion until the job's time runs out or none is left. Nothing else
    changes: the next night builds the site from the scores."""
    if settings.model_dir is None:
        raise SettingsError("scoring needs PP_MODEL_DIR: the champion")
    with engine.begin() as connection:
        run_id = start_run(connection, kind="score", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, "", night_end=clock() + NIGHT_SECONDS - SCORE_RESERVE_S)
    log.info("score run %d started", run_id)
    whole_run = settings.model_copy(update={"score_budget_minutes": NIGHT_SECONDS // 60})
    with run.stage("score"):
        run.stages["score"] = _score(run, whole_run, clock)
    error = run.stages["score"].get("skipped")
    unrecorded = _finish(run, "failed" if error else "succeeded", error)
    if error or unrecorded:
        raise PipelineError(f"score run {run_id} failed: {error or unrecorded}")
    log.info("score run %d succeeded: %d left", run_id, run.stages["score"]["remaining"])
    return RunResult(run_id, "succeeded", run.stages)


def run_index_only(
    settings: Settings,
    *,
    engine: Engine,
    games_file: Path = GAMES_FILE,
    clock: Callable[[], float] = time.monotonic,
    index: IndexStage | None = None,
) -> RunResult:
    """Bring the search index up to date with core.review_index until the job's time runs out or
    nothing is left. Nothing else changes, and its alerts stay the nightly's to open and close.
    Don't start one that a night would overlap: both would write the same points."""
    if not settings.qdrant_url or settings.encoder_dir is None:
        raise SettingsError("the index needs PP_QDRANT_URL and PP_ENCODER_DIR")
    games = load_games(games_file)
    health = next((game for game in games if game.tracked), games[0]).appid
    with engine.begin() as connection:
        run_id = start_run(connection, kind="index", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, "", night_end=clock() + NIGHT_SECONDS - INDEX_RESERVE_S)
    log.info("index run %d started", run_id)
    whole_run = settings.model_copy(
        update={"index_budget_minutes": NIGHT_SECONDS // 60, "reports_budget_minutes": 0}
    )
    with run.stage("index"):
        run.stages["index"] = _index(run, whole_run, NoPublisher(), index, health, clock)
    error = run.stages["index"].get("skipped")
    unrecorded = _finish(run, "failed" if error else "succeeded", error)
    if error or unrecorded:
        raise PipelineError(f"index run {run_id} failed: {error or unrecorded}")
    log.info("index run %d succeeded: %d left", run_id, run.stages["index"]["remaining"])
    return RunResult(run_id, "succeeded", run.stages)


def run_said(
    settings: Settings,
    *,
    engine: Engine,
    now: datetime,
    clock: Callable[[], float] = time.monotonic,
    bundle: BundleBuilder | None = None,
    said: SaidStage | None = None,
) -> RunResult:
    """Write the sections of "What players say" that are due until the job's time runs out; the next
    night puts them on the site. Google's free tier has about 9,000 answers a day: a dozen falls."""
    if settings.said_budget_minutes <= 0:
        raise SettingsError("the section is turned off: PP_SAID_BUDGET_MINUTES is 0")
    with engine.begin() as connection:
        run_id = start_run(connection, kind="said", image_version=os.environ.get("APP_VERSION"))
    run = _Run(engine, run_id, "", night_end=clock() + NIGHT_SECONDS - SAID_RESERVE_S)
    log.info("said run %d started", run_id)
    whole_run = settings.model_copy(update={"said_budget_minutes": NIGHT_SECONDS // 60})
    with run.stage("bundle"):
        built, _, run.stages["bundle"] = _bundle(run, bundle, now, settings, clock)
    verdicts = _verdicts(run, built, settings)
    with run.stage("said"):
        run.stages["said"], _ = _said(run, whole_run, said, built, verdicts, clock)
    error = run.stages["said"].get("skipped")
    unrecorded = _finish(run, "failed" if error else "succeeded", error)
    if error or unrecorded:
        raise PipelineError(f"said run {run_id} failed: {error or unrecorded}")
    log.info("said run %d succeeded: %d left", run_id, run.stages["said"]["remaining"])
    return RunResult(run_id, "succeeded", run.stages)


def _download_history(
    run: _Run,
    settings: Settings,
    steam: SteamHttp,
    now: datetime,
    games_file: Path,
    clock: Callable[[], float],
) -> None:
    games = load_games(games_file, today=now.date())
    with run.engine.begin() as connection:
        upsert_games(connection, games, run_id=run.run_id)
        plans = {g.appid: _plan(connection, g, now) for g in games if g.tracked}
    unfinished = [g for g in games if g.tracked and plans[g.appid][1].backfill is not None]
    with run.stage("reviews"):
        # A game never seen needs its last days first: its history starts where they end.
        counters = {"pages": 0, "reviews": 0, "new_versions": 0}
        for game in unfinished:
            previous, windows = plans[game.appid]
            if previous is None:
                _fetch_window(run, steam, game, windows.incremental, counters)
        run.stages["reviews"] = counters
    with run.stage("backfill"):
        whole_run = settings.model_copy(update={"backfill_budget_minutes": NIGHT_SECONDS // 60})
        reached = _backfill(run, whole_run, steam, unfinished, plans, clock)
    with run.engine.begin() as connection:
        for game in unfinished:
            if game.appid in run.errors:
                continue
            previous, windows = plans[game.appid]
            coverage = advance(previous, windows, backfill_reached=reached.get(game.appid))
            if previous is not None:  # the new reviews are the next night's, from its watermark
                coverage = replace(coverage, covered_to=previous.covered_to)
            write_coverage(connection, game.appid, coverage, run_id=run.run_id)
            log.info(
                "game %d: history from %s (goal %s)",
                game.appid,
                coverage.covered_from.date(),
                game.backfill_start,
            )


def _fetch_window(
    run: _Run,
    steam: SteamHttp,
    game: Game,
    window: tuple[datetime, datetime],
    counters: dict[str, int],
) -> None:
    """Every review of one game in `window`; a game Steam refuses is recorded and skipped."""
    start, end = window
    try:
        for page in fetch_review_pages(steam, game.appid, start=start, end=end, salt=run.salt):
            run.store_page(page, counters)
    except SteamError as error:
        run.fail_game(game.appid, error)


def _finish(run: _Run, status: str, error: str | None) -> str | None:
    """Record the run's end in ops.pipeline_run; why it couldn't be recorded, if it couldn't (the
    engine has already waited out a transient outage). Never raises: the run must still be
    reported, or nobody hears of a night the database took down (run 41, 31 Oct 2026)."""
    try:
        with run.engine.begin() as connection:
            finish_run(connection, run.run_id, status=status, stages=run.stages, error=error)
    except Exception as failure:
        log.error("could not record run %d as %s: %s", run.run_id, status, failure)
        return f"the run couldn't be recorded: {type(failure).__name__}: {failure}"
    return None


def _report(publisher: Publisher, run_id: int, status: str, error: str | None) -> None:
    try:
        publisher.report(run_id=run_id, status=status, error=error)
    except Exception as failure:  # reporting must never change the run's result
        log.error("could not report run %d (%s): %s", run_id, status, failure)


def _run_stages(
    run: _Run,
    settings: Settings,
    steam: SteamHttp,
    now: datetime,
    publisher: Publisher,
    target_root: Path,
    games_file: Path,
    dbt: DbtRunner,
    export: Exporter,
    clock: Callable[[], float],
    index: IndexStage | None,
    effects: EffectsStage | None,
    bundle: BundleBuilder | None,
    reports: ReportsStage | None,
    sleep: Callable[[float], None],
    spotcheck: Callable[..., Any] | None = None,
    monitor: Callable[..., Any] | None = None,
    online_eval: Callable[..., Any] | None = None,
    monitoring_file: Callable[..., bytes] | None = None,
    said: SaidStage | None = None,
) -> None:
    games = load_games(games_file, today=now.date())
    # Comparison games (Phase 4) get news and daily counts only: no reviews, prices or coverage.
    tracked = [g for g in games if g.tracked]
    with run.engine.begin() as connection:
        upsert_games(connection, games, run_id=run.run_id)
        plans = {g.appid: _plan(connection, g, now) for g in tracked}

    with run.stage("reviews"):
        counters = {"pages": 0, "reviews": 0, "new_versions": 0}
        for game in tracked:
            _fetch_window(run, steam, game, plans[game.appid][1].incremental, counters)
        run.stages["reviews"] = counters

    with run.stage("news"):
        news = {"items": 0, "new": 0, "history_pages": 0, "history_failed": 0}
        news["reclassified"] = _reclassify(run)
        for game in games:
            if game.appid in run.errors:
                continue
            try:
                fetched = fetch_news(steam, game.appid)
            except SteamError as error:
                run.fail_game(game.appid, error)
                continue
            _store_news(run, fetched, news)
        # History after every game's latest posts: a 429 refuses the run's later requests, and
        # it may cost history and the stages after it, never a game's latest posts.
        for game in games:
            if game.appid not in run.errors:
                _news_history(run, steam, game, news)
        run.stages["news"] = news

    with run.stage("events"):
        run.stages["events"] = _events(run, tracked, settings)

    with run.stage("prices"):
        try:
            prices = fetch_prices(steam, [g.appid for g in tracked])
        except SteamError as error:
            # A missing day of prices is a gap in one snapshot, not a reason to lose the night.
            run.stages["prices"] = {"ok": 0, "error": f"{type(error).__name__}: {error}"}
            with run.engine.begin() as connection:
                record_dq(
                    connection,
                    run_id=run.run_id,
                    check="prices_unavailable",
                    appid=None,
                    severity="warn",
                    detail=str(error),
                )
        else:
            _store_prices(run, prices, now)

    with run.stage("counts"):
        donors = [g for g in games if g.donor]
        run.stages["counts"] = _counts(run, steam, donors, now, clock)

    with run.stage("backfill"):
        reached = _backfill(run, settings, steam, tracked, plans, clock)

    with run.stage("score"):
        run.stages["score"] = _score(run, settings, clock)

    def check_labels() -> None:
        with run.stage("spotcheck"):
            run.stages["spotcheck"] = _spotcheck(run, settings, publisher, spotcheck, now, clock)

    # Side by side: one after the other they took 24 of a night's 45 minutes with 15 games, and
    # the estimates, the index and the reports got no time (run 96, 27 Dec 2026).
    with _beside(check_labels), run.stage("dbt"):
        waiting, build = _taxonomy_switch(run)
        target_path = target_root / f"run-{run.run_id}"
        result = dbt(build, settings=settings, target_path=target_path)
        if not result.ok and is_transient_text(" ".join(result.failures)):
            first = " | ".join(result.failures)[:500]
            log.warning(
                "dbt build met a transient database error; trying again in %.0f s",
                DBT_RETRY_WAIT_S,
            )
            sleep(DBT_RETRY_WAIT_S)
            run.stages["dbt_retried"] = first
            result = dbt(build, settings=settings, target_path=target_path)
        run.stages["dbt"] = result.counts
        run.stages["dbt_slowest_s"] = result.slowest
        if result.slowest:
            nodes = (f"{node} {seconds:.0f} s" for node, seconds in result.slowest.items())
            log.info("dbt's slowest: %s", ", ".join(nodes))
        if not result.ok:
            raise PipelineError("dbt build failed: " + " | ".join(result.failures)[:3000])
        if build[-1] == REBUILD_ASPECTS[-1]:
            comment = f"Nightly run {run.run_id}: every review is scored in the new topics."
            _resolve(publisher, title=TOPICS_PENDING, comment=comment)

    with run.engine.begin() as connection:
        for game in tracked:
            if game.appid in run.errors:
                continue
            previous, windows = plans[game.appid]
            coverage = advance(previous, windows, backfill_reached=reached.get(game.appid))
            write_coverage(connection, game.appid, coverage, run_id=run.run_id)

    if waiting:
        _wait_for_topics(run, publisher, waiting)
        _purge(run, now)
        return

    with run.stage("mentions"):
        run.stages["mentions"] = _mentions(run, settings, now, clock)

    with run.stage("effects"):
        run.stages["effects"] = _effects(run, settings, effects, now, clock)

    with run.stage("index"):
        health = (tracked or games)[0].appid
        run.stages["index"] = _index(run, settings, publisher, index, health, clock)

    with run.stage("monitor"):
        run.stages["monitor"] = _monitor(run, settings, publisher, monitor, now, clock)

    with run.stage("bundle"):
        agent_bundle, dumped, run.stages["bundle"] = _bundle(run, bundle, now, settings, clock)

    with run.stage("reports"):
        run.stages["reports"] = _reports(
            run, settings, publisher, reports, agent_bundle, steam, clock
        )

    with run.stage("online_eval"):
        run.stages["online_eval"] = _online_eval(run, settings, publisher, online_eval, now, clock)

    verdicts = _verdicts(run, agent_bundle, settings)
    with run.stage("said"):
        run.stages["said"], shown = _said(run, settings, said, agent_bundle, verdicts, clock)

    with run.stage("agent_data"):
        run.stages["agent_data"] = _agent_data(run, publisher, agent_bundle, dumped, settings)

    with run.stage("export"):
        with run.engine.connect() as connection:
            files = export(
                connection,
                data_version=run.run_id,
                generated_at=now,
                aspect_model=read_aspect_model(settings.model_dir),
                verdicts=verdicts,
                said=shown,
            )
        monitoring = _monitoring_file(run, settings, monitoring_file, now)
        if monitoring is not None:
            files = {**files, MONITORING_FILE: monitoring}
        run.stages["export"] = {
            "files": len(files),
            "verdicts": len(verdicts),
            "said": len(shown),
        }

    with run.stage("publish"):
        publisher.publish(files, data_version=run.run_id)
    _purge(run, now)


def _purge(run: _Run, now: datetime) -> None:
    with run.engine.begin() as connection:
        run.stages["purged_pages"] = purge_raw_pages(connection, older_than=now - RAW_RETENTION)


def _taxonomy_switch(run: _Run) -> tuple[str, list[str]]:
    """Why the site must wait tonight ("" when it needn't), and the dbt command that fits. Only a
    change of taxonomy makes either unusual."""
    with run.engine.connect() as connection:
        if not switch_pending(connection):
            return "", ["build"]
        left = scored_in_old_taxonomy_only(connection)
    if "skipped" in run.stages["score"]:  # nothing says the new model works
        waiting = "the reviews couldn't be scored tonight"
    elif left:
        waiting = f"{left} reviews are scored in the old topics only"
    else:
        log.info("every review is scored in the new topics: rebuilding the aspect tables")
        return "", ["build", *REBUILD_ASPECTS]
    return waiting, ["build", "--exclude", *ASPECT_TABLES]


def _wait_for_topics(run: _Run, publisher: Publisher, reason: str) -> None:
    """End a night whose aspects would mix two taxonomies without touching the site."""
    run.stages["waiting"] = reason
    _warn(run, "topics_pending", reason)
    _alert(
        publisher,
        title=TOPICS_PENDING,
        body=(
            f"Nightly run {run.run_id}: {reason}. Tonight's reviews are stored, but the site, the "
            "reports and the search index stay as the last complete night left them. "
            "`patchpulse-pipeline score` scores the rest between two nights; the night that finds "
            "none left closes this issue."
        ),
    )


def _score(run: _Run, settings: Settings, clock: Callable[[], float]) -> dict[str, Any]:
    """The score stage's record for ops.pipeline_run.stages; never raises."""
    if settings.model_dir is None:
        log.info("scoring skipped: no model (PP_MODEL_DIR unset)")
        return {"skipped": "no model (PP_MODEL_DIR unset)"}
    try:
        # Imported here: scoring needs the `scoring` group, which an older image may lack.
        from patchpulse.models.artifact import load_scorer
        from patchpulse.pipeline.scoring import score_reviews

        stats = score_reviews(
            run.engine,
            load_scorer(settings.model_dir),
            run_id=run.run_id,
            budget_s=max(0.0, run.deadline(settings.score_budget_minutes * 60, clock) - clock()),
            clock=clock,
        )
    except Exception as error:  # aspects lag a night; ingest, dbt and the site go on
        detail = f"{type(error).__name__}: {error}"
        log.warning("scoring skipped: %s", detail)
        with run.engine.begin() as connection:
            record_dq(
                connection,
                run_id=run.run_id,
                check="scoring_skipped",
                appid=None,
                severity="warn",
                detail=detail,
            )
        return {"skipped": detail[:500]}
    return asdict(stats)


def _events(run: _Run, tracked: Sequence[Game], settings: Settings) -> dict[str, Any]:
    """The events stage's record for ops.pipeline_run.stages; never raises."""
    try:
        from patchpulse.pipeline.events import read_events

        names = {g.appid: g.name for g in tracked}
        return dict(read_events(run.engine, posts=run.posts, names=names, run_id=run.run_id))
    except Exception as error:  # the reports keep what was read before; the site goes on
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "events_skipped", detail)
        return {"skipped": detail[:500]}


def _mentions(
    run: _Run, settings: Settings, now: datetime, clock: Callable[[], float]
) -> dict[str, Any]:
    """The mentions stage's record for ops.pipeline_run.stages; never raises."""
    try:
        from patchpulse.pipeline.mentions import count_mentions

        outcome = count_mentions(
            run.engine,
            run_id=run.run_id,
            today=now.date(),
            clock=clock,
            deadline=run.deadline(MENTIONS_BUDGET_S, clock),
        )
    except Exception as error:  # those days' verdicts wait a night; the site goes on
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "mentions_skipped", detail)
        return {"skipped": detail[:500]}
    return asdict(outcome)


def _effects(
    run: _Run,
    settings: Settings,
    effects: EffectsStage | None,
    now: datetime,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The effects stage's record for ops.pipeline_run.stages; never raises."""
    if settings.effects_budget_minutes <= 0:
        reason = "turned off (PP_EFFECTS_BUDGET_MINUTES is 0)"
        log.info("effects stage skipped: %s", reason)
        return {"skipped": reason}
    try:
        if effects is None:
            # Imported here: the stage needs the `causal` group, which an older image may lack.
            from patchpulse.causal.config import read_causal_config
            from patchpulse.pipeline.effects import run_effects

            if not read_causal_config().names_causes:
                reason = "reports name no cause (names_causes in config/causal.yaml)"
                log.info("effects stage skipped: %s", reason)
                return {"skipped": reason}
            effects = run_effects
        if clock() >= run.night_end:  # reading its inputs alone takes minutes
            return _too_late(run, "effects_skipped")
        outcome = effects(
            run.engine,
            run_id=run.run_id,
            now=now,
            clock=clock,
            budget_s=settings.effects_budget_minutes * 60,
            night_end=run.night_end,
        )
    except Exception as error:  # the estimates lag a night; the stored ones and the site go on
        detail = f"{type(error).__name__}: {error}"
        log.warning("effects stage skipped: %s", detail)
        with run.engine.begin() as connection:
            record_dq(
                connection,
                run_id=run.run_id,
                check="effects_skipped",
                appid=None,
                severity="warn",
                detail=detail,
            )
        return {"skipped": detail[:500]}
    return asdict(outcome)


def _too_late(run: _Run, check: str) -> dict[str, Any]:
    """The record of a stage that waits a night so that the site still goes out."""
    reason = "no time left tonight"
    _warn(run, check, reason)
    return {"skipped": reason}


def _warn(run: _Run, check: str, detail: str) -> None:
    log.warning("%s: %s", check, detail)
    with run.engine.begin() as connection:
        record_dq(
            connection, run_id=run.run_id, check=check, appid=None, severity="warn", detail=detail
        )


def _bundle(
    run: _Run,
    builder: BundleBuilder | None,
    now: datetime,
    settings: Settings,
    clock: Callable[[], float],
) -> tuple[Bundle | None, bytes, dict[str, Any]]:
    """The agent's bundle, its gzip file and the stage's record; never raises."""
    if clock() > run.night_end + BUNDLE_GRACE_S:
        return None, b"", _too_late(run, "bundle_skipped")
    try:
        # Imported here: the bundle needs the `causal` group, which an older image may lack.
        from patchpulse.agent.bundle import build_bundle, dump_bundle

        with run.engine.connect() as connection:
            built = (builder or build_bundle)(connection, run_id=run.run_id, today=now.date())
        dumped = dump_bundle(built)
    except Exception as error:  # the reports wait a night; the API keeps yesterday's data
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "bundle_skipped", detail)
        return None, b"", {"skipped": detail[:500]}
    record = {
        "games": len(built.games),
        "patches": sum(len(g.patches) for g in built.games),
        "estimates": sum(len(g.estimates) for g in built.games),
        "bytes": len(dumped),
    }
    return built, dumped, record


def _basic_shown(run: _Run, bundle: Bundle | None) -> int | None:
    """How many of the reports the site shows (tonight's bundles', when there's a bundle) are
    basic; None when they can't be read."""
    try:
        from patchpulse.agent.bundle import current_bundles
        from patchpulse.agent.store import latest_reports, shown_reports

        current = None if bundle is None else current_bundles(bundle)
        with run.engine.connect() as connection:
            stored = latest_reports(connection)
        return sum(r.basic for r in shown_reports(stored, current).values())
    except Exception as error:
        log.warning("could not read the stored reports: %s", error)
        return None


def _reports(
    run: _Run,
    settings: Settings,
    publisher: Publisher,
    reports: ReportsStage | None,
    bundle: Bundle | None,
    steam: SteamHttp,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The reports stage's record for ops.pipeline_run.stages; never raises."""
    if bundle is None:
        reason = "no bundle tonight"
    elif settings.gemini_api_key is None:
        reason = "no Gemini key (PP_GEMINI_API_KEY unset)"
    elif settings.reports_budget_minutes <= 0:
        reason = "turned off (PP_REPORTS_BUDGET_MINUTES is 0)"
    else:
        reason = ""
    if reason or bundle is None:
        log.info("reports stage skipped: %s", reason)
        return {"skipped": reason}
    try:
        if reports is None:
            # Imported here: the stage needs the `agent` group, which an older image may lack.
            from patchpulse.pipeline.reports import run_reports

            reports = run_reports
        outcome = reports(
            run.engine,
            settings,
            bundle,
            run_id=run.run_id,
            steam=steam,
            clock=clock,
            deadline=run.deadline(settings.reports_budget_minutes * 60, clock),
        )
    except Exception as error:  # the reports wait a night; the stored ones and the site go on
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "reports_skipped", detail)
        return {"skipped": detail[:500]}
    ran = outcome.due - outcome.remaining
    if outcome.basic:
        summary = f"{outcome.basic} of the {ran} reports run tonight are basic"
        _warn(run, "report_basic", summary)
        _alert(
            publisher,
            title=BASIC_REPORTS,
            body=(
                f"Nightly run {run.run_id}: {summary}: no model answered (the Gemini free tier's "
                "daily quota, an outage, or a missing or wrong key), so they carry fixed claims "
                "from the core evidence and a template summary. They are due again the next "
                f"night. Details: `ops.data_quality_result` (report_basic, run {run.run_id}) and "
                "the pp-nightly logs. A night that leaves no basic report on the site closes this "
                "issue."
            ),
        )
    elif _basic_shown(run, bundle) == 0:
        _resolve(
            publisher,
            title=BASIC_REPORTS,
            comment=f"Nightly run {run.run_id}: every report on the site was written by a model.",
        )
    run.scored = outcome.runs
    return {k: v for k, v in vars(outcome).items() if k != "runs"}


def _agent_data(
    run: _Run, publisher: Publisher, bundle: Bundle | None, dumped: bytes, settings: Settings
) -> dict[str, Any]:
    """Publish the bundle and the shown reports for the API; never raises."""
    if bundle is None:
        return {"skipped": "no bundle tonight"}
    try:
        from patchpulse.agent.bundle import AGENT_BRANCH, BUNDLE_FILE, REPORTS_FILE
        from patchpulse.agent.store import latest_reports
        from patchpulse.pipeline.reports import reports_file

        with run.engine.connect() as connection:
            stored = latest_reports(connection)
        files = {
            BUNDLE_FILE: dumped,
            REPORTS_FILE: reports_file(bundle, stored, data_version=run.run_id),
        }
        publisher.publish_branch(AGENT_BRANCH, files, data_version=run.run_id)
    except Exception as error:  # the API keeps yesterday's data
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "agent_data_skipped", detail)
        return {"skipped": detail[:500]}
    return {"files": len(files), "bytes": sum(len(content) for content in files.values())}


def _verdicts(run: _Run, bundle: Bundle | None, settings: Settings) -> dict[str, Verdict]:
    """Every update's verdict from tonight's bundle; never raises. Without one the site keeps the
    verdicts its reports were written with."""
    if bundle is None:
        return {}
    try:
        from patchpulse.agent.store import bundle_verdicts

        began = time.monotonic()
        verdicts = bundle_verdicts(bundle)
    except Exception as error:
        _warn(run, "verdicts_skipped", scrub_secrets(f"{type(error).__name__}: {error}", settings))
        return {}
    log.info("verdicts: %d updates (%.1f s)", len(verdicts), time.monotonic() - began)
    return verdicts


def _said(
    run: _Run,
    settings: Settings,
    stage: SaidStage | None,
    bundle: Bundle | None,
    verdicts: Mapping[str, Verdict],
    clock: Callable[[], float],
) -> tuple[dict[str, Any], dict[str, Said]]:
    """The step's record, and the sections the site shows, by bundle; never raises."""
    if settings.said_budget_minutes <= 0:
        reason = "turned off (PP_SAID_BUDGET_MINUTES is 0)"
        log.info("said stage skipped: %s", reason)
        return {"skipped": reason}, {}
    if bundle is None:
        return {"skipped": "no bundle tonight"}, {}
    try:
        from patchpulse.pipeline.said import write_sections

        outcome = (stage or write_sections)(
            run.engine,
            settings,
            bundle,
            verdicts,
            run_id=run.run_id,
            clock=clock,
            deadline=run.deadline(settings.said_budget_minutes * 60, clock),
        )
        record = asdict(outcome)
    except Exception as error:  # the new ones wait a night
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        _warn(run, "said_skipped", detail)
        record = {"skipped": detail[:500]}
    try:
        from patchpulse.agent.said_store import falls, latest_said, sections

        with run.engine.connect() as connection:
            stored = latest_said(connection)
        return record, sections(falls(bundle, verdicts), stored)
    except Exception as error:  # the site goes on without them
        _warn(run, "said_not_shown", scrub_secrets(f"{type(error).__name__}: {error}", settings))
        return record, {}


def _index(
    run: _Run,
    settings: Settings,
    publisher: Publisher,
    index: IndexStage | None,
    health_appid: int,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The index stage's record for ops.pipeline_run.stages; never raises."""
    if not settings.qdrant_url:
        reason = "no Qdrant (PP_QDRANT_URL unset)"
    elif settings.encoder_dir is None:
        reason = "no encoder (PP_ENCODER_DIR unset)"
    elif settings.index_budget_minutes <= 0:
        reason = "turned off (PP_INDEX_BUDGET_MINUTES is 0)"
    else:
        reason = ""
    if reason:
        log.info("index stage skipped: %s", reason)
        return {"skipped": reason}
    # The reports come next, and with a backlog the index would take all the time that is left.
    kept = settings.reports_budget_minutes * 60 if settings.gemini_api_key is not None else 0
    end = run.night_end - kept
    if clock() >= end:  # reconciling takes minutes too; Qdrant is fine, so no alert
        return _too_late(run, "index_skipped")
    try:
        if index is None:
            # Imported here: the stage needs the `retrieval` group, which an older image may lack.
            from patchpulse.pipeline.indexing import run_index

            index = run_index
        outcome = index(
            run.engine,
            settings,
            run_id=run.run_id,
            health_appid=health_appid,
            clock=clock,
            deadline=min(run.deadline(settings.index_budget_minutes * 60, clock), end),
        )
    except Exception as error:  # the index lags a night; the site goes on
        detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
        log.warning("index stage skipped: %s", detail)
        with run.engine.begin() as connection:
            record_dq(
                connection,
                run_id=run.run_id,
                check="index_skipped",
                appid=None,
                severity="warn",
                detail=detail,
            )
        # pipeline.indexing raises QdrantUnreachableError, a ConnectionError, when Qdrant
        # didn't answer.
        _alert(
            publisher,
            title=QDRANT_UNREACHABLE if isinstance(error, ConnectionError) else INDEX_SKIPPED,
            body=(
                f"Nightly run {run.run_id}: the index stage was skipped "
                f"({type(error).__name__}). Details: `ops.data_quality_result` (index_skipped, "
                f"run {run.run_id}) and the pp-nightly logs. A night that syncs and reconciles "
                "cleanly closes this issue."
            ),
        )
        return {"skipped": detail[:500]}
    counts = outcome.reconciliation
    summary = (
        f"{counts.difference} of {counts.target} reviews off across {counts.days_off} game-days "
        f"({outcome.mismatch:.2%})"
    )
    if outcome.mismatch > MISMATCH_LIMIT:
        log.warning("Qdrant out of sync: %s", summary)
        with run.engine.begin() as connection:
            record_dq(
                connection,
                run_id=run.run_id,
                check="qdrant_mismatch",
                appid=None,
                severity="warn",
                detail=summary,
            )
        _alert(
            publisher,
            title=OUT_OF_SYNC,
            body=(
                f"Nightly run {run.run_id}: Qdrant holds {counts.qdrant} points for the "
                f"{counts.target} reviews of core.review_index; {summary}, above the 0.5% "
                f"limit. The sync left {outcome.sync.remaining} changes for the next night, "
                "which also repairs these days. Details: `ops.qdrant_reconciliation`, run "
                f"{run.run_id}."
            ),
        )
    else:
        for title in (OUT_OF_SYNC, INDEX_SKIPPED, QDRANT_UNREACHABLE):
            _resolve(
                publisher,
                title=title,
                comment=f"Nightly run {run.run_id}: the index is in sync ({summary}).",
            )
    return outcome.record()


def _alert(publisher: Publisher, *, title: str, body: str) -> None:
    try:
        publisher.alert(title=title, body=body)
    except Exception as failure:  # an alert must never change the run's result
        log.error("could not raise the alert %r: %s", title, failure)


def _resolve(publisher: Publisher, *, title: str, comment: str) -> None:
    try:
        publisher.resolve(title=title, comment=comment)
    except Exception as failure:
        log.error("could not resolve the alert %r: %s", title, failure)


def _reclassify(run: _Run) -> int:
    """Label every stored post the current classifier hasn't: a version bump relabels the whole
    history once (rules-v2, 8 Nov 2026). The database alone, before Steam is asked anything, so
    a night whose news fails still has every post labelled for core.fact_patch."""
    with run.engine.begin() as connection:
        items = stored_news_without(connection, CLASSIFIER_VERSION)
        for start in range(0, len(items), RECLASSIFY_CHUNK):
            chunk = items[start : start + RECLASSIFY_CHUNK]
            upsert_classifications(
                connection, {i.gid: classify(i) for i in chunk}, run_id=run.run_id
            )
    if items:
        log.info("reclassified %d stored news items with %s", len(items), CLASSIFIER_VERSION)
    return len(items)


def _store_news(run: _Run, fetched: NewsFetch, counts: dict[str, int]) -> None:
    with run.engine.begin() as connection:
        record_page(connection, fetched.raw, run_id=run.run_id)
        counts["new"] += upsert_news(connection, fetched.items, run_id=run.run_id)
        upsert_classifications(
            connection, {i.gid: classify(i) for i in fetched.items}, run_id=run.run_id
        )
        if fetched.invalid:
            record_dq(
                connection,
                run_id=run.run_id,
                check="invalid_news",
                appid=fetched.raw.appid,
                severity="warn",
                detail=f"{fetched.invalid} unusable post(s)",
            )
    counts["items"] += len(fetched.items)
    run.posts += fetched.items


def _news_history(run: _Run, steam: SteamHttp, game: Game, counts: dict[str, int]) -> None:
    """Older official posts while the game's oldest stored one is after its backfill start (the
    patch-history fix, 4 Nov 2026); a failed page waits for the next night, the game isn't
    failed."""
    with run.engine.connect() as connection:
        oldest = oldest_official_post(connection, game.appid)
    if oldest is None or oldest.date() < game.backfill_start:  # a start-day patch counts
        return
    try:
        history = fetch_news_history(
            steam,
            game.appid,
            oldest=oldest,
            until=game.backfill_start,
            max_pages=NEWS_HISTORY_PAGES,
        )
    except SteamError as error:
        log.warning("news history for %d stopped: %s", game.appid, type(error).__name__)
        counts["history_failed"] += 1
        return
    for fetched in history.fetches:
        _store_news(run, fetched, counts)
    counts["history_pages"] += len(history.fetches)


def _store_prices(run: _Run, prices: PriceFetch, now: datetime) -> None:
    with run.engine.begin() as connection:
        for raw in prices.raws:
            record_page(connection, raw, run_id=run.run_id)
        upsert_prices(connection, prices.snapshots, snapshot_date=now.date(), run_id=run.run_id)
        for appid in sorted(prices.failed):
            record_dq(
                connection,
                run_id=run.run_id,
                check="price_unavailable",
                appid=appid,
                severity="warn",
                detail="appdetails sent a price we can't read"
                if appid in prices.malformed
                else "appdetails answered success: false",
            )
    run.stages["prices"] = {
        "ok": len(prices.snapshots) - len(prices.failed),
        "failed": sorted(prices.failed),
    }


def _counts(
    run: _Run,
    steam: SteamHttp,
    donors: Sequence[Game],
    now: datetime,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Each comparison game's review counts for the days after its last counted day through
    yesterday, oldest first, at most COUNT_DAYS_A_NIGHT a game; a day is stored as it arrives."""
    yesterday = now.date() - timedelta(days=1)
    with run.engine.connect() as connection:
        last = last_count_days(connection)
    stats: dict[str, Any] = {"requests": 0, "days": 0, "behind": 0, "stopped": None}
    for game in donors:
        first = last[game.appid] + timedelta(days=1) if game.appid in last else game.backfill_start
        due = [first + timedelta(days=k) for k in range((yesterday - first).days + 1)]
        stored = 0
        tonight = [] if stats["stopped"] or game.appid in run.errors else due[:COUNT_DAYS_A_NIGHT]
        for day in tonight:
            if clock() >= run.night_end:
                stats["stopped"] = "night deadline"
                break
            stats["requests"] += 1
            try:
                counts = fetch_day_counts(steam, game.appid, day)
            except SteamUnavailableError as error:
                # Steam is refusing us (a rate limit or an outage): no more counts tonight; every
                # game resumes from its last stored day next night.
                stats["stopped"] = f"{type(error).__name__}: {error}"
                log.warning("counts stopped: %s", error)
                with run.engine.begin() as connection:
                    record_dq(
                        connection,
                        run_id=run.run_id,
                        check="counts_stopped",
                        appid=game.appid,
                        severity="warn",
                        detail=str(error),
                    )
                break
            except SteamError as error:
                run.fail_game(game.appid, error)
                break
            with run.engine.begin() as connection:
                store_day_counts(connection, counts, run_id=run.run_id, fetched_at=now)
            stored += 1
        stats["days"] += stored
        stats["behind"] += len(due) > stored
    return stats


def _window_done(seen: int, expected: int | None) -> bool:
    """Whether Steam's end of a backfill window is the real one: about as many reviews seen as it
    counted (1% slack for reviews deleted while paging). On 20 Oct 2026 it had ended three games'
    windows with empty pages hundreds of thousands of reviews early (282,709 for Helldivers 2)."""
    return expected is None or seen >= expected - expected // 100


def _cut_short(run: _Run, appid: int, seen: int, expected: int | None) -> None:
    detail = f"Steam ended the backfill window after {seen} of {expected} reviews; resuming"
    log.warning("game %d: %s", appid, detail)
    with run.engine.begin() as connection:
        record_dq(
            connection,
            run_id=run.run_id,
            check="backfill_cut_short",
            appid=appid,
            severity="warn",
            detail=detail,
        )


def _plan(connection: Connection, game: Game, now: datetime) -> tuple[Coverage | None, Windows]:
    previous = read_coverage(connection, game.appid)
    return previous, plan_windows(previous, backfill_start=game.backfill_start, now=now)


def _backfill(
    run: _Run,
    settings: Settings,
    steam: SteamHttp,
    games: Sequence[Game],
    plans: Mapping[int, tuple[Coverage | None, Windows]],
    clock: Callable[[], float],
) -> dict[int, datetime | None]:
    """Fill history round-robin until the budget runs out; returns how far each game got."""
    deadline = run.deadline(settings.backfill_budget_minutes * 60, clock)
    counters = {"pages": 0, "reviews": 0, "new_versions": 0}
    pagers: dict[int, Iterator[ReviewPage]] = {}
    windows: dict[int, tuple[datetime, datetime]] = {}
    for game in games:
        window = plans[game.appid][1].backfill
        if window is None or game.appid in run.errors:
            continue
        windows[game.appid] = window
        pagers[game.appid] = fetch_review_pages(
            steam,
            game.appid,
            start=window[0],
            end=window[1],
            salt=run.salt,
            deadline=deadline,
            clock=clock,
        )

    oldest: dict[int, datetime] = {}
    seen: dict[int, int] = {}  # reviews of tonight's window, valid or not
    expected: dict[int, int] = {}  # the window's count, as Steam reported it
    reached: dict[int, datetime | None] = {}
    complete: list[int] = []
    stopped: str | None = None
    while pagers:
        for appid in list(pagers):
            try:
                page = next(pagers[appid], None)
            except SteamUnavailableError as error:
                # Steam is refusing us (a rate limit or an outage): stop backfill for every game
                # tonight. It is best effort; each game resumes from its oldest review next night.
                stopped = f"{type(error).__name__}: {error}"
                log.warning("backfill stopped: %s", error)
                with run.engine.begin() as connection:
                    record_dq(
                        connection,
                        run_id=run.run_id,
                        check="backfill_stopped",
                        appid=appid,
                        severity="warn",
                        detail=str(error),
                    )
                for unfinished in pagers:
                    reached[unfinished] = oldest.get(unfinished)
                pagers.clear()
                break
            except SteamError as error:
                run.fail_game(appid, error)
                del pagers[appid]
                continue
            if page is not None:
                run.store_page(page, counters)
                if page.total is not None:
                    expected[appid] = page.total
                seen[appid] = seen.get(appid, 0) + len(page.records) + page.invalid
                if page.records:
                    earliest = min(r.timestamp_created for r in page.records)
                    oldest[appid] = min(oldest.get(appid, earliest), earliest)
            if page is None or page.next_stop is not None:
                ended = page is not None and page.next_stop in {
                    StopReason.EMPTY,
                    StopReason.WINDOW_PASSED,
                }
                if ended and _window_done(seen.get(appid, 0), expected.get(appid)):
                    reached[appid] = windows[appid][0]  # the whole window is covered
                    complete.append(appid)
                else:  # resume from the oldest review next night
                    if ended:
                        _cut_short(run, appid, seen.get(appid, 0), expected.get(appid))
                    reached[appid] = oldest.get(appid)
                del pagers[appid]
    run.stages["backfill"] = {
        **counters,
        "budget_minutes": settings.backfill_budget_minutes,
        "complete": sorted(complete),
        "stopped": stopped,
    }
    return reached


# --- Phase 7: the monitoring stages and the retrain request (design D1, D3, D4, D6) -------------

RETRAIN_EVENT = "retrain-requested"


def _apply_alerts(publisher: Publisher, outcomes: Sequence[Any]) -> None:
    """Raise and resolve per config/alerts.yaml; an alert must never change the run's result."""
    try:
        from patchpulse.monitoring.alerts import apply_outcomes, load_rules

        apply_outcomes(publisher, load_rules(), outcomes)
    except Exception as failure:
        log.error("could not apply the alerts: %s", failure)


MONITORING_FILE = "monitoring.json"  # export.monitoring.MONITORING_FILE, imported lazily


def _monitoring_file(
    run: _Run, settings: Settings, builder: Callable[..., bytes] | None, now: datetime
) -> bytes | None:
    """The Monitoring page's data (Phase 7 design D10); a failure costs only this file."""
    try:
        if builder is None:
            from patchpulse.export.monitoring import live_monitoring

            builder = live_monitoring
        with run.engine.connect() as connection:
            return builder(connection, generated_at=now)
    except Exception as failure:
        log.error("monitoring.json not built: %s", type(failure).__name__)
        _stage_failed(run, settings, "monitoring_export", failure)
        return None


def _stage_failed(run: _Run, settings: Settings, name: str, error: Exception) -> dict[str, Any]:
    detail = scrub_secrets(f"{type(error).__name__}: {error}", settings)
    _warn(run, f"{name}_failed", detail)
    return {"skipped": detail[:500]}


def _spotcheck(
    run: _Run,
    settings: Settings,
    publisher: Publisher,
    stage: Callable[..., Any] | None,
    now: datetime,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The nightly teacher spot-check (design D3); never raises."""
    if settings.spotcheck_budget_minutes <= 0:
        return {"skipped": "turned off (PP_SPOTCHECK_BUDGET_MINUTES is 0)"}
    if stage is None and settings.gemini_api_key is None:
        return {"skipped": "no teacher (PP_GEMINI_API_KEY unset)"}
    try:
        from patchpulse.monitoring.alerts import load_rules
        from patchpulse.pipeline.spotcheck import (
            label_times,
            run_live_spotcheck,
            unavailable_outcome,
        )

        outcome = (stage or run_live_spotcheck)(
            run.engine,
            settings,
            run_id=run.run_id,
            clock=clock,
            deadline=run.deadline(settings.spotcheck_budget_minutes * 60, clock),
        )
        with run.engine.connect() as connection:
            first, last = label_times(connection)
        rule = load_rules()["teacher_unavailable"]
        naive_now = now.astimezone(UTC).replace(tzinfo=None)
        _apply_alerts(publisher, [unavailable_outcome(first, last, naive_now, rule)])
    except Exception as error:  # the spot-check waits a night
        return _stage_failed(run, settings, "spotcheck", error)
    return asdict(outcome)


def _monitor(
    run: _Run,
    settings: Settings,
    publisher: Publisher,
    stage: Callable[..., Any] | None,
    now: datetime,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The weekly drift check (design D2); never raises."""
    if settings.monitor_budget_minutes <= 0:
        return {"skipped": "turned off (PP_MONITOR_BUDGET_MINUTES is 0)"}
    if stage is None and (
        settings.qdrant_url is None or settings.qdrant_api_key is None or settings.model_dir is None
    ):
        return {"skipped": "no Qdrant settings or no model (PP_QDRANT_URL, PP_MODEL_DIR)"}
    try:
        from patchpulse.monitoring.alerts import load_rules
        from patchpulse.pipeline.monitor import run_live_monitor

        outcome = (stage or run_live_monitor)(
            run.engine,
            settings,
            run_id=run.run_id,
            today=now.date(),
            publisher=publisher,
            rules=load_rules(),
            clock=clock,
            deadline=run.deadline(settings.monitor_budget_minutes * 60, clock),
        )
    except Exception as error:  # the week is checked the next night
        return _stage_failed(run, settings, "monitor", error)
    run.new_drift = bool(outcome.new_drift)
    return asdict(outcome)


def _online_eval(
    run: _Run,
    settings: Settings,
    publisher: Publisher,
    stage: Callable[..., Any] | None,
    now: datetime,
    clock: Callable[[], float],
) -> dict[str, Any]:
    """The online evals of tonight's reports (design D4); never raises."""
    if settings.online_eval_budget_minutes <= 0:
        return {"skipped": "turned off (PP_ONLINE_EVAL_BUDGET_MINUTES is 0)"}
    if stage is None and settings.gemini_api_key is None:
        return {"skipped": "no Gemini key (PP_GEMINI_API_KEY unset)"}
    try:
        from patchpulse.monitoring.alerts import load_rules
        from patchpulse.pipeline.online_eval import (
            langfuse_outcome,
            run_live_online_evals,
            verifier_outcome,
        )

        outcome = (stage or run_live_online_evals)(
            run.engine,
            settings,
            run.scored,
            run_id=run.run_id,
            today=now.date(),
            clock=clock,
            deadline=run.deadline(settings.online_eval_budget_minutes * 60, clock),
        )
        rules = load_rules()
        with run.engine.connect() as connection:
            verifier = verifier_outcome(connection, rules["verifier_dropped"])
        _apply_alerts(
            publisher, [verifier, langfuse_outcome(outcome.units_used, rules["langfuse_units"])]
        )
    except Exception as error:  # the night's reports stand; their scores are missing
        return _stage_failed(run, settings, "online_eval", error)
    return asdict(outcome)


def retrain_reason(*, today: date, new_drift: bool, last_request: date | None) -> str | None:
    """`drift` when the drift stage opened a new drift issue; `monthly` on the first night of a
    month with no request yet (design D6)."""
    if new_drift:
        return "drift"
    if last_request is None or (last_request.year, last_request.month) != (today.year, today.month):
        return "monthly"
    return None


def _request_retrain(run: _Run, publisher: Publisher, today: date) -> None:
    """Ask retrain.yml for a challenger, after the night's publish; never raises. A new drift is
    tonight's, or one a failed night stored and never asked about (read from SQL)."""
    try:
        from patchpulse.monitoring.alerts import load_rules
        from patchpulse.monitoring.store import MetricRow, last_window_end, write_metrics
        from patchpulse.pipeline.monitor import drift_pending

        with run.engine.connect() as connection:
            last = last_window_end(connection, family="retrain", scope="night")
            new_drift = run.new_drift or drift_pending(connection, load_rules())
        reason = retrain_reason(today=today, new_drift=new_drift, last_request=last)
        if reason is None:
            return
        publisher.dispatch(RETRAIN_EVENT, {"reason": reason, "run_id": run.run_id})
        row = MetricRow(
            "retrain", f"requested.{reason}", "night", today, today, 1.0, None, None, None
        )
        with run.engine.begin() as connection:
            write_metrics(connection, [row], run_id=run.run_id)
        log.info("asked for a retrain (%s)", reason)
    except Exception as failure:
        log.error("could not ask for a retrain: %s", failure)
