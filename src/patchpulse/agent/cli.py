"""`patchpulse-agent`: the agent's commands on Seif's machine (Phase 5).

    backfill-reports   Write every due report: missing, basic or out of date (design D10).
    acceptance         The acceptance run on the published bundle (plan Task 21, design D15).

`backfill-reports` signs in to Azure SQL as the person at the keyboard (as `patchpulse-ml pull`
does), builds the agent's bundle from the marts, and writes the due reports newest first through
the same graph, store and rule as the nightly job (no report, a basic one, or one whose inputs
changed), as one run in ops.pipeline_run. It never stores a basic report. When every model fails
(Gemini's "high demand") it waits for the next model to be ready and tries the same report again,
giving up after an hour of outage; when the day's quota is used up it stops. Every Google key in
.env works at the same time. A later run picks up where it left off (current reports are skipped).
It wakes the database, so it needs --yes.

`acceptance` never touches the database: it reads the bundle the night published to
`agent-data` (or --bundle, a local file), asks 10 bundles a templated question each with every
run traced, forces one basic report, prints the coverage table and writes it, with each
report's public copy, under --out/v<data version>. --add runs more bundles, chosen to hit a
path the table lists as never seen. About 40 Gemini free-tier requests.

Exit codes: 0 done (stopping at the quota included), 2 refused or bad configuration.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Protocol

import httpx2
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Connection, Engine

from patchpulse.agent.acceptance import pick_bundles, run_acceptance, write_acceptance
from patchpulse.agent.bundle import BUNDLE_FILE, Bundle, build_bundle, load_bundle
from patchpulse.agent.graph import AgentDeps, Refusal, ReportRequest, run_report
from patchpulse.agent.llm_cache import AGENT_CACHE_FILE, ReplayCache
from patchpulse.agent.patch_notes import agent_steam
from patchpulse.agent.report import Report
from patchpulse.agent.router import ModelRouter, make_agent_clients, next_pacific_midnight
from patchpulse.agent.search import ReviewSearch, open_pinned_search
from patchpulse.agent.store import (
    Key,
    latest_reports,
    report_fingerprint,
    report_inputs,
    reports_due,
    write_report,
)
from patchpulse.agent.tracing import ASK_SAMPLE, make_tracer
from patchpulse.api.bundle_source import http_fetch
from patchpulse.api.limits import LimitStore, MemoryLimitStore, QdrantLimitStore
from patchpulse.api.settings import AGENT_DATA_URL
from patchpulse.config import LabSettings, get_lab_settings
from patchpulse.db.engine import connect_with_resume_retry, make_entra_engine
from patchpulse.ingest.http import RateLimiter
from patchpulse.labeling.google_keys import google_keys
from patchpulse.labeling.teachers import load_model_config
from patchpulse.pipeline.runs import finish_run, start_run
from patchpulse.retrieval.search import QueryEmbedder

log = logging.getLogger("patchpulse.agent")

RUN_KIND = "reports_backfill"
QUOTA_SPENT = "the day's model quota is used up"
OUTAGE = "Gemini didn't answer for an hour"
# Gemini's "high demand" outages (3 Nov 2026: minutes to hours): the shortest wait before trying
# the same report again, and how long an outage may last before the run gives up.
OUTAGE_PAUSE_S = 60
OUTAGE_LIMIT = timedelta(hours=1)
PROGRESS_EVERY = 10
ACCEPTANCE_DIR = Path("data/local/acceptance")
ENCODER_DIR = Path("build/encoder")  # `patchpulse-ml retrieval encoder download --to build/encoder`
BACKFILL_COST = (
    "`backfill-reports` wakes Azure SQL and keeps it awake while it writes (about an hour for 300 "
    "reports with one Google key, less with more, then the pause delay): up to 6,000 of the "
    "month's 100,000 free vCore-s. Each report also takes about 3 Gemini free-tier requests (a "
    "key's 1,000 a day cover about 300). Run it again with --yes to go ahead."
)


class BundleBuilder(Protocol):
    def __call__(self, connection: Connection, *, run_id: int, today: date) -> Bundle: ...


@dataclass(frozen=True)
class BackfillOutcome:
    due: int  # complete bundle horizons with no report, a basic one or changed inputs
    written: int
    skipped: int  # reports that failed or came out basic with models answering; tried next run
    stopped: str | None  # why the run ended early, if it did


@dataclass
class _List:
    """The due reports the keys' workers share; `lock` guards every field."""

    todo: deque[Key]
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: int = 0
    written: int = 0
    skipped: int = 0
    stops: set[str] = field(default_factory=set)  # why workers ended with reports left


def write_due(
    due: Sequence[Key],
    workers: Sequence[AgentDeps],
    write: Callable[[str, int, Report], bool],
    *,
    out: Callable[[str], None] = print,
    every: int = PROGRESS_EVERY,
    sleep: Callable[[float], None] = time.sleep,
) -> BackfillOutcome:
    """Write the due reports in order, one worker a Google key. A key that has used up its day, or
    meets an hour of outage, leaves its report to the others and ends; the run stops early only
    when reports are left and no worker is."""
    shared = _List(deque(due))

    def work(deps: AgentDeps) -> None:
        router = deps.router
        outage_since: datetime | None = None
        while True:
            with shared.lock:
                if router.quota_spent():
                    shared.stops.add(QUOTA_SPENT)
                    return
                if not shared.todo:
                    return
                bundle_id, horizon = shared.todo.popleft()
            result: Report | Refusal | None = None
            stop: str | None = None
            while True:
                outages = router.outages
                try:
                    result = run_report(ReportRequest.for_bundle(bundle_id, horizon), deps)
                except Exception as error:
                    # The type only: a message can carry the cluster's URL, a secret.
                    log.warning("%s-%dd failed: %s", bundle_id, horizon, type(error).__name__)
                    result = None
                basic = isinstance(result, Report) and result.basic
                if basic and router.quota_spent():
                    stop = QUOTA_SPENT
                if not basic or stop is not None or router.outages == outages:
                    break
                # Every model failed or rested: Gemini's outage, not this report.
                now = router.clock()
                outage_since = outage_since or now
                if now - outage_since >= OUTAGE_LIMIT:
                    stop = OUTAGE
                    break
                ready = router.next_ready()
                wait = float(OUTAGE_PAUSE_S)
                if ready is not None:
                    wait = max(wait, (ready - now).total_seconds())
                log.warning("%s-%dd: every model failed; waiting %.0f s before trying it again",
                            bundle_id, horizon, wait)  # fmt: skip
                sleep(wait)
            if stop is not None:
                with shared.lock:
                    shared.todo.appendleft((bundle_id, horizon))
                    shared.stops.add(stop)
                return
            written = False
            if isinstance(result, Report) and not result.basic:
                outage_since = None
                written = write(bundle_id, horizon, result)
            elif isinstance(result, Report):
                log.warning("%s: a basic report (the draft didn't hold); skipped", result.report_id)
            elif result is not None:
                log.warning("%s-%dd: refused (%s); skipped", bundle_id, horizon, result.reason)
            kept = isinstance(result, Report) and not result.basic
            with shared.lock:
                shared.done += 1
                shared.written += int(written)
                shared.skipped += int(not kept)
                if shared.done % every == 0 and shared.done < len(due):
                    out(f"{shared.done} of {len(due)} reports done")

    if due and workers:
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            list(pool.map(work, workers))  # raises what a worker raised
    stopped = None
    if shared.todo:
        stopped = OUTAGE if OUTAGE in shared.stops else QUOTA_SPENT
    return BackfillOutcome(len(due), shared.written, shared.skipped, stopped)


def backfill_reports(
    engine: Engine,
    deps_for: Callable[[Bundle], Sequence[AgentDeps]],
    *,
    today: date,
    build: BundleBuilder = build_bundle,
    out: Callable[[str], None] = print,
    every: int = PROGRESS_EVERY,
    sleep: Callable[[float], None] = time.sleep,
) -> BackfillOutcome:
    """Write the due reports (the nightly's rule), newest first, as one run; `deps_for` gives each
    Google key's agent its models, search and Steam for the bundle. A report that came out basic
    because every model failed is tried again once a model is ready, for up to OUTAGE_LIMIT of
    outage."""
    with engine.begin() as connection:
        run_id = start_run(connection, kind=RUN_KIND, image_version=None)
    with engine.connect() as connection:
        bundle = build(connection, run_id=run_id, today=today)
        stored = latest_reports(connection)
    due = reports_due(bundle, stored)
    workers = deps_for(bundle) if due else []

    def write(bundle_id: str, horizon: int, report: Report) -> bool:
        fingerprint = report_fingerprint(report_inputs(bundle, bundle_id, horizon))
        with engine.begin() as connection:
            return write_report(connection, report, fingerprint=fingerprint, run_id=run_id)

    outcome = write_due(due, workers, write, out=out, every=every, sleep=sleep)
    with engine.begin() as connection:
        finish_run(connection, run_id, status="succeeded", stages=asdict(outcome), error=None)
    summary = f"{outcome.written} of {len(due)} due reports written"
    if outcome.stopped is None:
        skipped = outcome.skipped
        out(f"{summary}." + (f" {skipped} skipped: run the command again." if skipped else ""))
    elif outcome.stopped == QUOTA_SPENT:
        reset = next_pacific_midnight(workers[0].router.clock()).astimezone(UTC)
        out(
            f"Stopped: {outcome.stopped}. {summary}; run the command again after midnight Pacific "
            f"({reset:%H:%M} UTC) for the rest."
        )
    else:
        out(
            f"Stopped: {outcome.stopped} (high demand). {summary}; run the command again later "
            "for the rest."
        )
    return outcome


class _OneAtATime:
    """The query encoder, which the keys' workers share, encoding for one of them at a time."""

    def __init__(self, embedder: QueryEmbedder) -> None:
        self._embedder = embedder
        self._lock = threading.Lock()

    def embed_queries(self, texts: list[str], *, batch: int = 32) -> NDArray[np.float32]:
        with self._lock:
            return self._embedder.embed_queries(texts, batch=batch)


def _live_deps(
    stack: ExitStack, settings: LabSettings, encoder_dir: Path, *, ask_sample: float = ASK_SAMPLE
) -> Callable[[Bundle], list[AgentDeps]]:
    """An agent for each Google key in .env (google_keys.py), the project's first: the Gemini
    chain of config/models.yaml with the key's own count of requests, in data/local. They share
    the pinned review search, Steam for patch notes, and Langfuse when its keys are
    set (every report traced, questions at `ask_sample`; the month's units counted in the Qdrant
    cluster with Ask's)."""
    if settings.gemini_api_key is None:
        raise ValueError("backfill-reports needs PP_GEMINI_API_KEY")
    models = load_model_config()
    if models.agent is None:
        raise ValueError("config/models.yaml has no agent section")

    def now() -> datetime:
        return datetime.now(UTC)

    http = stack.enter_context(httpx2.Client())
    routers = [
        ModelRouter(
            models.agent.chain,
            make_agent_clients(
                models,
                key,
                http,
                state_path=settings.data_dir / file,
                clock=now,
                sleep=time.sleep,
            ),
            ReplayCache(Path(AGENT_CACHE_FILE), "live"),
            clock=now,
        )
        for file, key in google_keys(settings)
    ]
    search: ReviewSearch | None = None
    if settings.qdrant_url is not None and encoder_dir.is_dir():
        search = open_pinned_search(settings.qdrant_url, settings.qdrant_api_key, encoder_dir)
        search = replace(search, embedder=_OneAtATime(search.embedder))
        stack.callback(search.client.close)
    else:
        log.warning("no review search (PP_QDRANT_URL or %s missing): reports cite no reviews",
                    encoder_dir)  # fmt: skip
    steam = agent_steam(stack.enter_context(httpx2.Client()), RateLimiter())
    store: LimitStore = MemoryLimitStore() if search is None else QdrantLimitStore(search.client)
    tracer = make_tracer(
        settings.langfuse_public_key,
        settings.langfuse_secret_key,
        settings.langfuse_host,
        store=store,
        ask_sample=ask_sample,
    )
    stack.callback(tracer.close)

    def deps(bundle: Bundle) -> list[AgentDeps]:
        return [
            AgentDeps(bundle=bundle, router=router, search=search, steam=steam, tracer=tracer)
            for router in routers
        ]

    return deps


def configure_logging() -> None:
    """INFO for PatchPulse; azure-identity's and the HTTP clients' lines only on warnings (the
    Qdrant cluster's URL, a secret, is in httpx's request lines)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("patchpulse").setLevel(logging.INFO)
    for noisy in ("azure", "httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _backfill(settings: LabSettings, *, encoder_dir: Path) -> int:
    if settings.pull_host is None or settings.gemini_api_key is None:
        print(
            "patchpulse-agent: backfill-reports needs PP_PULL_HOST and PP_GEMINI_API_KEY",
            file=sys.stderr,
        )
        return 2
    print("patchpulse-agent: waking Azure SQL for this run", file=sys.stderr)
    engine = make_entra_engine(settings.pull_host, settings.pull_database)
    try:
        connect_with_resume_retry(engine).close()  # wake a paused database first
        with ExitStack() as stack:
            backfill_reports(
                engine,
                _live_deps(stack, settings, encoder_dir),
                today=datetime.now(UTC).date(),
            )
    finally:
        engine.dispose()
    return 0


def _acceptance(
    settings: LabSettings,
    *,
    bundle_file: Path | None,
    extra: Sequence[str],
    out_dir: Path,
    encoder_dir: Path,
) -> int:
    if (
        settings.gemini_api_key is None
        or not settings.langfuse_public_key
        or settings.langfuse_secret_key is None
    ):
        print(
            "patchpulse-agent: acceptance needs PP_GEMINI_API_KEY, PP_LANGFUSE_PUBLIC_KEY and "
            "PP_LANGFUSE_SECRET_KEY (every run is traced)",
            file=sys.stderr,
        )
        return 2
    if bundle_file is None:
        bundle = load_bundle(http_fetch(AGENT_DATA_URL)(BUNDLE_FILE))
    else:
        bundle = load_bundle(bundle_file.read_bytes())
    try:
        picks = pick_bundles(bundle, extra=extra)
    except ValueError as error:
        print(f"patchpulse-agent: {error}", file=sys.stderr)
        return 2
    with ExitStack() as stack:
        deps = _live_deps(stack, settings, encoder_dir, ask_sample=1.0)(bundle)[0]
        runs = run_acceptance(deps, picks)
    text = write_acceptance(out_dir / f"v{bundle.data_version}", bundle.data_version, runs)
    print(text, end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="patchpulse-agent", description="The agent's commands on Seif's machine (Phase 5)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser(
        "backfill-reports",
        help="write every due report: missing, basic or out of date (wakes the database)",
    )
    backfill.add_argument("--yes", action="store_true", help="go ahead and wake the database")
    backfill.add_argument(
        "--encoder-dir",
        type=Path,
        default=ENCODER_DIR,
        help=f"the pinned review encoder (default {ENCODER_DIR})",
    )
    acceptance = commands.add_parser(
        "acceptance",
        help="the acceptance run: 10 bundles of the published data, traced (no database)",
    )
    acceptance.add_argument(
        "--bundle", type=Path, help="a local bundle file instead of the published one"
    )
    acceptance.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="BUNDLE_ID",
        help="also run this bundle (chosen to hit a path never seen); repeatable",
    )
    acceptance.add_argument(
        "--out",
        type=Path,
        default=ACCEPTANCE_DIR,
        help=f"where the table and the public copies go (default {ACCEPTANCE_DIR})",
    )
    acceptance.add_argument(
        "--encoder-dir",
        type=Path,
        default=ENCODER_DIR,
        help=f"the pinned review encoder (default {ENCODER_DIR})",
    )
    args = parser.parse_args(argv)
    configure_logging()
    if args.command == "acceptance":
        return _acceptance(
            get_lab_settings(),
            bundle_file=args.bundle,
            extra=args.add,
            out_dir=args.out,
            encoder_dir=args.encoder_dir,
        )
    if not args.yes:
        print(f"patchpulse-agent: {BACKFILL_COST}", file=sys.stderr)
        return 2
    return _backfill(get_lab_settings(), encoder_dir=args.encoder_dir)


if __name__ == "__main__":
    sys.exit(main())
