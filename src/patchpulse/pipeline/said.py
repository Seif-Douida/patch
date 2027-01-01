"""The nightly step that writes "What players say" (agent/said.py): a few counted sentences for each
update whose report shows a clear fall, until the runner's deadline (PP_SAID_BUDGET_MINUTES, within
the night). It has its own step because a fall takes up to 26 minutes to count at Google's pace,
and the reports have 3.

- The latest falls first. One that wouldn't finish in the time left isn't started, and the smaller
  ones after it still are; what's left waits a night.
- When Google stops answering, or the day's answers are spent, the step ends for the night.
- A fall Google refuses to read too much of is stored without sentences, so it isn't asked again.
- Anything else that fails is a `said_failed` warning, and the rest go on.

The counter is Gemini Decision 2 on the free tier, the spot-check's: together they ask at most
about 1,300 of its 10,000 requests a day on a night with one long fall. The writers are the
reports' two models, one request each.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx2
from sqlalchemy import Engine

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.llm_cache import AGENT_CACHE_FILE, ReplayCache
from patchpulse.agent.router import AllModelsDownError, make_agent_clients
from patchpulse.agent.said import (
    COUNT,
    READ,
    SAID_VERSION,
    Found,
    NotCountedError,
    Reviews,
    Said,
    Write,
    what_players_say,
)
from patchpulse.agent.said_live import (
    IndexReviews,
    UnfinishedError,
    counter,
    counting_seconds,
    writer,
)
from patchpulse.agent.said_store import (
    Fall,
    evidence,
    falls,
    latest_said,
    still_due,
    write_said,
)
from patchpulse.agent.verdict import Verdict
from patchpulse.config import Settings, scrub_secrets
from patchpulse.ingest.load import record_dq
from patchpulse.labeling.decision_scores import ScoreStore
from patchpulse.labeling.decisions import Decider, DecisionClient
from patchpulse.labeling.limits import RequestLimiter
from patchpulse.labeling.teachers import ModelConfig, load_model_config
from patchpulse.pipeline.reports import reports_router
from patchpulse.retrieval.pin import read_pin
from patchpulse.retrieval.qdrant import make_client

log = logging.getLogger("patchpulse.pipeline.said")

COUNTER = "gemini-decision-2"  # config/models.yaml's candidate
START_S = 30.0  # reading the reviews and writing the sentences

Section = Callable[[Fall], Found | None]


@dataclass(frozen=True)
class SaidOutcome:
    falls: int  # updates whose report shows a clear fall
    due: int  # of them, without a section yet
    written: int
    too_few: int  # too few reviews long enough to read
    failed: int
    remaining: int  # left for the next night


def seconds_for(fall: Fall, model: ModelConfig) -> float:
    """At most: short reviews, which aren't read, are among these."""
    negative = [days.reviews - days.positives for days in (fall.window, fall.before)]
    counted, read = (sum(min(most, n) for n in negative) for most in (COUNT, READ))
    return START_S + counting_seconds(counted, read, model)


def make_section(
    fall: Fall,
    reviews: Reviews,
    writers: Sequence[Write],
    client: Decider,
    store: ScoreStore,
    *,
    model: str,
    stop: Callable[[], bool],
) -> Found | None:
    return what_players_say(
        game=fall.game,
        appid=fall.appid,
        window=fall.window,
        before=fall.before,
        reviews=reviews,
        writers=writers,
        count=counter([client], store, model, stop=stop),
    )


def _live_section(
    stack: ExitStack,
    settings: Settings,
    bundle: Bundle,
    *,
    clock: Callable[[], float],
    deadline: float,
) -> Section:
    """Sections made with the reviews in Qdrant and Google's free tier."""
    if settings.gemini_api_key is None or settings.qdrant_url is None:
        raise ValueError("the step needs PP_GEMINI_API_KEY and PP_QDRANT_URL")
    models = load_model_config()
    if models.agent is None:
        raise ValueError("config/models.yaml has no agent section")

    def now() -> datetime:
        return datetime.now(UTC)

    key = settings.gemini_api_key.get_secret_value()
    http = stack.enter_context(httpx2.Client())
    # Answers and the free tier's day counts, for this run only: the job's disk is gone by morning.
    folder = Path(stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
    state = folder / "gemini-requests.json"
    clients = make_agent_clients(models, key, http, state_path=state, clock=now, sleep=time.sleep)
    cache = ReplayCache(Path(AGENT_CACHE_FILE), "live")
    writers = [
        writer(reports_router([m], clients, cache, now=now, clock=clock, deadline=deadline))
        for m in models.agent.chain
    ]
    config = models.candidates[COUNTER]
    decider = DecisionClient(key, http, RequestLimiter(config, state_path=state), config)
    qdrant = make_client(settings.qdrant_url, settings.qdrant_api_key)
    stack.callback(qdrant.close)
    reviews = IndexReviews(qdrant, read_pin().collection, as_of_run_id=bundle.data_version)
    store = ScoreStore(folder / "counts.sqlite")

    def section(fall: Fall) -> Found | None:
        return make_section(
            fall,
            reviews,
            writers,
            decider,
            store,
            model=config.id,
            stop=lambda: clock() >= deadline,
        )

    return section


def write_sections(
    engine: Engine,
    settings: Settings,
    bundle: Bundle,
    verdicts: Mapping[str, Verdict],
    *,
    run_id: int,
    clock: Callable[[], float],
    deadline: float,
    section: Section | None = None,
) -> SaidOutcome:
    """Write the sections that are due, each in its own transaction, until `deadline` (on `clock`).
    `section` replaces the models in tests."""
    began = time.monotonic()
    tonight = falls(bundle, verdicts)
    with engine.connect() as connection:
        due = still_due(tonight, latest_said(connection))
    written = too_few = failed = 0
    model = load_model_config().candidates[COUNTER]
    with ExitStack() as stack:
        if due and section is None:
            section = _live_section(stack, settings, bundle, clock=clock, deadline=deadline)
        for fall in due:
            if section is None or clock() + seconds_for(fall, model) > deadline:
                continue
            try:
                found = section(fall)
                said, behind = (None, {}) if found is None else (found.said, evidence(found))
            except NotCountedError as error:
                log.warning("said: %s-%dd: %s", fall.bundle_id, fall.horizon, error)
                said, behind = _not_counted(), {}
            except (UnfinishedError, AllModelsDownError) as error:
                log.warning("said: stopped for the night: %s", error)
                break
            except Exception as error:
                failed += 1
                _failed(engine, settings, fall, error, run_id=run_id)
                continue
            if said is None:
                too_few += 1
                continue
            with engine.begin() as connection:
                write_said(connection, fall, said, behind=behind, run_id=run_id)
            written += 1
    outcome = SaidOutcome(
        falls=len(tonight),
        due=len(due),
        written=written,
        too_few=too_few,
        failed=failed,
        remaining=len(due) - written - too_few - failed,
    )
    log.info(
        "said: %d falls, %d due, %d written, %d with too few reviews, %d failed, %d left (%.1f s)",
        outcome.falls,
        outcome.due,
        outcome.written,
        outcome.too_few,
        outcome.failed,
        outcome.remaining,
        time.monotonic() - began,
    )
    return outcome


def _not_counted() -> Said:
    return Said(
        version=SAID_VERSION,
        points=(),
        counted=0,
        total=0,
        counted_before=0,
        total_before=0,
        withheld=("not_counted",),
    )


def _failed(
    engine: Engine, settings: Settings, fall: Fall, error: Exception, *, run_id: int
) -> None:
    detail = scrub_secrets(
        f"{fall.bundle_id}-{fall.horizon}d: {type(error).__name__}: {error}", settings
    )
    log.warning("said: %s", detail)
    with engine.begin() as connection:
        record_dq(
            connection,
            run_id=run_id,
            check="said_failed",
            appid=fall.appid,
            severity="warn",
            detail=detail,
        )
