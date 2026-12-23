"""The nightly teacher spot-check (Phase 7 design D3, spec §14 "Online accuracy proxy").

Each night 200 reviews first seen in that run are labeled, and the labels stored in
`raw.teacher_label` (source `spotcheck`) under the labeller's model id and prompt hash.

- **The labeller is Gemini Decision 1 alone** (ADR-025: it passed its gold-set test on 7 Dec), named
  by `spotcheck.labeller` in `config/models.yaml`: ten yes/no questions a review, no backup, so a
  week's labels come from one labeller.
- **Without that key, Gemma 4 31B** (prompt v1, the silver set's batching and validation): the
  friend's server first (ADR-020, amended 19 Nov), and from its first failed request Google's copy
  for the rest of the night. The two copies are one labeller, `GEMMA_FAMILY`, since they tied on
  gold dev.

Each week the champion's labels are compared with the teacher's on that week's spot-check reviews
(the online accuracy proxy), against the same comparison on the silver holdout (the reference).
The labels also train the next challenger: a fixed fifth of reviews, by a hash of the id, is held
out for deciding promotions (Task 10).

The text is read from SQL into memory for the request and never stored or logged.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import httpx2
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Connection, Engine, bindparam, text

from patchpulse.config import Settings
from patchpulse.labeling.limits import QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.llm import TeacherUnavailableError
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.labeling.teacher import (
    Batch,
    BatchLabeller,
    ReviewIn,
    TeacherLabel,
    TextLabeller,
    TextModel,
    make_batches,
)
from patchpulse.labeling.teachers import TeacherModels, load_model_config
from patchpulse.models.metrics import assessable_macro_f1, bootstrap_ci, prf
from patchpulse.monitoring.alerts import AlertRule, Outcome
from patchpulse.monitoring.reference import Reference, reference_matches
from patchpulse.monitoring.store import MetricRow, StoredTeacherLabel, write_teacher_labels

if TYPE_CHECKING:
    from patchpulse.labeling.decisions import DecisionClient

log = logging.getLogger("patchpulse.pipeline.spotcheck")

SPOTCHECK_SIZE = 200
SERVER_MODEL = "selfhosted-gemma-4-31b"  # config/models.yaml: the friend's server (gemma-31b)
GOOGLE_MODEL = "gemma-4-31b"  # config/models.yaml: Google's gemma-4-31b-it, the backup
DECISION_MODEL = "gemini-decision-1"  # config/models.yaml: the labeller since ADR-025
# One labeller, two copies: the server's and Google's stored model ids (ADR-020: tied on gold dev).
GEMMA_FAMILY = "gemma-4-31b"
_GEMMA_IDS = ("gemma-31b", "gemma-4-31b-it")
# A server that's off costs 10 s, not the 5 minutes a busy GPU may take (offline labeling's
# timeout); a 20-review batch takes ~12 s (ADR-020).
SERVER_TIMEOUT = httpx2.Timeout(90.0, connect=10.0)
SPOTCHECK_SOURCE = "spotcheck"
HOLDOUT_SHARE = 0.2
SPOTCHECK_ATTEMPTS = 2  # the second only waits out a per-minute limit; errors raise at once
# An outage (an overloaded Gemma's 503, a timeout) pauses and tries the same batch again, up to
# this many tries in all, while the pause ends before the deadline (the first night, 19 Nov: one
# 503 ended the spot-check with 0 of 200 labeled). Only the last teacher in line waits: one with a
# backup behind it hands over at its first outage (night 62, 19 Nov: a hanging server's tries
# spent the 4-minute budget, and Google's copy never started).
SPOTCHECK_OUTAGE_TRIES = 3
SPOTCHECK_OUTAGE_PAUSE_S = 20.0
AGREEMENT_SEED = 20261117

_CANDIDATES = """
SELECT r.recommendation_id
FROM raw.steam_review AS r
WHERE r.first_seen_run_id = :run
  AND NOT EXISTS (
      SELECT 1 FROM raw.steam_review AS newer
      WHERE newer.recommendation_id = r.recommendation_id
        AND newer.timestamp_updated > r.timestamp_updated)
ORDER BY r.recommendation_id
"""
_PICKED = """
SELECT r.recommendation_id, r.timestamp_updated, r.voted_up, r.review_text, g.name
FROM raw.steam_review AS r
JOIN raw.game AS g ON g.appid = r.appid
WHERE r.first_seen_run_id = :run AND r.recommendation_id IN :ids
  AND NOT EXISTS (
      SELECT 1 FROM raw.steam_review AS newer
      WHERE newer.recommendation_id = r.recommendation_id
        AND newer.timestamp_updated > r.timestamp_updated)
"""
_LABELS = ", ".join(f"t.l_{code}" for code in ASPECTS)
_SCORES = ", ".join(f"s.l_{code}" for code in ASPECTS)
_PAIRS = f"""
SELECT {_LABELS}, {_SCORES}
FROM raw.teacher_label AS t
JOIN raw.review_aspect_score AS s
  ON s.recommendation_id = t.recommendation_id
 AND s.timestamp_updated = t.timestamp_updated
 AND s.model_version = :model
WHERE t.source = 'spotcheck' AND t.created_at >= :start AND t.created_at < :stop
  AND t.model IN :models
ORDER BY t.recommendation_id
"""  # noqa: S608 (column names from the taxonomy, values bound)
_TIMES = "SELECT MIN(created_at), MAX(created_at) FROM raw.teacher_label WHERE source = 'spotcheck'"


@dataclass(frozen=True)
class SpotcheckTeacher:
    labeller: BatchLabeller  # its prompt hash is stored beside each label
    model_id: str  # what its labels are stored under (`raw.teacher_label.model`)


@dataclass(frozen=True)
class SpotcheckOutcome:
    drawn: int
    labeled: int
    failed_batches: int
    stopped: str | None  # deadline, outage, quota


def is_holdout(recommendation_id: int) -> bool:
    """A fixed fifth of reviews, the same in every run: the recent holdout for promotions."""
    first = hashlib.sha256(str(int(recommendation_id)).encode()).digest()[0]
    return first < int(HOLDOUT_SHARE * 256)


def new_reviews(
    connection: Connection, *, run_id: int, n: int, seed: int
) -> list[tuple[ReviewIn, datetime]]:
    """Up to `n` reviews first seen in this run (their latest version), drawn with `seed` and kept
    in the draw's random order, so a night cut short labels a random part of it, not the
    earliest-posted reviews."""
    ids = [int(row[0]) for row in connection.execute(text(_CANDIDATES), {"run": run_id}).all()]
    if not ids:
        return []
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in rng.permutation(np.asarray(ids))[:n]]
    position = {review_id: k for k, review_id in enumerate(ids)}
    statement = text(_PICKED).bindparams(bindparam("ids", expanding=True))
    rows = connection.execute(statement, {"run": run_id, "ids": ids}).all()
    return [
        (
            ReviewIn(review_id=int(r[0]), game=str(r[4]), voted_up=bool(r[2]), text=str(r[3])),
            r[1],
        )
        for r in sorted(rows, key=lambda row: position[int(row[0])])
    ]


def make_spotcheck_client(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
) -> TextModel:
    """Google's Gemma 4 31B with its limiter, the backup teacher. The online judge's copy counts
    its own day apart, so each uses the model's whole free quota (Phase 2 split it between two
    runs)."""
    from patchpulse.labeling.gemini import GeminiClient

    if settings.gemini_api_key is None:
        raise ValueError("the spot-check needs PP_GEMINI_API_KEY")
    config = load_model_config().candidates[GOOGLE_MODEL].model_copy(update={"use_fraction": 1.0})
    limiter = RequestLimiter(config, state_path=state_path, clock=clock, sleep=sleep)
    return GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        http,
        limiter,
        config,
        sleep=sleep,
        max_attempts=SPOTCHECK_ATTEMPTS,
        # A timeout or an outage raises at once (final review C1: two tries of a stalled request
        # cost the night four minutes past the stage's budget); `run_spotcheck` decides whether
        # there's time to pause and try again.
        retry_errors=False,
    )


def make_decision_client(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
    model: str = DECISION_MODEL,
) -> DecisionClient:
    """Gemini Decision 1 with its limiter, as `make_spotcheck_client` builds Google's Gemma: the
    whole free quota, a second attempt only to wait out a per-minute limit."""
    from patchpulse.labeling.decisions import DecisionClient

    if settings.gemini_api_key is None:
        raise ValueError("the spot-check needs PP_GEMINI_API_KEY")
    config = load_model_config().candidates[model].model_copy(update={"use_fraction": 1.0})
    limiter = RequestLimiter(config, state_path=state_path, clock=clock, sleep=sleep)
    return DecisionClient(
        settings.gemini_api_key.get_secret_value(),
        http,
        limiter,
        config,
        sleep=sleep,
        max_attempts=SPOTCHECK_ATTEMPTS,
        retry_errors=False,
    )


def make_server_client(
    settings: Settings,
    http: httpx2.Client,
    *,
    model: str = SERVER_MODEL,
    sleep: Callable[[float], None] = time.sleep,
) -> TextModel:
    """The friend's server (ADR-020): one attempt and a short connect timeout. Its caller decides
    what an outage means: the spot-check pauses or hands the night to Google, the online judge's
    router moves on and rests it."""
    from patchpulse.labeling.openai_compat import OpenAICompatClient

    if settings.llm_server_url is None or settings.llm_server_key is None:
        raise ValueError("the friend's server needs PP_LLM_SERVER_URL and PP_LLM_SERVER_KEY")
    return OpenAICompatClient(
        settings.llm_server_key.get_secret_value(),
        settings.llm_server_url,
        http,
        load_model_config().candidates[model],
        sleep=sleep,
        max_attempts=1,
        timeout=SERVER_TIMEOUT,
    )


def spotcheck_teachers(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
    models: TeacherModels | None = None,
) -> tuple[SpotcheckTeacher, SpotcheckTeacher | None]:
    """The configured Decisions labeller alone (ADR-025). Without a `spotcheck` key naming one:
    the friend's server, and Google's copy as its backup; either alone when the other's settings
    are missing."""
    from patchpulse.labeling.decision_labeller import DecisionLabeller

    models = models or load_model_config()
    candidates = models.candidates
    chosen = models.spotcheck.labeller if models.spotcheck else None
    if chosen is not None and candidates[chosen].provider == "decisions":
        decider = make_decision_client(
            settings, http, state_path=state_path, clock=clock, sleep=sleep, model=chosen
        )
        return SpotcheckTeacher(DecisionLabeller(decider), candidates[chosen].id), None
    found: list[SpotcheckTeacher] = []
    if settings.llm_server_url is not None and settings.llm_server_key is not None:
        client = make_server_client(settings, http, sleep=sleep)
        found.append(SpotcheckTeacher(TextLabeller(client), candidates[SERVER_MODEL].id))
    else:
        log.warning("spot-check: no PP_LLM_SERVER_URL or PP_LLM_SERVER_KEY; Google's copy alone")
    if settings.gemini_api_key is not None:
        google = make_spotcheck_client(
            settings, http, state_path=state_path, clock=clock, sleep=sleep
        )
        found.append(SpotcheckTeacher(TextLabeller(google), candidates[GOOGLE_MODEL].id))
    if not found:
        raise ValueError(
            "the spot-check needs PP_LLM_SERVER_URL and PP_LLM_SERVER_KEY, or PP_GEMINI_API_KEY"
        )
    return found[0], found[1] if len(found) > 1 else None


def _label_through_outages(
    teacher: SpotcheckTeacher,
    batch: Batch,
    *,
    tries: int,
    deadline: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> list[TeacherLabel]:
    """The batch's labels. An outage pauses and tries the batch again, `tries` tries in all, and
    only while the pause ends before the deadline; then it's raised."""
    tried = 1
    while True:
        try:
            return teacher.labeller.label(batch, stop=lambda: clock() >= deadline)
        except TeacherUnavailableError as error:
            if tried >= tries or clock() + SPOTCHECK_OUTAGE_PAUSE_S >= deadline:
                raise
            tried += 1
            log.warning(
                "spot-check: %s is unavailable (%s); try %d of %d in %.0f s",
                teacher.model_id,
                error,
                tried,
                tries,
                SPOTCHECK_OUTAGE_PAUSE_S,
            )
            sleep(SPOTCHECK_OUTAGE_PAUSE_S)


def _stop(error: Exception) -> tuple[str, str]:
    """The outcome's `stopped`, and the log's reason: the teacher's message for an outage (never
    review text; the server's address and key are scrubbed by its client)."""
    if isinstance(error, QuotaExhaustedError):
        return "quota", ""
    return "outage", f": {error}"


def run_spotcheck(
    engine: Engine,
    *,
    run_id: int,
    teacher: SpotcheckTeacher,
    deadline: float,
    clock: Callable[[], float],
    n: int = SPOTCHECK_SIZE,
    sleep: Callable[[float], None] = time.sleep,
    backup: SpotcheckTeacher | None = None,
) -> SpotcheckOutcome:
    """Label tonight's draw with `teacher`; at its first outage (or out of quota), `backup` labels
    the rest of the night, while there's time. The last teacher in line waits out an outage
    (`SPOTCHECK_OUTAGE_TRIES`)."""
    with engine.connect() as connection:
        drawn = new_reviews(connection, run_id=run_id, n=n, seed=run_id)
    versions = {review.review_id: updated for review, updated in drawn}
    labeled = failed = 0
    stopped: str | None = None
    reason = ""
    for batch in make_batches([review for review, _ in drawn]):
        if clock() >= deadline:
            stopped = "deadline"
            break
        labels: list[TeacherLabel] | None = None
        while labels is None:
            try:
                labels = _label_through_outages(
                    teacher,
                    batch,
                    tries=SPOTCHECK_OUTAGE_TRIES if backup is None else 1,
                    deadline=deadline,
                    clock=clock,
                    sleep=sleep,
                )
            except (QuotaExhaustedError, TeacherUnavailableError) as error:
                if backup is None or clock() >= deadline:
                    stopped, reason = _stop(error)
                    break
                log.warning(
                    "spot-check: %s is unavailable (%s); %s labels the rest of the night",
                    teacher.model_id,
                    error,
                    backup.model_id,
                )
                teacher, backup = backup, None
        if labels is None:
            break
        if len(labels) < len(batch.review_ids):
            failed += 1
        stored = [
            StoredTeacherLabel(
                recommendation_id=label.review_id,
                timestamp_updated=versions[label.review_id],
                model=teacher.model_id,
                prompt_hash=teacher.labeller.prompt_hash(),
                source=SPOTCHECK_SOURCE,
                aspects=label.aspects,
            )
            for label in labels
        ]
        with engine.begin() as connection:
            labeled += write_teacher_labels(connection, stored, run_id=run_id)
    log.info(
        "spot-check: %d drawn, %d labeled, %d batches incomplete%s",
        len(drawn),
        labeled,
        failed,
        f", stopped ({stopped}{reason})" if stopped else "",
    )
    return SpotcheckOutcome(
        drawn=len(drawn), labeled=labeled, failed_batches=failed, stopped=stopped
    )


def _matrix(rows: Sequence[Sequence[object]], start: int) -> NDArray[np.bool_]:
    k = len(ASPECTS)
    return np.array(
        [[bool(v) for v in row[start : start + k]] for row in rows], dtype=bool
    ).reshape(len(rows), k)


def labeller_family(model_id: str) -> str:
    """The labeller a stored model id belongs to: Gemma's two copies are one, `GEMMA_FAMILY`."""
    return GEMMA_FAMILY if model_id in _GEMMA_IDS else model_id


def family_ids(family: str) -> tuple[str, ...]:
    """The model ids a labeller's labels are stored under."""
    return _GEMMA_IDS if family == GEMMA_FAMILY else (family,)


def current_labeller(models: TeacherModels) -> str:
    """The spot-check's labeller family: the configured one, or Gemma without a `spotcheck` key."""
    if models.spotcheck is None:
        return GEMMA_FAMILY
    return labeller_family(models.candidates[models.spotcheck.labeller].id)


def weekly_agreement(
    connection: Connection, window: tuple[date, date], *, scored_as: str, labeller: str
) -> list[MetricRow]:
    """The champion's labels against `labeller`'s on the window's spot-check labels, so a week
    never mixes two labellers; `scored_as` is the name the champion's scores are stored under
    (`scoring.scores_version`). A `labeller.<family>` row (no value, `n` labels) says whose."""
    start, end = window
    statement = text(_PAIRS).bindparams(bindparam("models", expanding=True))
    rows = connection.execute(
        statement,
        {
            "model": scored_as,
            "start": datetime.combine(start, datetime.min.time()),
            "stop": datetime.combine(end + timedelta(days=1), datetime.min.time()),
            "models": list(family_ids(labeller)),
        },
    ).all()
    if not rows:
        return []
    teacher, student = _matrix(rows, 0), _matrix(rows, len(ASPECTS))
    n = len(rows)

    def macro(ix: NDArray[np.intp]) -> float:
        return assessable_macro_f1(teacher[ix], student[ix])

    lo, hi = bootstrap_ci(macro, n, seed=AGREEMENT_SEED)
    scores = prf(teacher, student)
    result = [
        MetricRow(
            "agreement",
            "macro_f1",
            "week",
            start,
            end,
            assessable_macro_f1(teacher, student),
            None if np.isnan(lo) else float(lo),
            None if np.isnan(hi) else float(hi),
            n,
        )
    ]
    result += [
        MetricRow(
            "agreement", f"f1.{code}", "week", start, end, float(f1), None, None, int(support)
        )
        for code, f1, support in zip(ASPECTS, scores.f1, scores.support, strict=True)
    ]
    result.append(
        MetricRow("agreement", f"labeller.{labeller}", "week", start, end, None, None, None, n)
    )
    return result


def label_times(connection: Connection) -> tuple[datetime | None, datetime | None]:
    """The first and the last spot-check label's time (naive UTC)."""
    first, last = connection.execute(text(_TIMES)).one()
    return first, last


def teacher_outcomes(
    rows: Sequence[MetricRow],
    reference: Reference,
    *,
    labeller: str,
    last_label_at: datetime | None,
    first_label_at: datetime | None,
    now: datetime,
    rules: Mapping[str, AlertRule],
) -> list[Outcome]:
    """`agreement_dropped` (weekly) and `teacher_unavailable` (nightly). A week labelled by
    another labeller than the reference's is never compared with it (ADR-025)."""
    outcomes = []
    drop = rules["agreement_dropped"].threshold
    macro = next((r for r in rows if r.metric == "macro_f1"), None)
    if not reference_matches(reference, labeller):
        measured = reference.teacher_model or GEMMA_FAMILY
        body = (
            f"agreement: the reference was measured against {measured}, "
            f"this week's labels are {labeller}"
        )
        outcomes.append(Outcome("agreement_dropped", None, body))
    elif macro is None or macro.hi is None or drop is None:
        outcomes.append(Outcome("agreement_dropped", None, "agreement: not measured"))
    else:
        floor = reference.teacher_agreement_macro_f1 - drop
        body = (
            f"macro_f1 {macro.value:.3f} (95% {macro.lo:.3f} to {macro.hi:.3f}), reference "
            f"{reference.teacher_agreement_macro_f1:.3f}, floor {floor:.3f}, "
            f"week {macro.window_start} to {macro.window_end}, n {macro.n}"
        )
        outcomes.append(Outcome("agreement_dropped", macro.hi < floor, body))
    outcomes.append(
        unavailable_outcome(first_label_at, last_label_at, now, rules["teacher_unavailable"])
    )
    return outcomes


def unavailable_outcome(
    first_label_at: datetime | None, last_label_at: datetime | None, now: datetime, rule: AlertRule
) -> Outcome:
    """`teacher_unavailable`: no spot-check label for `threshold` days, once there was one."""
    if first_label_at is None or last_label_at is None or rule.threshold is None:
        return Outcome(rule.id, None, "spot-check: no label yet")
    idle = (now - last_label_at).total_seconds() / 86_400
    body = f"last spot-check label {last_label_at:%Y-%m-%d %H:%M} UTC, {idle:.1f} days ago"
    return Outcome(rule.id, idle >= rule.threshold, body)


def run_live_spotcheck(
    engine: Engine,
    settings: Settings,
    *,
    run_id: int,
    clock: Callable[[], float],
    deadline: float,
) -> SpotcheckOutcome:
    """The nightly stage: the configured labeller (`spotcheck_teachers`), its day count in a
    temporary file (the job's file system is gone by morning)."""
    import tempfile
    from datetime import UTC

    def now() -> datetime:
        return datetime.now(UTC)

    with httpx2.Client() as http, tempfile.TemporaryDirectory() as scratch:
        first, backup = spotcheck_teachers(
            settings, http, state_path=Path(scratch) / "gemini-requests.json", clock=now
        )
        return run_spotcheck(
            engine, run_id=run_id, teacher=first, backup=backup,
            deadline=deadline, clock=clock,
        )  # fmt: skip
