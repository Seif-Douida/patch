"""The nightly teacher spot-check (Phase 7 design D3, spec §14 "Online accuracy proxy").

Each night `SPOTCHECK_SIZE` reviews first seen in that run are labeled, and the labels stored in
`raw.teacher_label` (source `spotcheck`) under the labeller's model id and prompt hash.

The labeller is `spotcheck.labeller` in `config/models.yaml`: Gemini Decision 2, asked exactly as it
was for the champion's training labels (prompt d4 and its cut-offs, `labeling/topics_v2.py`), one
request a review. It has no backup, so a week's labels come from one labeller.

Each week the champion's labels are compared with the teacher's on that week's spot-check reviews
(the online accuracy proxy), against the same comparison on the training set's holdout (the
reference). The labels also train the next challenger: a fixed fifth of reviews, by a hash of the
id, is held out for deciding promotions (Task 10).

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

import httpx2
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Connection, Engine, bindparam, text

from patchpulse.config import Settings
from patchpulse.labeling.decisions import (
    Decider,
    DecisionClient,
    DecisionError,
    DecisionUnavailableError,
    refusal_code,
)
from patchpulse.labeling.limits import QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.teachers import TeacherModels, load_model_config
from patchpulse.labeling.topics_v2 import prompt_d4, teacher_labels, teacher_rule_hash
from patchpulse.models.metrics import assessable_macro_f1, bootstrap_ci, prf
from patchpulse.monitoring.alerts import AlertRule, Outcome
from patchpulse.monitoring.reference import Reference, reference_matches
from patchpulse.monitoring.store import MetricRow, StoredTeacherLabel, write_teacher_labels

log = logging.getLogger("patchpulse.pipeline.spotcheck")

# What the free quota's 50,000 tokens a minute answer in five and a half minutes, at about 2,700
# tokens a request (PP_SPOTCHECK_BUDGET_MINUTES is 6).
SPOTCHECK_SIZE = 100
SPOTCHECK_SOURCE = "spotcheck"
HOLDOUT_SHARE = 0.2
SPOTCHECK_ATTEMPTS = 2  # the second only waits out a per-minute limit; errors raise at once
# An outage (an overloaded model's 503, a timeout) pauses and asks about the same review again, up
# to this many tries in all, while the pause ends before the deadline (the first night, 19 Nov: one
# 503 ended the spot-check with nothing labeled).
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
  AND t.model = :labeller
ORDER BY t.recommendation_id
"""  # noqa: S608 (column names from the taxonomy, values bound)
_TIMES = "SELECT MIN(created_at), MAX(created_at) FROM raw.teacher_label WHERE source = 'spotcheck'"


@dataclass(frozen=True)
class SpotcheckTeacher:
    client: Decider
    model_id: str  # what its labels are stored under (`raw.teacher_label.model`)

    def topics(self, review: ReviewIn) -> frozenset[str] | None:
        """The review's topics, or None when Google refused it: it's never guessed. An outage or a
        spent quota is raised."""
        prompt = prompt_d4()
        try:
            answer = self.client.decide(prompt.input_for(review), prompt.questions)
        except DecisionError as error:  # never Google's message: it could quote the review
            log.warning("review %d skipped: refused (%s)", review.review_id, refusal_code(error))
            return None
        return teacher_labels(answer.noul)


@dataclass(frozen=True)
class SpotcheckOutcome:
    drawn: int
    labeled: int
    refused: int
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


def make_teacher(
    settings: Settings,
    http: httpx2.Client,
    *,
    state_path: Path,
    clock: Callable[[], datetime],
    sleep: Callable[[float], None] = time.sleep,
    models: TeacherModels | None = None,
) -> SpotcheckTeacher:
    """The configured labeller with its limiter on the whole free quota: nothing else asks this
    model at night. A timeout or an outage raises at once (final review C1: two tries of a stalled
    request cost a night four minutes past the stage's budget); `run_spotcheck` decides whether
    there's time to pause and try again."""
    if settings.gemini_api_key is None:
        raise ValueError("the spot-check needs PP_GEMINI_API_KEY")
    models = models or load_model_config()
    labeller = _labeller(models)
    config = models.candidates[labeller].model_copy(update={"use_fraction": 1.0})
    limiter = RequestLimiter(config, state_path=state_path, clock=clock, sleep=sleep)
    client = DecisionClient(
        settings.gemini_api_key.get_secret_value(),
        http,
        limiter,
        config,
        sleep=sleep,
        max_attempts=SPOTCHECK_ATTEMPTS,
        retry_errors=False,
    )
    return SpotcheckTeacher(client, config.id)


def _topics_through_outages(
    teacher: SpotcheckTeacher,
    review: ReviewIn,
    *,
    deadline: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> frozenset[str] | None:
    """The review's topics. An outage pauses and asks again, `SPOTCHECK_OUTAGE_TRIES` tries in all,
    and only while the pause ends before the deadline; then it's raised."""
    tried = 1
    while True:
        try:
            return teacher.topics(review)
        except DecisionUnavailableError as error:
            if tried >= SPOTCHECK_OUTAGE_TRIES or clock() + SPOTCHECK_OUTAGE_PAUSE_S >= deadline:
                raise
            tried += 1
            log.warning(
                "spot-check: %s is unavailable (%s); try %d of %d in %.0f s",
                teacher.model_id,
                error,
                tried,
                SPOTCHECK_OUTAGE_TRIES,
                SPOTCHECK_OUTAGE_PAUSE_S,
            )
            sleep(SPOTCHECK_OUTAGE_PAUSE_S)


def run_spotcheck(
    engine: Engine,
    *,
    run_id: int,
    teacher: SpotcheckTeacher,
    deadline: float,
    clock: Callable[[], float],
    n: int = SPOTCHECK_SIZE,
    sleep: Callable[[float], None] = time.sleep,
) -> SpotcheckOutcome:
    """Label tonight's draw, storing each answer as it comes: a stop keeps every one."""
    with engine.connect() as connection:
        drawn = new_reviews(connection, run_id=run_id, n=n, seed=run_id)
    prompt_hash = teacher_rule_hash()
    labeled = refused = 0
    stopped: str | None = None
    reason = ""
    for review, updated in drawn:
        if clock() >= deadline:
            stopped = "deadline"
            break
        try:
            topics = _topics_through_outages(
                teacher, review, deadline=deadline, clock=clock, sleep=sleep
            )
        except QuotaExhaustedError:
            stopped = "quota"
            break
        except DecisionUnavailableError as error:  # its message never holds review text
            stopped, reason = "outage", f": {error}"
            break
        if topics is None:
            refused += 1
            continue
        label = StoredTeacherLabel(
            recommendation_id=review.review_id,
            timestamp_updated=updated,
            model=teacher.model_id,
            prompt_hash=prompt_hash,
            source=SPOTCHECK_SOURCE,
            aspects=topics,
        )
        with engine.begin() as connection:
            labeled += write_teacher_labels(connection, [label], run_id=run_id)
    log.info(
        "spot-check: %d drawn, %d labeled, %d refused%s",
        len(drawn),
        labeled,
        refused,
        f", stopped ({stopped}{reason})" if stopped else "",
    )
    return SpotcheckOutcome(drawn=len(drawn), labeled=labeled, refused=refused, stopped=stopped)


def _matrix(rows: Sequence[Sequence[object]], start: int) -> NDArray[np.bool_]:
    k = len(ASPECTS)
    return np.array(
        [[bool(v) for v in row[start : start + k]] for row in rows], dtype=bool
    ).reshape(len(rows), k)


def _labeller(models: TeacherModels) -> str:
    if models.spotcheck is None:
        raise ValueError("config/models.yaml names no spot-check labeller")
    return models.spotcheck.labeller


def current_labeller(models: TeacherModels) -> str:
    """The model id tonight's spot-check labels are stored under."""
    return models.candidates[_labeller(models)].id


def weekly_agreement(
    connection: Connection, window: tuple[date, date], *, scored_as: str, labeller: str
) -> list[MetricRow]:
    """The champion's labels against `labeller`'s on the window's spot-check labels, so a week
    never mixes two labellers; `scored_as` is the name the champion's scores are stored under
    (`scoring.scores_version`). A `labeller.<model id>` row (no value, `n` labels) says whose."""
    start, end = window
    rows = connection.execute(
        text(_PAIRS),
        {
            "model": scored_as,
            "start": datetime.combine(start, datetime.min.time()),
            "stop": datetime.combine(end + timedelta(days=1), datetime.min.time()),
            "labeller": labeller,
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
        body = (
            f"agreement: reference labeller {reference.teacher_model}, "
            f"this week's labeller {labeller}"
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
    """The nightly stage: the configured labeller, its day count in a temporary file (the job's
    file system is gone by morning)."""
    import tempfile
    from datetime import UTC

    def now() -> datetime:
        return datetime.now(UTC)

    with httpx2.Client() as http, tempfile.TemporaryDirectory() as scratch:
        state = Path(scratch) / "gemini-requests.json"
        teacher = make_teacher(settings, http, state_path=state, clock=now)
        return run_spotcheck(engine, run_id=run_id, teacher=teacher, deadline=deadline, clock=clock)
