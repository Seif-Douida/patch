"""A Decision model's probabilities, kept so no review is ever asked twice (topics v2).

The label cache holds yes/no labels at one cut-off. Decision 2's cut-off is tuned after it answers,
so here every question's probability is kept, in `data/local/decision_scores.sqlite`: ids and
numbers, never review text.

`score_reviews` shares the work between several clients, one per API key, each with its own limiter
and at most one request in flight. A key that runs out of quota, or that Google keeps failing or
refusing, stops and hands its review back; the others carry on, and a rerun asks only for what's
missing. A review whose content Google blocks is counted and left without scores, never guessed.
Ctrl+C stops every worker after the request it's on; what's answered is already stored.

A prompt can ask about several reviews in one request (`together`): Google limits requests. When
it refuses one, its reviews are asked about again one by one, so a blocked review costs only itself.

`score_until_done` is for a run longer than one day's quota: it waits for the reset, or for Google
to come back, and goes on.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from patchpulse.labeling.decisions import Decider, content_blocked, refusal_code
from patchpulse.labeling.limits import QuotaExhaustedError, until_reset
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_v2 import DecisionPrompt

SCORES_FILE = "decision_scores.sqlite"  # in data/local
REFUSALS_IN_A_ROW = 5  # other than content blocks: the key or the request is wrong, not a review
PROGRESS_EVERY = 100
TIME_UP = "out of time"
QUOTA_SPENT, GOOGLE_DOWN = FOR_A_WHILE = ("daily quota", "Google unavailable")  # why a key stopped
# score_until_done: keys that stopped are tried again after each chunk.
CHUNK = 1_000
OUTAGE_PAUSE = timedelta(minutes=15)
RESET_MARGIN = timedelta(minutes=5)  # Google's clock and this one can differ a little
KEEP_GOING_MAX_S = 36 * 3600
_CHECK_S = 0.5  # how often the main thread looks up: a blocked wait ignores Ctrl+C on Windows
_BATCH = 500  # stays under SQLite's limit on query parameters
_SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_scores (
    review_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    scores TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (review_id, model, prompt_hash)
)
"""

log = logging.getLogger("patchpulse.labeling.decision_scores")


class ScoreStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(_SCHEMA)

    def put(self, review_id: int, scores: Mapping[str, float], *, model: str, digest: str) -> None:
        row = (review_id, model, digest, json.dumps(dict(scores)), datetime.now(UTC).isoformat())
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO decision_scores VALUES (?, ?, ?, ?, ?)", row)

    def get_many(
        self, review_ids: Iterable[int], *, model: str, digest: str
    ) -> dict[int, dict[str, float]]:
        ids = list(review_ids)
        found: dict[int, dict[str, float]] = {}
        with closing(sqlite3.connect(self.path)) as connection:
            for start in range(0, len(ids), _BATCH):
                chunk = ids[start : start + _BATCH]
                marks = ",".join("?" * len(chunk))
                rows = connection.execute(
                    "SELECT review_id, scores FROM decision_scores "  # noqa: S608 (only ? marks)
                    f"WHERE model = ? AND prompt_hash = ? AND review_id IN ({marks})",
                    [model, digest, *chunk],
                )
                found.update({int(i): json.loads(scores) for i, scores in rows})
        return found


@dataclass
class ScoreRun:
    cached: int
    remaining: int
    scored: int = 0
    refused: dict[str, int] = field(default_factory=dict)  # Google's code -> reviews
    stopped: dict[str, str] = field(default_factory=dict)  # "key 2" -> why it stopped early


def score_reviews(
    clients: Sequence[Decider],
    store: ScoreStore,
    reviews: Iterable[ReviewIn],
    prompt: DecisionPrompt,
    *,
    model: str,
    stop: Callable[[], bool] | None = None,
) -> ScoreRun:
    """Ask about every review without scores for this model and prompt, one worker per client.
    `stop` is asked before each request."""
    wanted = list(reviews)
    known = store.get_many([r.review_id for r in wanted], model=model, digest=prompt.digest)
    missing = [r for r in wanted if r.review_id not in known]
    total, size = len(missing), prompt.together
    todo = deque(missing[start : start + size] for start in range(0, total, size))  # requests
    run = ScoreRun(cached=len(wanted) - total, remaining=total)
    lock = threading.Lock()  # guards `todo`, `run` and the writes
    interrupted = threading.Event()

    def work(number: int, client: Decider) -> None:
        name = f"key {number}"
        refusals: list[ReviewIn] = []  # in a row, not content blocks

        def end(why: str, hand_back: list[ReviewIn] | None = None) -> None:
            with lock:
                run.stopped[name] = why
                if hand_back is not None:
                    todo.appendleft(hand_back)
            log.warning("%s stopped: %s", name, why)

        while not interrupted.is_set():
            with lock:
                if not todo:
                    return
                asked = todo.popleft()
            if stop is not None and stop():
                return end(TIME_UP, asked)
            try:
                answer = client.decide(*prompt.request(asked))
            except QuotaExhaustedError:
                return end(QUOTA_SPENT, asked)
            except TeacherUnavailableError:
                return end(GOOGLE_DOWN, asked)
            except TeacherRequestError as error:  # never Google's message: it could quote a review
                code = refusal_code(error)
                if len(asked) > 1:
                    log.warning("a request of %d reviews refused (%s)", len(asked), code)
                    with lock:
                        todo.extendleft([review] for review in reversed(asked))
                    continue
                (review,) = asked
                with lock:
                    run.refused[code] = run.refused.get(code, 0) + 1
                log.warning("review %d refused (%s)", review.review_id, code)
                refusals = [] if content_blocked(error) else [*refusals, review]
                if len(refusals) >= REFUSALS_IN_A_ROW:
                    return end(f"{REFUSALS_IN_A_ROW} refusals in a row")
                continue
            refusals = []
            with lock:
                for review_id, scores in prompt.answers(asked, answer.noul).items():
                    store.put(review_id, scores, model=model, digest=prompt.digest)
                before = run.scored
                run.scored += len(asked)
                run.remaining -= len(asked)
                if run.scored // PROGRESS_EVERY > before // PROGRESS_EVERY:
                    log.info("%s %s: %d of %d answered", model, prompt.name, run.scored, total)

    with ThreadPoolExecutor(max_workers=max(1, len(clients))) as pool:
        futures = [pool.submit(work, n, c) for n, c in enumerate(clients, start=1)]
        try:
            while wait(futures, timeout=_CHECK_S).not_done:
                pass
        except KeyboardInterrupt:
            interrupted.set()
            log.warning("stopping: each key finishes the request it's on")
            raise
        for future in futures:
            future.result()
    return run


def _utc_now() -> datetime:
    return datetime.now(UTC)


def score_until_done(
    clients: Sequence[Decider],
    store: ScoreStore,
    reviews: Iterable[ReviewIn],
    prompt: DecisionPrompt,
    *,
    model: str,
    chunk: int = CHUNK,
    max_s: float = KEEP_GOING_MAX_S,
    clock: Callable[[], datetime] = _utc_now,
    sleep: Callable[[float], None] = time.sleep,
) -> ScoreRun:
    """`score_reviews`, resumed after a spent quota or an outage, for at most `max_s` in all. A key
    Google refuses is left out from then on."""
    wanted = list(reviews)
    ids = [r.review_id for r in wanted]
    started = clock()
    total = ScoreRun(
        cached=len(store.get_many(ids, model=model, digest=prompt.digest)), remaining=0
    )
    keys = list(clients)
    for start in range(0, len(wanted), chunk):
        while True:
            run = score_reviews(keys, store, wanted[start : start + chunk], prompt, model=model)
            total.scored += run.scored
            why = [run.stopped.get(f"key {n}") for n in range(1, len(keys) + 1)]
            usable = [n for n, reason in enumerate(why) if reason in (None, *FOR_A_WHILE)]
            keys = [keys[n] for n in usable]
            if not keys or run.remaining == sum(run.refused.values()):  # all of them were asked
                break
            spent = all(why[n] == QUOTA_SPENT for n in usable)
            pause = until_reset(clock()) + RESET_MARGIN if spent else OUTAGE_PAUSE
            if (clock() - started + pause).total_seconds() > max_s:
                log.warning("giving up after %s", clock() - started)
                keys = []
                break
            log.warning(
                "%s: going on at %s UTC",
                "every key's daily quota is spent" if spent else "Google is unavailable",
                f"{clock() + pause:%H:%M}",
            )
            sleep(pause.total_seconds())
        for code, n in run.refused.items():
            total.refused[code] = total.refused.get(code, 0) + n
        total.stopped = run.stopped
        if not keys:
            break
        log.info("%d of %d answered", total.cached + total.scored, len(wanted))
    total.remaining = len(ids) - len(store.get_many(ids, model=model, digest=prompt.digest))
    return total
