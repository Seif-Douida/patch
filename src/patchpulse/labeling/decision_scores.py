"""A Decision model's probabilities, kept so no review is ever asked twice (topics v2).

The label cache holds yes/no labels at one cut-off. Decision 2's cut-off is tuned after it answers,
so here every question's probability is kept, in `data/local/decision_scores.sqlite`: ids and
numbers, never review text.

`score_reviews` shares the work between several clients, one per API key, each with its own limiter
and at most one request in flight. A key that runs out of quota, or that Google keeps failing or
refusing, stops and hands its review back; the others carry on, and a rerun asks only for what's
missing. A review whose content Google blocks is counted and left without scores, never guessed.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from patchpulse.labeling.decisions import Decider, content_blocked, refusal_code
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_v2 import DecisionPrompt

SCORES_FILE = "decision_scores.sqlite"  # in data/local
REFUSALS_IN_A_ROW = 5  # other than content blocks: the key or the request is wrong, not a review
PROGRESS_EVERY = 100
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
) -> ScoreRun:
    """Ask about every review without scores for this model and prompt, one worker per client."""
    wanted = list(reviews)
    known = store.get_many([r.review_id for r in wanted], model=model, digest=prompt.digest)
    todo = deque(r for r in wanted if r.review_id not in known)
    run = ScoreRun(cached=len(wanted) - len(todo), remaining=len(todo))
    total = len(todo)
    lock = threading.Lock()  # guards `todo`, `run` and the writes

    def work(number: int, client: Decider) -> None:
        name = f"key {number}"
        refusals: list[ReviewIn] = []  # in a row, not content blocks

        def stop(why: str, hand_back: ReviewIn | None = None) -> None:
            with lock:
                run.stopped[name] = why
                if hand_back is not None:
                    todo.appendleft(hand_back)
            log.warning("%s stopped: %s", name, why)

        while True:
            with lock:
                if not todo:
                    return
                review = todo.popleft()
            try:
                answer = client.decide(prompt.input_for(review), prompt.questions)
            except QuotaExhaustedError:
                return stop("daily quota", review)
            except TeacherUnavailableError:
                return stop("Google unavailable", review)
            except TeacherRequestError as error:  # never Google's message: it could quote a review
                code = refusal_code(error)
                with lock:
                    run.refused[code] = run.refused.get(code, 0) + 1
                log.warning("review %d refused (%s)", review.review_id, code)
                refusals = [] if content_blocked(error) else [*refusals, review]
                if len(refusals) >= REFUSALS_IN_A_ROW:
                    return stop(f"{REFUSALS_IN_A_ROW} refusals in a row")
                continue
            refusals = []
            with lock:
                store.put(review.review_id, answer.noul, model=model, digest=prompt.digest)
                run.scored += 1
                run.remaining -= 1
                if run.scored % PROGRESS_EVERY == 0:
                    log.info("%s %s: %d of %d answered", model, prompt.name, run.scored, total)

    with ThreadPoolExecutor(max_workers=max(1, len(clients))) as pool:
        for future in [pool.submit(work, n, c) for n, c in enumerate(clients, start=1)]:
            future.result()
    return run
