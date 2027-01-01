"""What "What players say" (said.py) needs from outside: the reviews from the search index, the
models that write the sentences and the one that counts them. The nightly job and the test
(evals/said.py) share the writers and the counter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from patchpulse.agent.router import ModelRouter
from patchpulse.agent.said import (
    FINALISTS,
    MAX_DRAFTS,
    TOGETHER,
    Count,
    Days,
    Write,
)
from patchpulse.agent.search import day_key
from patchpulse.labeling.decision_scores import ScoreStore, score_reviews
from patchpulse.labeling.decisions import Decider
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.teachers import ModelConfig
from patchpulse.labeling.topics_v2 import DecisionPrompt
from patchpulse.retrieval.search import SearchFilters, query_filter

_PAGE = 1_000  # points listed a request
_TEXTS = 100  # texts read a request
# Tokens the counter reads, about: a request's instructions, a review, and each question about it.
_ASKING, _A_REVIEW, _A_QUESTION = 220, 180, 36


class UnfinishedError(RuntimeError):
    """The keys ran out, Google stopped answering or the time is up; the rest waits."""


@dataclass(frozen=True)
class IndexReviews:
    """The negative reviews the index holds, as of the night's data."""

    client: Any
    collection: str
    as_of_run_id: int

    def negative(self, appid: int, days: Days) -> list[int]:
        """Every one written on these days."""
        wanted = {day_key(day) for day in days.dates()}
        where = query_filter(
            appid,
            SearchFilters(
                start_day=day_key(days.first),
                end_day=day_key(days.last),
                voted_up=False,
                as_of_run_id=self.as_of_run_id,
            ),
        )
        found: list[int] = []
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=where,
                limit=_PAGE,
                offset=offset,
                with_payload=["day"],
                with_vectors=False,
            )
            found += [int(p.id) for p in points if p.payload["day"] in wanted]
            if offset is None:
                return found

    def texts(self, ids: Sequence[int]) -> dict[int, str]:
        """Their cleaned texts; a review that left the index is missing."""
        found: dict[int, str] = {}
        for start in range(0, len(ids), _TEXTS):
            points = self.client.retrieve(
                self.collection,
                list(ids[start : start + _TEXTS]),
                with_payload=["text"],
                with_vectors=False,
            )
            found |= {int(p.id): str(p.payload["text"]) for p in points}
        return found


def counter(
    clients: Sequence[Decider],
    store: ScoreStore,
    model: str,
    *,
    stop: Callable[[], bool] | None = None,
) -> Count:
    """The counter's answers, asked with every key at once and never twice, until `stop`."""

    def count(
        reviews: Sequence[ReviewIn], prompt: DecisionPrompt
    ) -> Mapping[int, Mapping[str, float]]:
        run = score_reviews(clients, store, reviews, prompt, model=model, stop=stop)
        if run.remaining > sum(run.refused.values()):
            why = "; ".join(f"{key}: {reason}" for key, reason in sorted(run.stopped.items()))
            raise UnfinishedError(f"{run.remaining} reviews still to ask ({why})")
        return store.get_many([r.review_id for r in reviews], model=model, digest=prompt.digest)

    return count


def counting_seconds(
    counted: int,
    read: int,
    model: ModelConfig,
    *,
    keys: int = 1,
    together: int = TOGETHER,
    writers: int = 2,
) -> float:
    """How long it takes, about, to ask about `counted` reviews and, for the drafts, `read` ones.
    Each key has its tokens a minute, and all of them share one limit on requests that look
    alike."""

    def seconds(reviews: int, questions: int) -> float:
        tokens = _ASKING + (_A_REVIEW + _A_QUESTION * questions) * together
        pace = keys * model.share(model.tpm) / tokens  # requests a minute
        if model.similar_per_minute is not None:
            pace = min(pace, model.similar_per_minute)
        return 60 * reviews / together / pace

    return seconds(counted, FINALISTS) + seconds(read, writers * MAX_DRAFTS)


def writer(router: ModelRouter) -> Write:
    def write(system: str, user: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        return router.generate("said", system, user, schema).data

    return write
