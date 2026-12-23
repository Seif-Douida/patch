"""The Decision labeller (ADR-025): Gemini Decision 1 answers ten yes/no questions per review.

- **Prompt:** `prompts/d1.md`, public, with only invented examples: prompt v1's definitions, rules
  and examples, without its output format. It opens the shared input; the review follows as one
  JSON object (`game`, `thumbs`, `text`, cleaned as for v1), so no review can pass for an
  instruction outside it.
- **Questions:** one per aspect of taxonomy v1, keyed by its code, in taxonomy order. An aspect is
  in the label when its probability is at least `YES_CUTOFF`, fixed before the gold-set test and
  never tuned. `off_topic` stays exclusive, as v1's parser makes it.
- **One request per review.** A refused request (a blocked review, a malformed answer) skips that
  review, which is never guessed; an outage or a spent quota is raised for the caller to handle.
- **Identity:** `decision_prompt_hash()` covers d1, the questions, the cut-off and the cleaning, so
  a change to any of them starts a fresh label cache and names the spot-check's labels.

Nothing here logs review text or Google's messages: only ids and the API's error code.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from patchpulse.labeling.decisions import Decider, DecisionError, refusal_code
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import Batch, TeacherLabel, batch_items, resolve_off_topic
from patchpulse.models.text import CLEANING_VERSION

log = logging.getLogger("patchpulse.labeling.decision_labeller")

DECISION_MODEL = "gemini-decision-1"  # config/models.yaml's id
DECISION_PROMPT_VERSION = "d1"
YES_CUTOFF = 0.5


@functools.cache
def load_decision_prompt() -> str:
    path = files("patchpulse.labeling").joinpath(f"prompts/{DECISION_PROMPT_VERSION}.md")
    return path.read_text("utf-8")


def aspect_questions() -> dict[str, str]:
    """One yes/no question per aspect code, in taxonomy order."""
    return {
        code: (
            f'Does the review discuss `{code}`, as "The aspects" above defines it? '
            "Answer yes only when it says something about it."
        )
        for code in V1_ASPECTS
    }


def decision_prompt_hash() -> str:
    """Changes with d1, the questions, the cut-off or the cleaning."""
    identity = json.dumps(
        {
            "prompt": load_decision_prompt(),
            "questions": aspect_questions(),
            "cutoff": YES_CUTOFF,
            "cleaning": CLEANING_VERSION,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def review_input(item: Mapping[str, Any]) -> str:
    """The shared input: d1, a blank line, then the review as one JSON object."""
    review = {key: item[key] for key in ("game", "thumbs", "text")}
    return load_decision_prompt() + "\n" + json.dumps(review, ensure_ascii=False)


@dataclass(frozen=True)
class DecisionLabeller:
    """A `teacher.BatchLabeller` asking Gemini Decision 1, one review at a time."""

    client: Decider

    def prompt_hash(self) -> str:
        return decision_prompt_hash()

    def label(self, batch: Batch, *, stop: Callable[[], bool] | None = None) -> list[TeacherLabel]:
        questions = aspect_questions()
        labels: list[TeacherLabel] = []
        for review_id, item in zip(batch.review_ids, batch_items(batch), strict=True):
            if stop is not None and stop():
                log.info("out of time: the batch's other reviews are left out")
                break
            try:
                answer = self.client.decide(review_input(item), questions)
            except DecisionError as error:  # never Google's message: it could quote the review
                log.warning("review %d skipped: refused (%s)", review_id, refusal_code(error))
                continue
            codes = frozenset(code for code, p in answer.noul.items() if p >= YES_CUTOFF)
            labels.append(TeacherLabel(review_id, resolve_off_topic(codes)))
        return labels
