"""How the 15 topics were agreed on (22 Dec 2026), and what a Decision model is asked about them.

- `PILOT_ASKED`, the 14 questions of prompt d2, frozen with it: the pilot was labelled with them.
- `TOPICS`, the taxonomy's 15 and prompt d3's. After the pilot, gameplay stays in two halves;
  `off_topic` is gone (the labellers couldn't tell a joke from a review with no topic, and nothing
  needed it); `community` and `enjoyment` are new. A review with none of the 15 has no topic.
- Prompt d4 made the labels the model learns from, and makes the nightly spot-check's.

A `DecisionPrompt` is what a Decision model is asked. Its digest names the stored probabilities;
the cut-off isn't part of it, because a cut-off is applied to them afterwards.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files

from patchpulse.labeling.decision_labeller import (
    aspect_questions,
    decision_prompt_hash,
    load_decision_prompt,
)
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.labeling.teacher import ReviewIn, resolve_off_topic
from patchpulse.models.text import CLEANING_VERSION, clean_text

HALVES = ("balance_difficulty", "gameplay_design")  # of gameplay_balance
PILOT_ASKED: tuple[str, ...] = (
    "performance",
    "stability_bugs",
    *HALVES,
    "content",
    "mods",
    "monetization",
    "online_servers",
    "story_characters",
    "graphics_sound",
    "ux_controls",
    "access_drm",
    "developer_trust",
    "off_topic",
)
TOPICS = ASPECTS
# Where Decision 2's answers to prompt d4 become a yes: the pilot's second and third rounds.
TEACHER_CUTOFF = 0.45
TEACHER_OWN_CUTOFFS: dict[str, float] = {"enjoyment": 0.15, "community": 0.2}
# v1's topics that v2 splits, shown beside their halves in the pilot's report.
JOINED: dict[str, tuple[str, str]] = {
    "gameplay_balance": HALVES,
    "story_world": ("story_characters", "graphics_sound"),
    "platform_policy": ("access_drm", "developer_trust"),
}


@dataclass(frozen=True)
class DecisionPrompt:
    name: str
    text: str
    questions: Mapping[str, str]  # topic code -> its yes/no question
    digest: str
    together: int = 1  # reviews in a request

    def input_for(self, review: ReviewIn) -> str:
        """The prompt, a blank line, then the review as one JSON object, cleaned as everywhere."""
        return self.text + "\n" + json.dumps(_item(review), ensure_ascii=False)

    def request(self, reviews: Sequence[ReviewIn]) -> tuple[str, dict[str, str]]:
        """The input and questions about up to `together` reviews. With several, each review has a
        number, and every question names its own ("Does review 2 ...")."""
        if self.together == 1:
            (review,) = reviews
            return self.input_for(review), dict(self.questions)
        numbered = list(enumerate(reviews, start=1))
        lines = [json.dumps({"review": n, **_item(r)}, ensure_ascii=False) for n, r in numbered]
        questions = {
            f"r{n}_{key}": text.replace("the review", f"review {n}", 1)
            for n, _ in numbered
            for key, text in self.questions.items()
        }
        return "\n".join([self.text, *lines]), questions

    def answers(
        self, reviews: Sequence[ReviewIn], given: Mapping[str, float]
    ) -> dict[int, dict[str, float]]:
        """Each review's own answers, out of its request's."""
        if self.together == 1:
            return {reviews[0].review_id: dict(given)}
        return {
            r.review_id: {key: given[f"r{n}_{key}"] for key in self.questions}
            for n, r in enumerate(reviews, start=1)
        }


def _item(review: ReviewIn) -> dict[str, str]:
    return {
        "game": review.game,
        "thumbs": "up" if review.voted_up else "down",
        "text": clean_text(review.text),
    }


def prompt_d1() -> DecisionPrompt:
    """What the nightly asks Decision 1 (ADR-025), for the test of Decision 2 against it."""
    return DecisionPrompt("d1", load_decision_prompt(), aspect_questions(), decision_prompt_hash())


@functools.cache
def _topics_prompt(name: str, topics: tuple[str, ...]) -> DecisionPrompt:
    text = files("patchpulse.labeling").joinpath(f"prompts/{name}.md").read_text("utf-8")
    questions = {
        code: f"Does the review say something about `{code}`, as defined above?" for code in topics
    }
    identity = json.dumps(
        {"prompt": text, "questions": questions, "cleaning": CLEANING_VERSION},
        sort_keys=True,
        ensure_ascii=False,
    )
    return DecisionPrompt(name, text, questions, hashlib.sha256(identity.encode()).hexdigest())


def prompt_d2() -> DecisionPrompt:
    return _topics_prompt("d2", PILOT_ASKED)


def prompt_d3() -> DecisionPrompt:
    return _topics_prompt("d3", TOPICS)


def prompt_d4() -> DecisionPrompt:
    """d3 with `enjoyment` and `community` defined by meaning; the other topics word for word."""
    return _topics_prompt("d4", TOPICS)


def labels_at(
    scores: Mapping[str, float], cutoff: float, *, own: Mapping[str, float] | None = None
) -> frozenset[str]:
    """The topics whose probability reaches the cut-off, or their `own` one; `off_topic` only on
    its own."""
    cutoffs = own or {}
    return resolve_off_topic(
        frozenset(code for code, p in scores.items() if p >= cutoffs.get(code, cutoff))
    )


def teacher_rule_hash() -> str:
    """Names the nightly spot-check's labels: it changes with prompt d4 or a cut-off."""
    rule = [prompt_d4().digest, TEACHER_CUTOFF, sorted(TEACHER_OWN_CUTOFFS.items())]
    return hashlib.sha256(json.dumps(rule).encode()).hexdigest()


def teacher_labels(scores: Mapping[str, float]) -> frozenset[str]:
    """Decision 2's topics for a review, from its answers to prompt d4."""
    return labels_at(scores, TEACHER_CUTOFF, own=TEACHER_OWN_CUTOFFS)
