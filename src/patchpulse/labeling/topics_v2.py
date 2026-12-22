"""Topics v2 (approved 22 Dec 2026): the 15 topics that will replace taxonomy v1's ten aspects.

Until the switch, `taxonomy.py` stays the list every model, table and page uses; this module holds
what the pilot, the new test set and the new training set are labelled with. Two lists:

- `PILOT_ASKED`, the 14 questions of prompt d2, frozen with it: the pilot was labelled with them.
- `TOPICS`, prompt d3's 15. After the pilot, gameplay stays in two halves; `off_topic` is gone (the
  labellers couldn't tell a joke from a review with no topic, and nothing needed it);
  `community` and `enjoyment` are new. A review with none of the 15 has no topic.

A `DecisionPrompt` is what a Decision model is asked. Its digest names the stored probabilities;
the cut-off isn't part of it, because a cut-off is applied to them afterwards.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files

from patchpulse.labeling.decision_labeller import (
    aspect_questions,
    decision_prompt_hash,
    load_decision_prompt,
)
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
TOPICS: tuple[str, ...] = (
    "performance",
    "stability_bugs",
    *HALVES,
    "enjoyment",
    "content",
    "mods",
    "monetization",
    "online_servers",
    "community",
    "story_characters",
    "graphics_sound",
    "ux_controls",
    "access_drm",
    "developer_trust",
)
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

    def input_for(self, review: ReviewIn) -> str:
        """The prompt, a blank line, then the review as one JSON object, cleaned as everywhere."""
        item = {
            "game": review.game,
            "thumbs": "up" if review.voted_up else "down",
            "text": clean_text(review.text),
        }
        return self.text + "\n" + json.dumps(item, ensure_ascii=False)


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
