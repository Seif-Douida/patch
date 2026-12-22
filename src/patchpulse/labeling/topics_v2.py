"""Topics v2 (approved 22 Dec 2026): the 13 topics that will replace taxonomy v1's ten aspects.

Until the switch, `taxonomy.py` stays the list every model, table and page uses; this module holds
what the pilot, the new test set and the new training set are labelled with. Prompt d2 asks 14
yes/no questions: `gameplay_balance` is asked in two halves, and if the pilot shows labellers can't
tell them apart, `join_topics` makes them one topic again without asking anything twice.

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
ASKED: tuple[str, ...] = (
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
# A topic made of others: the undecided one, and v1's two that v2 splits (shown for comparison).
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
def prompt_d2() -> DecisionPrompt:
    text = files("patchpulse.labeling").joinpath("prompts/d2.md").read_text("utf-8")
    questions = {
        code: f"Does the review say something about `{code}`, as defined above?" for code in ASKED
    }
    identity = json.dumps(
        {"prompt": text, "questions": questions, "cleaning": CLEANING_VERSION},
        sort_keys=True,
        ensure_ascii=False,
    )
    return DecisionPrompt("d2", text, questions, hashlib.sha256(identity.encode()).hexdigest())


def labels_at(scores: Mapping[str, float], cutoff: float) -> frozenset[str]:
    """The topics whose probability reaches the cut-off; `off_topic` only on its own."""
    return resolve_off_topic(frozenset(code for code, p in scores.items() if p >= cutoff))


def join_topics(codes: frozenset[str]) -> frozenset[str]:
    """The 13 topics, with the gameplay halves as one."""
    return codes - set(HALVES) | {"gameplay_balance"} if codes & set(HALVES) else codes
