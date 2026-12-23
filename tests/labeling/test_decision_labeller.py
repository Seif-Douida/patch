"""The Decision labeller (Decision 1 plan Task 2): ten yes/no questions per review, prompt d1."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from patchpulse.labeling import decision_labeller
from patchpulse.labeling.decision_labeller import (
    YES_CUTOFF,
    DecisionLabeller,
    aspect_questions,
    decision_prompt_hash,
    load_decision_prompt,
    review_input,
)
from patchpulse.labeling.decisions import DecisionAnswer, DecisionError, DecisionUnavailableError
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import ReviewIn, TeacherLabel, make_batches

SECRET = "SECRET-REVIEW-TEXT-7d1"


class FakeDecider:
    """Answers each review from `yes` (review text -> codes answered yes); raises `errors[text]`."""

    def __init__(
        self,
        yes: Mapping[str, Mapping[str, float]] | None = None,
        errors: Mapping[str, Exception] | None = None,
    ) -> None:
        self.yes = dict(yes or {})
        self.errors = dict(errors or {})
        self.calls: list[tuple[str, dict[str, str]]] = []

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.calls.append((input_text, dict(questions)))
        item = json.loads(input_text[input_text.rindex("{") :])
        if item["text"] in self.errors:
            raise self.errors[item["text"]]
        probs = self.yes.get(item["text"], {})
        return DecisionAnswer({key: probs.get(key, 0.05) for key in questions}, input_tokens=900)


def review(review_id: int, text: str) -> ReviewIn:
    return ReviewIn(review_id=review_id, game="Test Game", voted_up=False, text=text)


def batch_of(*texts: str) -> Any:
    (batch,) = make_batches([review(i, text) for i, text in enumerate(texts, start=1)])
    return batch


def test_one_request_per_review_with_ten_questions() -> None:
    decider = FakeDecider()

    DecisionLabeller(decider).label(batch_of("one", "two", "three"))

    assert len(decider.calls) == 3
    for (input_text, questions), text in zip(decider.calls, ["one", "two", "three"], strict=True):
        assert list(questions) == list(V1_ASPECTS)
        assert input_text.startswith(load_decision_prompt())
        assert json.loads(input_text[input_text.rindex("{") :]) == {
            "game": "Test Game",
            "thumbs": "down",
            "text": text,
        }


def test_cutoff_is_inclusive_at_half() -> None:
    decider = FakeDecider({"edge": {"performance": 0.5, "content": 0.49}})

    labels = DecisionLabeller(decider).label(batch_of("edge"))

    assert YES_CUTOFF == 0.5
    assert labels == [TeacherLabel(1, frozenset({"performance"}))]


def test_off_topic_gives_way_to_a_named_aspect() -> None:
    """As in prompt v1's parser: off_topic is exclusive, so the named aspects win."""
    decider = FakeDecider(
        {"meme": {"off_topic": 0.9, "story_world": 0.8}, "joke": {"off_topic": 0.9}}
    )

    labels = DecisionLabeller(decider).label(batch_of("meme", "joke"))

    assert labels == [
        TeacherLabel(1, frozenset({"story_world"})),
        TeacherLabel(2, frozenset({"off_topic"})),
    ]


def test_blocked_review_is_skipped_not_guessed(caplog: pytest.LogCaptureFixture) -> None:
    blocked = DecisionError(400, "safety: The input was blocked.", code="safety")
    decider = FakeDecider(errors={SECRET: blocked})
    caplog.set_level(logging.DEBUG)

    labels = DecisionLabeller(decider).label(batch_of("first", SECRET, "third"))

    assert [label.review_id for label in labels] == [1, 3]
    assert "review 2" in caplog.text
    assert "safety" in caplog.text
    assert SECRET not in caplog.text
    assert "The input was blocked" not in caplog.text  # Google's message: the code only


def test_outage_propagates() -> None:
    decider = FakeDecider(errors={"two": DecisionUnavailableError(503, "overloaded")})

    with pytest.raises(DecisionUnavailableError):
        DecisionLabeller(decider).label(batch_of("one", "two", "three"))


def test_stop_is_asked_before_each_review() -> None:
    decider = FakeDecider()
    asked = iter([False, False, True])

    labels = DecisionLabeller(decider).label(batch_of("a", "b", "c"), stop=lambda: next(asked))

    assert len(decider.calls) == 2
    assert [label.review_id for label in labels] == [1, 2]


def test_prompt_hash_changes_with_questions_or_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    original = decision_prompt_hash()
    assert decision_prompt_hash() == original
    assert DecisionLabeller(FakeDecider()).prompt_hash() == original

    monkeypatch.setattr(decision_labeller, "YES_CUTOFF", 0.6)
    assert decision_prompt_hash() != original
    monkeypatch.undo()

    changed = {**aspect_questions(), "performance": "Is it fast?"}
    monkeypatch.setattr(decision_labeller, "aspect_questions", lambda: changed)
    assert decision_prompt_hash() != original


def test_d1_has_no_output_format_section_and_names_every_aspect() -> None:
    prompt = load_decision_prompt()

    assert all(f"`{code}`" in prompt for code in V1_ASPECTS)
    assert "JSON array" not in prompt
    assert "## Output" not in prompt
    assert all(f"`{code}`" in aspect_questions()[code] for code in V1_ASPECTS)


# Recorded in ADR-025 part 1 before the first request: changing d1, the questions, the cut-off or
# the cleaning changes this hash and needs a new ADR entry (and a fresh gold-set test).
D1_HASH_ADR_025 = "867ce34a707754156de7dfa887a8c5ab3acf254524124bff30af341f838c57a5"


def test_d1_is_frozen_as_adr_025_records() -> None:
    assert decision_prompt_hash() == D1_HASH_ADR_025


def test_d1_ends_with_one_newline() -> None:
    """As the repo's end-of-file-fixer leaves it, so a commit can't change the frozen hash."""
    raw = (Path(decision_labeller.__file__).parent / "prompts" / "d1.md").read_bytes()

    assert raw.endswith(b"\n")
    assert not raw.endswith(b"\n\n")


def test_review_input_is_d1_a_blank_line_then_the_json() -> None:
    item = {"game": "G", "thumbs": "up", "text": "T"}

    assert review_input(item) == (
        load_decision_prompt() + '\n{"game": "G", "thumbs": "up", "text": "T"}'
    )
