"""`backfill-reports`' scripted model and the four reports its tests write."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

from agent_fixtures import ESTIMATES, make_bundle

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.prompts import PROMPT_NAMES, load_prompt
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.llm import LLMResponse, TeacherUnavailableError

START = datetime(2026, 10, 11, 10, 0, tzinfo=UTC)
CHAIN = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
TODAY = date(2026, 10, 11)
ANSWERS: dict[str, dict[str, Any]] = {
    "gather": {"calls": []},
    "draft": {"findings": [], "claims": []},
}


class Scripted:
    """A model with a day's budget of answers; past it, the daily quota is used up. Its first
    `fail_first` calls meet Gemini's "high demand" outage."""

    def __init__(self, budget: int = 1_000, *, fail_first: int = 0, garbled: bool = False) -> None:
        self.budget = budget
        self.fail_first = fail_first
        self.garbled = garbled  # answers, but never in JSON
        self.calls = 0
        self.by_prompt = {load_prompt(name).text: name for name in PROMPT_NAMES}

    def generate(self, system: str, user: str, *, json_schema: Any, **_: Any) -> LLMResponse:
        self.calls += 1
        if self.calls <= self.fail_first:
            raise TeacherUnavailableError(503, "This model is currently experiencing high demand.")
        if self.calls > self.budget:
            raise QuotaExhaustedError("the day's requests are used up")
        if self.garbled:
            return LLMResponse("Sure! Here is the plan.", 900, 120, "STOP")
        return LLMResponse(json.dumps(ANSWERS[self.by_prompt[system]]), 900, 120, "STOP")


def four_reports(run_id: int = 1, today: date = TODAY) -> Bundle:
    """The agent tests' bundle with estimates for p0 too: four reports to write."""
    bundle = make_bundle()
    game, *others = bundle.games
    older = tuple(replace(e, bundle_id="p0", patch_ids=("p0",)) for e in ESTIMATES)
    return replace(
        bundle,
        data_version=run_id,
        built_on=today,
        games=(replace(game, estimates=ESTIMATES + older), *others),
    )
