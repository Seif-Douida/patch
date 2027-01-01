"""The teacher candidates, from config/models.yaml (plan Task 7; limits in docs/budget.md).

Two providers (ADR-020):

- `gemini` (the default): Google's free tier. Each model's limits are read from Seif's AI Studio
  dashboard and are per project, so PatchPulse uses only `use_fraction` of each and leaves the rest
  to everything else on the project (the Phase 5 agent shares it).
- `openai_compat`: a self-hosted, OpenAI-style server with no rate limits. Its address and key live
  in `.env` (PP_LLM_SERVER_URL, PP_LLM_SERVER_KEY), never in this public file.

`json_mode` and `system_instruction` record what the provider accepted for that model in a live
test; Gemma 3 refused system instructions on Gemini. A model's labels are cached under
`cache_name`, so the same model served by two providers never shares labels.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, model_validator

# Relative to the working directory: the repo root.
MODELS_FILE = Path("config") / "models.yaml"


class ModelConfigError(ValueError):
    """models.yaml is missing, malformed or inconsistent; the message says where."""


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["gemini", "openai_compat", "decisions"] = "gemini"
    id: str = Field(min_length=1)  # the name the provider's API expects
    # Free-tier limits: required for Google's models (Gemini, Decisions), absent for a self-hosted
    # server.
    rpm: PositiveInt | None = None
    tpm: PositiveInt | None = None
    rpd: PositiveInt | None = None
    json_mode: bool
    system_instruction: bool
    use_fraction: float = Field(default=0.5, gt=0, le=1)
    even_pace: bool = False  # spread requests over the minute instead of sending them in bursts
    # Requests a minute that differ only by their review, over every key at once: Google refuses
    # them past a rate it doesn't publish. Measured, so `use_fraction` doesn't apply.
    similar_per_minute: PositiveInt | None = None

    @model_validator(mode="after")
    def _gemini_has_limits(self) -> ModelConfig:
        missing = [name for name in ("rpm", "tpm", "rpd") if getattr(self, name) is None]
        if self.provider in ("gemini", "decisions") and missing:
            raise ValueError(f"a Google model needs its free-tier limits: {', '.join(missing)}")
        return self

    @property
    def cache_name(self) -> str:
        return self.id if self.provider == "gemini" else f"{self.provider}/{self.id}"

    def share(self, limit: int | None) -> int:
        """PatchPulse's part of a free-tier limit: `use_fraction` of it, at least 1."""
        if limit is None:
            raise ValueError(f"{self.id} has no free-tier limits ({self.provider})")
        return max(1, math.floor(limit * self.use_fraction))


class AgentModels(BaseModel):
    """A model chain, tried in order: the Phase 5 agent's (design D8, Gemini candidates only) or
    the Phase 6 judge's (design D5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chain: list[str] = Field(min_length=1)


class SpotcheckModels(BaseModel):
    """The nightly spot-check's labeller, a `decisions` model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    labeller: str


class TeacherModels(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidates: dict[str, ModelConfig] = Field(min_length=1)
    # The bake-off winner (plan Task 9); None until then.
    teacher: str | None = None
    agent: AgentModels | None = None
    # Phase 6's judge (design D5): never one of the agent's models (spec §10.7). The CI eval gate
    # replays its recorded verdicts by this chain.
    judge: AgentModels | None = None
    # The nightly online judge's own chain (ADR-025); without it, the judge's.
    online_judge: AgentModels | None = None
    spotcheck: SpotcheckModels | None = None

    @model_validator(mode="after")
    def _teacher_is_a_candidate(self) -> TeacherModels:
        if self.teacher is not None and self.teacher not in self.candidates:
            raise ValueError(f"teacher {self.teacher!r} is not one of the candidates")
        return self

    @model_validator(mode="after")
    def _spotcheck_labeller_is_a_candidate(self) -> TeacherModels:
        if self.spotcheck is None:
            return self
        labeller = self.spotcheck.labeller
        if labeller not in self.candidates:
            raise ValueError(f"spot-check labeller {labeller!r} is not a candidate")
        if self.candidates[labeller].provider != "decisions":
            raise ValueError(f"spot-check labeller {labeller!r} must be a Decision model")
        return self

    @model_validator(mode="after")
    def _agent_chain_is_gemini(self) -> TeacherModels:
        for name in self.agent.chain if self.agent else []:
            if name not in self.candidates:
                raise ValueError(f"agent model {name!r} is not a candidate")
            if self.candidates[name].provider != "gemini":
                raise ValueError(f"agent model {name!r} must be a Gemini model (free tier)")
        return self

    @model_validator(mode="after")
    def _judge_differs_from_the_agent(self) -> TeacherModels:
        """The judge is another model: no judge model (Phase 6's or the nightly's) may have the id
        of one of the agent's, whatever its name or provider (spec §10.7)."""
        chain = self.agent.chain if self.agent else []
        agent_ids = {self.candidates[name].id for name in chain if name in self.candidates}
        judges = [*(self.judge.chain if self.judge else [])]
        judges += self.online_judge.chain if self.online_judge else []
        for name in judges:
            if name not in self.candidates:
                raise ValueError(f"judge model {name!r} is not a candidate")
            if self.candidates[name].id in agent_ids:
                raise ValueError(
                    f"judge model {name!r} is one of the agent's models "
                    f"({self.candidates[name].id}); the judge must be a different model"
                )
        return self


def load_model_config(path: Path = MODELS_FILE) -> TeacherModels:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        return TeacherModels.model_validate(document)
    except (OSError, yaml.YAMLError) as error:
        raise ModelConfigError(f"{path}: {error}") from error
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'file'}: {issue['msg']}"
            for issue in error.errors()
        )
        raise ModelConfigError(f"{path}: {problems}") from None
