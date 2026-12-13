"""ADR-025 (Decision 1 plan Task 8): `patchpulse-ml reference build --teacher NAME` re-measures the
reference's agreement against the new labeller's labels on the silver holdout."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from patchpulse.labeling.cache import TEACHER_CACHE_FILE, LabelCache
from patchpulse.labeling.decision_labeller import decision_prompt_hash
from patchpulse.labeling.decisions import DecisionAnswer, DecisionUnavailableError
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models import monitor_cli
from patchpulse.monitoring.reference import read_reference

SECRET = "SECRET-REVIEW-TEXT-ref"
TRAIN = list(range(1, 41))
HOLDOUT = list(range(101, 131))  # two batches: 20, then 10
CACHE_NAME = "decisions/gemini-decision-1"


class FakeDecider:
    """Answers `performance` for every review; raises an outage from call `fail_from` on."""

    def __init__(self, *, fail_from: int | None = None) -> None:
        self.calls = 0
        self.fail_from = fail_from

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.calls += 1
        if self.fail_from is not None and self.calls >= self.fail_from:
            raise DecisionUnavailableError(503, "overloaded")
        probs = {key: 0.9 if key == "performance" else 0.05 for key in questions}
        return DecisionAnswer(probs, input_tokens=1_900)


class FakeScorer:
    """Says `performance` for every review."""

    artifact = SimpleNamespace(version="20261013T000000Z", cuts=lambda: [0.5] * len(ASPECTS))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        probs = np.full((len(texts), len(ASPECTS)), 0.1)
        probs[:, ASPECTS.index("performance")] = 0.9
        return probs

    def labels(self, probs: np.ndarray) -> np.ndarray:
        return probs >= 0.5


def silver_frame(ids: list[int], aspect: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"review_id": ids} | {code: [code == aspect] * len(ids) for code in ASPECTS}
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    ids = [*TRAIN, *HOLDOUT]
    snapshot = SimpleNamespace(
        reviews=pd.DataFrame(
            {
                "review_id": ids,
                "appid": [1] * len(ids),
                "voted_up": [False] * len(ids),
                "text": [f"{SECRET} {i}" for i in ids],
                "language": ["english"] * len(ids),
            }
        ),
        games=pd.DataFrame({"appid": [1], "name": ["Test Game"]}),
    )
    # Gemma's silver holdout says `content`; Decision 1 and the champion say `performance`.
    silver = SimpleNamespace(
        train=silver_frame(TRAIN, "content"), holdout=silver_frame(HOLDOUT, "content")
    )
    monkeypatch.setattr(monitor_cli, "load_snapshot", lambda data_dir: snapshot)
    monkeypatch.setattr(monitor_cli, "load_silver", lambda data_dir: silver)
    monkeypatch.setattr(monitor_cli, "load_scorer", lambda champion: FakeScorer())
    settings = SimpleNamespace(data_dir=tmp_path / "local", gemini_api_key=None)
    return SimpleNamespace(settings=settings, out=tmp_path / "reference.json", tmp=tmp_path)


def build(world: SimpleNamespace, **kwargs: Any) -> int:
    return monitor_cli._reference_build(world.settings, champion=world.tmp, out=world.out, **kwargs)


def test_reference_build_with_decision_teacher_asks_only_missing(
    world: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = LabelCache(world.settings.data_dir / TEACHER_CACHE_FILE)
    cached = HOLDOUT[:10]
    cache.put_many(
        {i: frozenset({"performance"}) for i in cached},
        model=CACHE_NAME,
        prompt_hash=decision_prompt_hash(),
        created_at=datetime(2026, 12, 7, tzinfo=UTC),
    )
    decider = FakeDecider()

    code = build(world, teacher="gemini-decision-1", decider=decider)

    assert code == 0
    assert decider.calls == len(HOLDOUT) - len(cached)
    reference = read_reference(world.out)
    assert reference.teacher_model == "gemini-decision-1"
    assert reference.teacher_agreement_macro_f1 == pytest.approx(1.0)  # both say performance
    out = capsys.readouterr().out
    assert "gemini-decision-1" in out
    assert "30 of 30" in out
    assert SECRET not in out


def test_reference_build_without_a_teacher_is_unchanged(world: SimpleNamespace) -> None:
    assert build(world) == 0

    reference = read_reference(world.out)
    assert reference.teacher_model is None
    assert reference.teacher_agreement_macro_f1 == pytest.approx(0.0)  # Gemma's silver: content
    assert "teacher_model" in json.loads(world.out.read_text(encoding="utf-8"))


def test_reference_build_stops_with_the_labels_cached(
    world: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    decider = FakeDecider(fail_from=25)  # in the second batch: the first batch's 20 are kept

    code = build(world, teacher="gemini-decision-1", decider=decider)

    assert code == 1
    assert not world.out.exists()
    assert "labels so far are cached; run it again" in capsys.readouterr().err
    cache = LabelCache(world.settings.data_dir / TEACHER_CACHE_FILE)
    missing = cache.missing(HOLDOUT, model=CACHE_NAME, prompt_hash=decision_prompt_hash())
    assert len(missing) == len(HOLDOUT) - 20


def test_reference_build_needs_a_decisions_teacher(
    world: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    assert build(world, teacher="gemma-4-31b", decider=FakeDecider()) == 2
    assert build(world, teacher="no-such-model", decider=FakeDecider()) == 2
    assert "decisions" in capsys.readouterr().err
    assert not world.out.exists()
