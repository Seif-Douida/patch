"""`patchpulse-ml teacher decision-test` (Decision 1 plan Task 3): what it does before a request."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pandas as pd
import pytest

from patchpulse.labeling.cache import TEACHER_CACHE_FILE, LabelCache
from patchpulse.labeling.decision_labeller import decision_prompt_hash
from patchpulse.labeling.gold import SAMPLE_FILE
from patchpulse.labeling.taxonomy import V1_ASPECTS
from patchpulse.labeling.teacher import prompt_hash
from patchpulse.models.cli import main

MODELS = """candidates:
  gemma-4-31b:
    id: gemma-4-31b-it
    rpm: 30
    tpm: 16000
    rpd: 14400
    json_mode: true
    system_instruction: true
  selfhosted-gemma-4-31b:
    provider: openai_compat
    id: gemma-4-31b-it
    json_mode: true
    system_instruction: true
  gemini-decision-1:
    provider: decisions
    id: gemini-decision-1
    rpm: 200
    tpm: 50000
    rpd: 10000
    json_mode: false
    system_instruction: false
"""
DEV = [11, 12, 13, 14]
WHEN = datetime(2026, 12, 6, tzinfo=UTC)


def lab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[object]:
    """A lab with config, a gold sample and no snapshot; returns the HTTP requests attempted."""
    for name in list(os.environ):
        if name.startswith(("PP_", "MLFLOW_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.yaml").write_text(MODELS, encoding="utf-8")
    gold = tmp_path / "data" / "gold"
    gold.mkdir(parents=True)
    sample = pd.DataFrame({"review_id": [*DEV, 21, 22], "split": ["dev"] * 4 + ["test"] * 2})
    sample.to_csv(gold / SAMPLE_FILE, index=False)
    requests: list[object] = []
    monkeypatch.setattr(httpx2.Client, "send", lambda *args, **kwargs: requests.append(args))
    return requests


def cache(tmp_path: Path) -> LabelCache:
    return LabelCache(tmp_path / "data" / "local" / TEACHER_CACHE_FILE)


def cached(store: LabelCache, ids: list[int], *, model: str, digest: str) -> None:
    store.put_many(
        {i: frozenset({"content"}) for i in ids}, model=model, prompt_hash=digest, created_at=WHEN
    )


def test_decision_test_check_asks_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = lab(monkeypatch, tmp_path)
    store = cache(tmp_path)
    cached(store, DEV, model="openai_compat/gemma-4-31b-it", digest=prompt_hash())
    cached(store, DEV[:3], model="gemma-4-31b-it", digest=prompt_hash())
    cached(store, DEV[:1], model="decisions/gemini-decision-1", digest=decision_prompt_hash())

    # No Gemini key, no MLflow and no snapshot: --check needs none of them.
    assert main(["teacher", "decision-test", "--check"]) == 0

    out = capsys.readouterr().out
    assert decision_prompt_hash() in out
    assert "selfhosted-gemma-4-31b: 4 of 4 cached" in out
    assert "gemma-4-31b: 3 of 4 cached" in out
    assert "baseline: selfhosted-gemma-4-31b" in out
    assert "gemini-decision-1: 1 of 4 cached, 3 requests to make" in out
    assert requests == []


def test_decision_test_without_baseline_exits_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    requests = lab(monkeypatch, tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("PP_GEMINI_API_KEY", "AIza-test-key")
    cached(cache(tmp_path), DEV[:3], model="gemma-4-31b-it", digest=prompt_hash())

    assert main(["teacher", "decision-test"]) == 2

    assert "no baseline" in capsys.readouterr().err
    assert requests == []


def test_decision_test_smoke_prints_ten_probabilities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lab(monkeypatch, tmp_path)
    monkeypatch.setenv("PP_GEMINI_API_KEY", "AIza-test-key")
    sent: list[dict[str, object]] = []

    def answer(self: httpx2.Client, request: httpx2.Request, **kwargs: object) -> httpx2.Response:
        sent.append(json.loads(request.content))
        answers = {
            code: {"type": "noul", "noul": 0.9 if code == "performance" else 0.02}
            for code in V1_ASPECTS
        }
        usage = {"total_input_tokens": 1234, "total_output_tokens": 0, "total_tokens": 1234}
        return httpx2.Response(200, json={"answers": answers, "usage": usage}, request=request)

    monkeypatch.setattr(httpx2.Client, "send", answer)

    assert main(["teacher", "decision-test", "--smoke"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        *(f"{code} {0.9 if code == 'performance' else 0.02:.2f}" for code in V1_ASPECTS),
        "tokens 1234",
    ]
    (body,) = sent
    assert "Stutters every few seconds" in str(body["input"])
