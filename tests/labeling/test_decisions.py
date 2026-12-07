"""The Decisions API client (Decision 1 plan Task 1): request shape, answers, errors, the key."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fake_clock import FakeClock

from patchpulse.labeling.decisions import (
    DecisionClient,
    DecisionError,
    DecisionUnavailableError,
    content_blocked,
)
from patchpulse.labeling.limits import QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.teachers import ModelConfig

KEY = "AIzaTEST-not-a-real-key-456"
START = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
QUESTIONS = {"performance": "Does it mention performance?", "content": "Does it mention content?"}
CONFIG = ModelConfig(
    provider="decisions",
    id="gemini-decision-1",
    rpm=200,
    tpm=50_000,
    rpd=10_000,
    json_mode=False,
    system_instruction=False,
    use_fraction=1.0,
)


def answered(values: dict[str, Any], *, tokens: int = 100) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "answers": {
                key: {"type": "noul", "noul": value, "confidence": 0.9}
                for key, value in values.items()
            },
            "usage": {
                "total_input_tokens": tokens,
                "input_tokens_by_modality": [{"modality": "text", "tokens": tokens}],
                "total_output_tokens": 0,
                "total_tokens": tokens,
            },
        },
    )


def client(
    tmp_path: Path,
    responses: Sequence[httpx2.Response | Exception],
    *,
    max_attempts: int = 3,
) -> tuple[DecisionClient, list[httpx2.Request], FakeClock, RequestLimiter]:
    seen: list[httpx2.Request] = []
    queue = list(responses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    clock = FakeClock(START)
    limiter = RequestLimiter(
        CONFIG, state_path=tmp_path / "usage.json", clock=clock, sleep=clock.sleep
    )
    decider = DecisionClient(
        KEY,
        httpx2.Client(transport=httpx2.MockTransport(handler)),
        limiter,
        CONFIG,
        sleep=clock.sleep,
        max_attempts=max_attempts,
    )
    return decider, seen, clock, limiter


def test_decide_posts_the_documented_body(tmp_path: Path) -> None:
    decider, seen, _, _ = client(tmp_path, [answered({"performance": 0.9, "content": 0.2})])

    answer = decider.decide("A review.", QUESTIONS)

    (request,) = seen
    assert request.method == "POST"
    assert request.url.path == "/v1beta/decisions"
    assert request.headers["x-goog-api-key"] == KEY
    assert KEY not in str(request.url)
    assert json.loads(request.content) == {
        "model": "gemini-decision-1",
        "input": "A review.",
        "questions": {
            key: {"type": "noul", "instructions": text} for key, text in QUESTIONS.items()
        },
    }
    assert answer.noul == {"performance": 0.9, "content": 0.2}
    assert answer.input_tokens == 100


def test_limiter_settles_google_count(tmp_path: Path) -> None:
    decider, _, _, limiter = client(
        tmp_path, [answered({"performance": 0.9, "content": 0.2}, tokens=777)]
    )

    decider.decide("A review.", QUESTIONS)

    assert limiter._window[-1].tokens == 777


@pytest.mark.parametrize(
    "response",
    [
        answered({"performance": 0.9}),
        answered({"performance": 0.9, "content": 0.2, "story_world": 0.1}),
        answered({"performance": 1.5, "content": 0.2}),
        answered({"performance": "yes", "content": 0.2}),
        httpx2.Response(200, text="not json"),
    ],
    ids=["missing", "extra", "out-of-range", "not-a-number", "not-json"],
)
def test_malformed_answer_is_a_request_error(tmp_path: Path, response: httpx2.Response) -> None:
    decider, seen, _, _ = client(tmp_path, [response])

    with pytest.raises(DecisionError):
        decider.decide("A review.", QUESTIONS)
    assert len(seen) == 1


def test_safety_block_is_a_request_error(tmp_path: Path) -> None:
    blocked = httpx2.Response(
        400, json={"error": {"code": "safety", "message": "The input was blocked."}}
    )
    decider, seen, _, _ = client(tmp_path, [blocked])

    with pytest.raises(DecisionError) as raised:
        decider.decide("A review.", QUESTIONS)
    assert raised.value.status == 400
    assert "safety" in raised.value.message
    assert len(seen) == 1


def test_server_error_retries_then_is_unavailable(tmp_path: Path) -> None:
    decider, seen, _, _ = client(tmp_path, [httpx2.Response(503)] * 3, max_attempts=3)

    with pytest.raises(DecisionUnavailableError):
        decider.decide("A review.", QUESTIONS)
    assert len(seen) == 3


def test_bare_429_waits_then_is_unavailable(tmp_path: Path) -> None:
    decider, seen, clock, _ = client(tmp_path, [httpx2.Response(429)] * 2, max_attempts=2)

    with pytest.raises(DecisionUnavailableError):
        decider.decide("A review.", QUESTIONS)
    assert len(seen) == 2
    assert 60.0 in clock.slept


def test_per_day_429_is_quota(tmp_path: Path) -> None:
    per_day = httpx2.Response(
        429,
        json={
            "error": {
                "code": 429,
                "message": "Quota exceeded.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "DecisionRequestsPerDayPerProject"}],
                    }
                ],
            }
        },
    )
    decider, seen, _, _ = client(tmp_path, [per_day])

    with pytest.raises(QuotaExhaustedError):
        decider.decide("A review.", QUESTIONS)
    assert len(seen) == 1


def test_errors_never_carry_the_key(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    echo = httpx2.Response(400, json={"error": {"code": 400, "message": f"bad key {KEY}"}})
    retried = [httpx2.Response(503, text=f"overloaded for {KEY}")] * 2
    caplog.set_level(logging.DEBUG)

    shown: list[str] = []
    for responses in ([echo], retried):
        decider, _, _, _ = client(tmp_path, responses, max_attempts=2)
        with pytest.raises((DecisionError, DecisionUnavailableError)) as raised:
            decider.decide("A review.", QUESTIONS)
        shown += [str(raised.value), repr(raised.value), repr(decider)]
    shown.append(caplog.text)

    assert all(KEY not in text for text in shown)


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx2.Response(400, json={"error": {"code": "safety", "message": "Blocked."}}), "safety"),
        (httpx2.Response(400, json={"error": {"code": 400, "message": "Bad request."}}), None),
        (httpx2.Response(200, text="not json"), "malformed_answer"),
    ],
)
def test_refusals_carry_googles_code(
    tmp_path: Path, response: httpx2.Response, code: str | None
) -> None:
    decider, _, _, _ = client(tmp_path, [response])

    with pytest.raises(DecisionError) as raised:
        decider.decide("A review.", QUESTIONS)

    assert raised.value.code == code
    assert content_blocked(raised.value) == (code == "safety")
