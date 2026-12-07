"""The Decisions API client for Gemini Decision 1 (ADR-025; free tier, no billing: C2).

Gemini Decision 1 answers closed questions about a shared input with calibrated probabilities and
writes no text. One POST per call to `/v1beta/decisions`, as Google documents it (6 Dec 2026):
`{"model", "input", "questions": {key: {"type": "noul", "instructions"}}}`, answered with
`{"answers": {key: {"noul": 0.01-0.99, ...}}, "usage": {"total_tokens", ...}}`. Only yes/no
("noul") questions are asked here.

The key, the limiter and the retries are `GoogleClient`'s (gemini.py), so a 429, a 5xx and a
network error behave exactly as for the Gemini client. An answer that doesn't hold exactly the
questions asked, each with a probability between 0 and 1, is a refused request (`DecisionError`),
never an outage: asking again wouldn't change it. A blocked input (HTTP 400 with a string code
such as "safety") is one too, and its message starts with that code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2

from patchpulse.labeling.gemini import API_ROOT, GoogleClient
from patchpulse.labeling.llm import TeacherRequestError, TeacherUnavailableError

ENDPOINT = f"{API_ROOT}/decisions"
_CHARS_PER_TOKEN = 3  # cautious, as for Gemini; Google's count replaces it in the limiter
_QUESTION_OVERHEAD_TOKENS = 10  # each question's formatting, which Google doesn't size


class DecisionError(TeacherRequestError):
    """Google refused the request, blocked its input, or answered something malformed."""


class DecisionUnavailableError(TeacherUnavailableError):
    """Google kept failing (5xx, rate limits, network) through every attempt: try again later."""


# The Decisions API's codes for input it blocked (HTTP 400). A blocked review is skipped and, in
# the gold-set test, counted as no aspect; any other refusal means something is wrong.
CONTENT_BLOCKS = frozenset(
    {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}
)
MALFORMED = "malformed_answer"  # the code of an answer this client refused


def content_blocked(error: TeacherRequestError) -> bool:
    return error.code in CONTENT_BLOCKS


def refusal_code(error: TeacherRequestError) -> str:
    """What to count and log a refusal by: Google's code, or the HTTP status."""
    return error.code or f"http_{error.status}"


@dataclass(frozen=True)
class DecisionAnswer:
    noul: dict[str, float]  # question key -> the probability of "yes"
    input_tokens: int


class Decider(Protocol):
    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        """Yes/no answers about `input_text`; `questions` maps a key to its instructions."""
        ...


class DecisionClient(GoogleClient):
    request_error = DecisionError
    unavailable_error = DecisionUnavailableError

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        body = {
            "model": self.model.id,
            "input": input_text,
            "questions": {
                key: {"type": "noul", "instructions": text} for key, text in questions.items()
            },
        }
        chars = len(input_text) + sum(len(text) for text in questions.values())
        estimate = chars // _CHARS_PER_TOKEN + _QUESTION_OVERHEAD_TOKENS * len(questions)
        response = self._post(ENDPOINT, body, estimate)
        answer, total = self._answer(response, questions)
        self.limiter.settle(total)
        return answer

    def _answer(
        self, response: httpx2.Response, questions: Mapping[str, str]
    ) -> tuple[DecisionAnswer, int]:
        status = response.status_code
        try:
            data: Any = response.json()
        except ValueError:
            raise DecisionError(status, "the answer isn't JSON", code=MALFORMED) from None
        answers = data.get("answers") if isinstance(data, dict) else None
        if not isinstance(answers, dict):
            raise DecisionError(status, "the answer holds no answers", code=MALFORMED)
        missing = sorted(set(questions) - set(answers))
        extra = sorted(set(answers) - set(questions))
        if missing or extra:
            raise DecisionError(
                status,
                f"the answers don't match the questions: missing {missing}, extra {extra}",
                code=MALFORMED,
            )
        noul: dict[str, float] = {}
        for key in questions:
            value = (answers[key] or {}).get("noul") if isinstance(answers[key], dict) else None
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise DecisionError(
                    status, f"question {key!r} has no yes/no probability", code=MALFORMED
                )
            if not 0.0 <= float(value) <= 1.0:
                raise DecisionError(
                    status, f"question {key!r} has a probability of {value}", code=MALFORMED
                )
            noul[key] = float(value)
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("total_input_tokens", 0))
        total = int(usage.get("total_tokens", input_tokens))
        return DecisionAnswer(noul, input_tokens), total
