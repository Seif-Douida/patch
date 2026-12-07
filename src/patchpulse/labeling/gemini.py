"""The Gemini API client for the teacher (plan Task 7, spec §7.3; free tier, no billing: C2).

One POST per call to `/v1beta/models/{model}:generateContent`, with the key in the
`x-goog-api-key` header, never in the URL, so no logged URL can carry it. Every attempt goes
through the model's `RequestLimiter`.

- A 429 for a per-minute quota waits Google's `retryDelay` and tries again.
- A 429 for the daily quota raises `QuotaExhaustedError` at once: only Pacific midnight helps.
- 5xx answers (an overloaded model) and network errors back off and retry, for about 4.5 minutes.
- What still fails after every attempt raises `GeminiUnavailableError`: the service is down, not
  the request wrong, so callers stop and resume later instead of reshaping the request. Only a
  refused request (4xx) or a blocked prompt raises `GeminiError`.
- The agent's router (Phase 5) builds clients with `max_attempts=2, retry_errors=False`: one wait
  for a per-minute limit, and an outage or a timeout raises at once so the next model is tried.

Nothing this module raises, logs or prints contains the key: Google's messages are scrubbed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx2

from patchpulse.labeling.limits import QuotaExhaustedError, RequestLimiter
from patchpulse.labeling.llm import (
    BACKOFF_S,
    MAX_ATTEMPTS,
    LLMResponse,
    TeacherRequestError,
    TeacherUnavailableError,
)
from patchpulse.labeling.teachers import ModelConfig

log = logging.getLogger("patchpulse.labeling.gemini")

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
REQUEST_TIMEOUT_S = 120.0
_BACKOFF_S = BACKOFF_S
_DEFAULT_RETRY_S = 60.0  # a per-minute 429 without a retryDelay
_CHARS_PER_TOKEN = 3  # a cautious estimate until Google counts the real tokens


GeminiResponse = LLMResponse  # the shared answer type (llm.py), under its original name


class GeminiError(TeacherRequestError):
    """Google refused a request or blocked the prompt; `status` is the HTTP status."""


class GeminiUnavailableError(TeacherUnavailableError):
    """Google kept failing (5xx, rate limits, network) through every retry: try again later."""


@dataclass(frozen=True)
class _Problem:
    message: str
    quota_ids: tuple[str, ...]
    retry_delay_s: float | None
    code: str | None = None  # a named code ("safety"); Gemini's codes are numbers


class GoogleClient:
    """What Google's generative-language endpoints share: the key (in a header, scrubbed from
    every message), the model's limiter, and the attempt loop with its 429, 5xx and network
    handling. Subclasses name their two errors and build their own requests and answers."""

    request_error: type[TeacherRequestError] = TeacherRequestError
    unavailable_error: type[TeacherUnavailableError] = TeacherUnavailableError

    def __init__(
        self,
        api_key: str,
        http: httpx2.Client,
        limiter: RequestLimiter,
        model: ModelConfig,
        *,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = MAX_ATTEMPTS,
        retry_errors: bool = True,  # retry 5xx answers and network errors (timeouts included)
        timeout_s: float = REQUEST_TIMEOUT_S,
    ) -> None:
        if not api_key:
            raise ValueError("a Gemini API key is required (PP_GEMINI_API_KEY in .env)")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._api_key = api_key
        self.http = http
        self.limiter = limiter
        self.model = model
        self.sleep = sleep
        self.max_attempts = max_attempts
        self.retry_errors = retry_errors
        self.timeout_s = timeout_s

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model.id!r})"

    def _post(self, url: str, body: Mapping[str, Any], estimate: int) -> httpx2.Response:
        """The 200 response, after the attempts this client allows; the caller reads it and
        settles the limiter with the tokens Google counted."""
        last = self.unavailable_error(0, "no attempt made")
        for attempt in range(1, self.max_attempts + 1):
            self.limiter.acquire(estimate)
            backoff = _BACKOFF_S[min(attempt, len(_BACKOFF_S)) - 1]
            try:
                response = self.http.post(
                    url,
                    json=dict(body),
                    headers={"x-goog-api-key": self._api_key},
                    timeout=self.timeout_s,
                )
            except httpx2.TransportError as error:  # includes timeouts
                last = self.unavailable_error(0, f"network error: {type(error).__name__}")
                if not self.retry_errors:
                    raise last from None
                self._wait(attempt, backoff, last)
                continue
            if response.status_code == httpx2.codes.OK:
                return response
            problem = self._problem(response)
            if response.status_code == httpx2.codes.TOO_MANY_REQUESTS:
                if any("PerDay" in quota for quota in problem.quota_ids):
                    raise QuotaExhaustedError(
                        f"{self.model.id}: Google's free daily quota is used up "
                        f"({problem.message}); it resets at midnight Pacific time"
                    )
                last = self.unavailable_error(response.status_code, problem.message)
                self._wait(attempt, problem.retry_delay_s or _DEFAULT_RETRY_S, last)
                continue
            if response.status_code >= httpx2.codes.INTERNAL_SERVER_ERROR:
                last = self.unavailable_error(response.status_code, problem.message)
                if not self.retry_errors:
                    raise last
                self._wait(attempt, backoff, last)
                continue
            raise self.request_error(response.status_code, problem.message, code=problem.code)
        raise last

    def _wait(self, attempt: int, seconds: float, problem: Exception) -> None:
        if attempt == self.max_attempts:
            return
        log.warning(
            "%s: attempt %d failed (%s); retrying in %.0f s",
            self.model.id,
            attempt,
            problem,
            seconds,
        )
        self.sleep(seconds)

    def _problem(self, response: httpx2.Response) -> _Problem:
        try:
            error = response.json().get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        message = str(error.get("message") or response.text[:300] or response.reason_phrase)
        code = error.get("code")
        if isinstance(code, str):  # the Decisions API names a block: "safety", "blocklist", ...
            message = f"{code}: {message}"
        quota_ids: list[str] = []
        retry_delay: float | None = None
        for detail in error.get("details") or []:
            kind = str(detail.get("@type", ""))
            if kind.endswith("QuotaFailure"):
                quota_ids += [str(v.get("quotaId", "")) for v in detail.get("violations") or []]
            elif kind.endswith("RetryInfo"):
                try:
                    retry_delay = float(str(detail.get("retryDelay", "")).removesuffix("s"))
                except ValueError:
                    retry_delay = None
        named = code if isinstance(code, str) else None
        return _Problem(self._scrub(message), tuple(quota_ids), retry_delay, named)

    def _scrub(self, text: str) -> str:
        return text.replace(self._api_key, "***")


class GeminiClient(GoogleClient):
    request_error = GeminiError
    unavailable_error = GeminiUnavailableError

    def generate(
        self,
        system: str,
        user: str,
        *,
        json_schema: Mapping[str, Any] | None,
        expected_output_tokens: int = 512,
        max_output_tokens: int = 4096,
    ) -> GeminiResponse:
        """One answer from the model. `json_schema` is sent only to models with JSON mode."""
        body = self._body(system, user, json_schema, max_output_tokens)
        estimate = (len(system) + len(user)) // _CHARS_PER_TOKEN + expected_output_tokens
        response = self._post(f"{API_ROOT}/models/{self.model.id}:generateContent", body, estimate)
        answer = self._answer(response)
        self.limiter.settle(answer.input_tokens + answer.output_tokens)
        return answer

    def _body(
        self,
        system: str,
        user: str,
        json_schema: Mapping[str, Any] | None,
        max_output_tokens: int,
    ) -> dict[str, Any]:
        generation: dict[str, Any] = {"temperature": 0, "maxOutputTokens": max_output_tokens}
        if self.model.json_mode:
            generation["responseMimeType"] = "application/json"
            if json_schema is not None:
                generation["responseJsonSchema"] = dict(json_schema)
        # Models without system instructions (Gemma 3 refused them) get the system text first.
        text = user if self.model.system_instruction else f"{system}\n\n{user}"
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": generation,
        }
        if self.model.system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def _answer(self, response: httpx2.Response) -> GeminiResponse:
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise GeminiError(response.status_code, f"no answer: the prompt was blocked ({reason})")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        usage = data.get("usageMetadata") or {}
        return GeminiResponse(
            text="".join(part.get("text", "") for part in parts if not part.get("thought")),
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0))
            + int(usage.get("thoughtsTokenCount", 0)),
            finish_reason=str(candidate.get("finishReason", "")),
        )
