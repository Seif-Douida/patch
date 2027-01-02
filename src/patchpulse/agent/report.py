"""The report (design D6, spec §10.4) and its two copies.

The stored report (app.report) keeps everything: quote spans, review ids and the withheld claims
with their text. The public copy (the site, /reports and /ask) keeps none of those: a claim citing
a tool result shows how many reviews its figure was computed from (`based_on`, None when the
result has no review count, as an estimate's), a claim resting on reviews alone how many support
it (`supported_by`, None for the others), withheld claims appear as counts by the rule that
withheld them, and findings keep only their verified claims. The model drafts findings and claims
(DRAFT_SCHEMA) and never the verdict, the summary (the verdict's sentences), the confidence or
the hypotheses' statuses.
"""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from patchpulse.agent.rules import HypothesisResult
from patchpulse.agent.verdict import Verdict

ClaimType = Literal["descriptive", "comparative", "causal"]
Hypothesis = Literal["H1", "H2", "H3", "H4", "H5"]
Confidence = Literal["low", "medium", "high"]
SHARE_UNITS = frozenset({"pp", "%"})  # spec §10.4: absolute 0.5 points for shares
SHARE_TOLERANCE = 0.5
RELATIVE_TOLERANCE = 0.02  # spec §10.4: 2% otherwise
HIGH_CONFIDENCE_REVIEWS = 3  # spec §10.5
_SLACK = 1e-9  # a value exactly at the tolerance passes despite float rounding


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EvidenceRef(_Model):
    call_id: str
    json_path: str


class Tolerance(_Model):
    absolute: float | None = None
    relative: float | None = None

    @classmethod
    def for_unit(cls, unit: str | None) -> Tolerance:
        if unit in SHARE_UNITS:
            return cls(absolute=SHARE_TOLERANCE)
        return cls(relative=RELATIVE_TOLERANCE)

    def accepts(self, claimed: float, actual: float) -> bool:
        if self.absolute is not None:
            return abs(claimed - actual) <= self.absolute + _SLACK
        return abs(claimed - actual) <= (self.relative or 0.0) * abs(actual) + _SLACK


class QuoteSpan(_Model):
    review_id: int
    text: str


class Claim(_Model):
    claim_id: str
    text: str
    claim_type: ClaimType
    value: float | None = None
    unit: str | None = None
    evidence: EvidenceRef | None = None
    tolerance: Tolerance
    review_ids: list[int] = []
    quote_spans: list[QuoteSpan] = []
    reworded: bool = False  # rewritten by V4's hedge template
    based_on: int | None = None  # reviews the cited figure came from; set by the verifier

    @model_validator(mode="before")
    @classmethod
    def _default_tolerance(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("tolerance") is None:
            return {**data, "tolerance": Tolerance.for_unit(data.get("unit"))}
        return data

    @property
    def supporting_reviews(self) -> frozenset[int]:
        return frozenset(self.review_ids) | {q.review_id for q in self.quote_spans}


class Finding(_Model):
    title: str
    hypothesis: Hypothesis
    claim_ids: list[str]


class WithheldClaim(_Model):
    claim: Claim
    rule: str  # the verifier rule that withheld it: V1 to V7
    why: str | None = None  # V2's part that failed (agent/verifier.py NUMBER_FAULTS)


class DateWindow(_Model):
    start: date
    end: date


class Draft(_Model):
    """The model's draft: findings and claims, nothing else."""

    findings: list[Finding]
    claims: list[Claim]


def renumbered(draft: Draft) -> Draft:
    """The draft with claim ids written by the code, c1, c2, ... in order, and the findings'
    references remapped (a repeated id maps to its first claim; an unknown one is dropped). A
    claim's id is shown with it, and the model could fill one with review text."""
    ids: dict[str, str] = {}
    claims = []
    for n, claim in enumerate(draft.claims, start=1):
        ids.setdefault(claim.claim_id, f"c{n}")
        claims.append(claim.model_copy(update={"claim_id": f"c{n}"}))
    findings = [
        f.model_copy(update={"claim_ids": [ids[i] for i in f.claim_ids if i in ids]})
        for f in draft.findings
    ]
    return Draft(findings=findings, claims=claims)


_SHARE = r"\s?(?:%|percent\b|pp\b|-?points?\b|percentage[ -]points?\b)"
_SHARE_FIGURE = re.compile(  # "17.11 points", and the first figure of "from 8.21 to 12.93 points"
    rf"(?<![\w.,])(\d+\.\d+)(?={_SHARE}|\s(?:to|and)\s\d+(?:\.\d+)?{_SHARE})", re.IGNORECASE
)
_POINTS = re.compile(r"(?<=\d)\s?(?:pp\b|percentage[ -]points?\b)", re.IGNORECASE)
# Our word for the report's days, which the reader sees above the sentence.
_IN_THE_WINDOW = re.compile(r"\s+(?:in|during|within|over) the window(?=[.,;])")
_THE_WINDOW = re.compile(
    r"\b((?:in|during|within|over|across|throughout|days of) the (?:total |whole |entire )?)"
    r"window\b(?! mode)",
    re.IGNORECASE,
)
# "from 8.21% to 12.93%", and the change between them stated beside it: " by 4.72 points".
_ENDS = re.compile(
    rf"\bfrom (\d+(?:\.\d+)?)(?:{_SHARE})? to (\d+(?:\.\d+)?){_SHARE}", re.IGNORECASE
)
_BY = re.compile(rf" by (\d+(?:\.\d+)?){_SHARE}(?=[ ,])", re.IGNORECASE)
_CHANGING_BY = re.compile(  # the same change said after them: ", a change of 4.72 points"
    rf",? (?:changing by|an? (?:change|rise|increase|fall|drop|decrease) of)"
    rf" (\d+(?:\.\d+)?){_SHARE}(?=[.,;]|$)",
    re.IGNORECASE,
)
_FELL = re.compile(r"\bchanged by -(?=\d)", re.IGNORECASE)


def _nearest(value: float) -> int:
    return math.floor(value + 0.5)


def _whole(figure: str) -> str:
    value, whole = float(figure), _nearest(float(figure))
    if value >= 1 and (whole != 100 or value == 100):
        return str(whole)
    tenth = f"{value:.1f}"
    return tenth if float(tenth) not in (0.0, 100.0) else figure


def _without_the_change_between(text: str) -> str:
    ends = _ENDS.search(text)
    if ends is None:
        return text
    between = abs(float(ends[2]) - float(ends[1]))
    after = _CHANGING_BY.search(text, ends.end())
    # Said of the two ends themselves, so a stored sentence's rounded figures may differ by 1.
    if after is not None and abs(between - float(after[1])) <= 1:
        return text[: after.start()] + text[after.end() :]
    by = _BY.search(text)
    if by is None or abs(between - float(by[1])) > 0.05:  # the tool rounds to two places
        return text
    return text[: by.start()] + text[by.end() :]


def plain_figures(text: str) -> str:
    """A claim's sentence as a reader sees it: shares and changes as whole numbers, in points, and
    without our word "window". A sentence already plain stays as it is.
    Under 1, or just under 100%, a decimal stays, so some never reads as none or all; so it does
    for two ends that would read the same. A change stated beside its two ends goes: rounded
    apart, they don't add up. Other numbers (patch versions, hours, prices) are left alone.
    Applied after the checks, which read the exact figure; the claim keeps its `value`."""
    text = _THE_WINDOW.sub(r"\1period", _IN_THE_WINDOW.sub("", text))
    text = _without_the_change_between(_FELL.sub("fell by ", text))
    ends = _ENDS.search(text)
    close = range(0)
    tenths = False
    if ends is not None and ends[1] != ends[2]:
        first, last = float(ends[1]), float(ends[2])
        if _nearest(first) == _nearest(last):
            close, tenths = range(*ends.span()), f"{first:.1f}" != f"{last:.1f}"

    def shown(match: re.Match[str]) -> str:
        if match.start() not in close:
            return _whole(match.group())
        return f"{float(match.group()):.1f}" if tenths else match.group()

    text = _POINTS.sub(" points", _SHARE_FIGURE.sub(shown, text))
    return re.sub(r"(?<![\d.,])1 points\b", "1 point", text)


class ModelUse(_Model):
    """One model call: its step, model and tokens (design D13: in the stored report, never in
    the public copy)."""

    step: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cached: bool


class AskedDays(_Model):
    """The days a question named, and the share before and in them, in whole percent, when the
    report is about one update's days inside them (agent/focus.py)."""

    start: date
    end: date
    before: int
    after: int


class Report(_Model):
    report_id: str
    appid: int
    scope: Literal["bundle", "question"]
    bundle_id: str | None
    horizon: int | None
    question: str | None
    window: DateWindow
    data_ends: date | None = None  # a question's window cut at the game's last day of data
    asked: AskedDays | None = None  # a question's days, when they were wider than the window
    data_version: int
    model_ids: dict[str, str]  # step -> the model that answered it
    prompt_version: str
    verdict: Verdict | None = None  # None in reports written before ADR-030
    summary: str  # the verdict's sentences; a model's before ADR-030
    findings: list[Finding]
    hypotheses: list[HypothesisResult]
    claims: list[Claim]  # verified only
    withheld_claims: list[WithheldClaim]
    confidence: Confidence
    basic: bool  # written without a model (design D8)
    rule_pass_rates: dict[str, float]
    usage: list[ModelUse] = []  # every model call, in order (stored only)
    seconds: float | None = None  # the run's wall time (stored only)


def confidence_for(report: Report) -> Confidence:
    """Spec §10.5: high with a verified causal claim (one that passed the gate, so not reworded)
    and at least 3 supporting reviews across the verified claims; medium with any other verified
    claim, a causal one with fewer reviews included (Seif, 26 Oct: stronger evidence never reads
    lower than descriptive claims alone); low with none."""
    causal = [c for c in report.claims if c.claim_type == "causal" and not c.reworded]
    reviews = frozenset().union(*(c.supporting_reviews for c in report.claims))
    if causal and len(reviews) >= HIGH_CONFIDENCE_REVIEWS:
        return "high"
    return "medium" if report.claims else "low"


def public_copy(report: Report) -> dict[str, Any]:
    """What visitors see: no quote spans, no review ids, no withheld text. The sentences are made
    plain here too, so a stored report follows today's rules without being written again."""
    verified = {c.claim_id for c in report.claims}
    findings = []
    for finding in report.findings:
        shown = [i for i in finding.claim_ids if i in verified]
        if shown:
            findings.append({**finding.model_dump(), "claim_ids": shown})
    withheld: dict[str, int] = {}
    for w in report.withheld_claims:
        withheld[w.rule] = withheld.get(w.rule, 0) + 1
    return {
        "report_id": report.report_id,
        "appid": report.appid,
        "scope": report.scope,
        "bundle_id": report.bundle_id,
        "horizon": report.horizon,
        "question": report.question,
        "window": report.window.model_dump(mode="json"),
        # Only when they say something: nightly reports and the site's export stay as they were.
        **({"data_ends": report.data_ends.isoformat()} if report.data_ends else {}),
        **({"asked": report.asked.model_dump(mode="json")} if report.asked else {}),
        "data_version": report.data_version,
        "model_ids": dict(report.model_ids),
        "prompt_version": report.prompt_version,
        **({"verdict": report.verdict.model_dump(mode="json")} if report.verdict else {}),
        "summary": report.summary,
        "confidence": report.confidence,
        "basic": report.basic,
        "hypotheses": [h.model_dump(mode="json") for h in report.hypotheses],
        "findings": findings,
        "claims": [
            {
                "claim_id": c.claim_id,
                "text": plain_figures(c.text),
                "claim_type": c.claim_type,
                "value": c.value,
                "unit": c.unit,
                "reworded": c.reworded,
                "supported_by": len(c.supporting_reviews) if c.evidence is None else None,
                "based_on": c.based_on,
            }
            for c in report.claims
        ],
        "withheld": dict(sorted(withheld.items())),
        "rule_pass_rates": dict(report.rule_pass_rates),
    }


_STRING = {"type": "string"}
_HYPOTHESES = ["H1", "H2", "H3", "H4", "H5"]

# The draft's JSON schema, in the plain form Gemini's JSON mode takes (Phase 2's style): optional
# fields are left out of `required` rather than nullable.
DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": _STRING,
                    "hypothesis": {"type": "string", "enum": _HYPOTHESES},
                    "claim_ids": {"type": "array", "items": _STRING},
                },
                "required": ["title", "hypothesis", "claim_ids"],
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim_id": _STRING,
                    "text": _STRING,
                    "claim_type": {
                        "type": "string",
                        "enum": ["descriptive", "comparative", "causal"],
                    },
                    "value": {"type": "number"},
                    "unit": _STRING,
                    "evidence": {
                        "type": "object",
                        "properties": {"call_id": _STRING, "json_path": _STRING},
                        "required": ["call_id", "json_path"],
                    },
                    "review_ids": {"type": "array", "items": {"type": "integer"}},
                    "quote_spans": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"review_id": {"type": "integer"}, "text": _STRING},
                            "required": ["review_id", "text"],
                        },
                    },
                },
                "required": ["claim_id", "text", "claim_type"],
            },
        },
    },
    "required": ["findings", "claims"],
}
