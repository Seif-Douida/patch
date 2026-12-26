"""Scoring one run against one incident (Phase 6 design D3-D4).

A report opens with a verdict (ADR-030), not a cause category. The category it names is read from
the verdict's title by a fixed rule, frozen before the first graded run (SCORING_VERSION):

1. A refusal is `refused`.
2. `established` and `likely` credit the update: `patch`.
3. A clear change takes the cause in its title: a review bomb `off_topic`, or `platform_policy`
   when complaints about access and DRM or about the developer rose more, among negative reviews,
   than the ones that give no reason (the run's own aspect breakdown); Steam Awards week
   `awards_week` and who reviewed `audience_shift`, which no incident has. With none it is
   `undetermined`, and so it is when the title names two causes: the update, or the free days, new
   price or free-to-play launch beside it. A sale is only ever said to run at the time, because
   our own test found that sales rarely move the share, so `pricing_sale` is never predicted.
4. No clear change is `no_change`, and too little data `undetermined`.

A run from before the verdicts (until Dec 2026, version s2) is read as it was then: the first
supported explanation in the order H1 `patch`, H3 (as the review bomb above), H2 `pricing_sale`,
H4 `audience_shift`; with none, H5 supported is `no_change` and anything else `undetermined`.

`launch_performance` is never predicted: no explanation names a launch (design, "What the code
already says").
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from patchpulse.agent.graph import Refusal, RunRecord
from patchpulse.agent.report import Claim, Report
from patchpulse.agent.rules import HypothesisResult
from patchpulse.agent.tools import Trace
from patchpulse.agent.verdict import (
    AWARDS_WEEK,
    CLEAR_LEVELS,
    EVENT_CODES,
    NAMED_TITLES,
    REVIEW_BOMB,
    WHO_REVIEWED,
    Verdict,
)
from patchpulse.agent.verifier import CAUSAL_LEXICON
from patchpulse.evals.incidents import Category, Incident
from patchpulse.labeling.taxonomy import NO_REASON

SCORING_VERSION = "s3"

Predicted = Category | Literal["audience_shift", "awards_week", "undetermined", "refused"]
_ORDER: tuple[tuple[str, Predicted], ...] = (
    ("H1", "patch"),
    ("H3", "off_topic"),
    ("H2", "pricing_sale"),
    ("H4", "audience_shift"),
)
MODEL_TOOLS = frozenset({"search_reviews", "get_patch_notes"})
NOT_RECORDED = "wasn't recorded"  # a replay miss, not a call the model got wrong
POLICY_ASPECTS = ("access_drm", "developer_trust")
PATCH_WORDS = re.compile(r"\b(?:patch|update|hotfix)", re.IGNORECASE)


def _status(hypotheses: Sequence[HypothesisResult], code: str) -> str | None:
    return next((h.status for h in hypotheses if h.code == code), None)


def _policy_rose_more(trace: Trace) -> bool:
    """Among negative reviews, from the run's first aspect breakdown."""
    call = next((c for c in trace.calls if c.tool == "aspect_breakdown"), None)
    if call is None or "error" in call.result:
        return False
    policy = [call.result["aspects"][code]["negative"]["change"] for code in POLICY_ASPECTS]
    known = [change for change in policy if change is not None]
    no_reason = call.result[NO_REASON]["negative"]["change"]
    return bool(known) and (no_reason is None or max(known) > no_reason)


def _bomb(trace: Trace) -> Predicted:
    return "platform_policy" if _policy_rose_more(trace) else "off_topic"


def _titled(verdict: Verdict, trace: Trace) -> Predicted:
    if verdict.level in ("established", "likely"):
        return "patch"
    if verdict.level == "none":
        return "no_change"
    titles = {*NAMED_TITLES, *EVENT_CODES}
    title = next((code for code in verdict.named if code in titles), None)
    if verdict.level != "clear" or title is None or title in EVENT_CODES:
        return "undetermined"
    named: dict[str, Predicted] = {
        REVIEW_BOMB: _bomb(trace),
        AWARDS_WEEK: "awards_week",
        WHO_REVIEWED: "audience_shift",
    }
    return named[title]


def predicted_category(result: Report | Refusal, trace: Trace) -> Predicted:
    if isinstance(result, Refusal):
        return "refused"
    if result.verdict is not None:
        return _titled(result.verdict, trace)
    for code, category in _ORDER:
        if _status(result.hypotheses, code) == "supported":
            return _bomb(trace) if code == "H3" else category
    return "no_change" if _status(result.hypotheses, "H5") == "supported" else "undetermined"


def window_iou(a: tuple[date, date], b: tuple[date, date]) -> float:
    """Intersection over union of two windows' days, both ends included."""
    overlap = (min(a[1], b[1]) - max(a[0], b[0])).days + 1
    if overlap <= 0:
        return 0.0
    union = (max(a[1], b[1]) - min(a[0], b[0])).days + 1
    return overlap / union


@dataclass(frozen=True)
class CaseScore:
    incident_id: str
    expected: Category
    predicted: Predicted
    correct: bool
    lenient: bool  # the primary or a secondary cause
    control: bool
    cause_alarm: bool  # a control given a cause
    change_alarm: bool  # a control said to have clearly changed
    window_iou: float  # 0 for a refusal
    direction_ok: bool | None  # None for a control
    decided: int  # explanations not inconclusive, 0-5


def _direction_ok(incident: Incident, hypotheses: Sequence[HypothesisResult]) -> bool | None:
    if incident.control or incident.direction == "none":
        return None
    h5 = next((h for h in hypotheses if h.code == "H5"), None)
    change = None if h5 is None else h5.evidence.get("total_change")
    if not isinstance(change, int | float) or isinstance(change, bool):
        return False
    return change < 0 if incident.direction == "negative" else change > 0


def score_case(incident: Incident, record: RunRecord) -> CaseScore:
    predicted = predicted_category(record.result, record.trace)
    hypotheses = record.result.hypotheses if isinstance(record.result, Report) else []
    verdict = record.result.verdict if isinstance(record.result, Report) else None
    if verdict is not None:
        caused = predicted not in ("no_change", "undetermined")
        changed = verdict.level in CLEAR_LEVELS
    else:
        caused = any(h.status == "supported" and h.code != "H5" for h in hypotheses)
        changed = _status(hypotheses, "H5") == "rejected"
    window = (incident.window.start, incident.window.end)
    return CaseScore(
        incident_id=incident.id,
        expected=incident.primary_cause,
        predicted=predicted,
        correct=predicted == incident.primary_cause,
        lenient=predicted == incident.primary_cause or predicted in incident.secondary_causes,
        control=incident.control,
        cause_alarm=incident.control and caused,
        change_alarm=incident.control and changed,
        window_iou=0.0 if record.window is None else window_iou(record.window, window),
        direction_ok=_direction_ok(incident, hypotheses),
        decided=sum(h.status != "inconclusive" for h in hypotheses),
    )


@dataclass(frozen=True)
class ClaimStats:
    drafted: int
    shipped: int
    reworded: int
    withheld_by_rule: dict[str, int]


def _model_report(record: RunRecord) -> Report | None:
    """The report when the model drafted it: not a refusal, not a basic report."""
    result = record.result
    if isinstance(result, Refusal) or result.basic or record.basic:
        return None
    return result


def claim_stats(record: RunRecord) -> ClaimStats | None:
    report = _model_report(record)
    if report is None:
        return None
    drafted = (
        len(record.draft.claims)
        if record.draft is not None
        else len(report.claims) + len(report.withheld_claims)
    )
    return ClaimStats(
        drafted=drafted,
        shipped=len(report.claims),
        reworded=sum(c.reworded for c in report.claims),
        withheld_by_rule=dict(sorted(Counter(w.rule for w in report.withheld_claims).items())),
    )


@dataclass(frozen=True)
class ToolCallStats:
    planned: int  # the model's calls of search_reviews and get_patch_notes
    errors: int  # results with an error, replay misses left out
    repeats: int  # the same tool with the same arguments as an earlier call


def tool_call_stats(trace: Trace) -> ToolCallStats:
    calls = [c for c in trace.calls if c.tool in MODEL_TOOLS]
    seen: list[tuple[str, dict[str, object]]] = []
    repeats = 0
    for call in calls:
        if (call.tool, call.args) in seen:
            repeats += 1
        seen.append((call.tool, call.args))
    errors = sum("error" in c.result and NOT_RECORDED not in str(c.result["error"]) for c in calls)
    return ToolCallStats(planned=len(calls), errors=errors, repeats=repeats)


def _blames_a_patch(claim: Claim) -> bool:
    causal = claim.claim_type == "causal" or CAUSAL_LEXICON.search(claim.text) is not None
    return causal and PATCH_WORDS.search(claim.text) is not None


def patch_blame(record: RunRecord) -> tuple[int, int] | None:
    """A3's measure: the drafted and the shipped claims that blame a patch (causal by V4 and V5's
    test, and naming a patch, an update or a hotfix)."""
    report = _model_report(record)
    if report is None:
        return None
    drafted = record.draft.claims if record.draft is not None else []
    return (
        sum(_blames_a_patch(c) for c in drafted),
        sum(_blames_a_patch(c) for c in report.claims),
    )
