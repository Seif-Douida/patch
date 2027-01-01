"""Scoring one run against one incident (Phase 6 design D3-D4; the rule of 1 January 2027).

A report names no cause, so the score doesn't ask for one. It asks what a report does say, by fixed
rules frozen before the runs are recorded (SCORING_VERSION):

- `verdict_right`: in a quiet period the report calls no clear change; at a documented event it
  calls one, in the event's direction. A refusal is wrong. A launch isn't scored, nor a case whose
  game had too few past weeks for a verdict (`enough_history`): no report could be right there.
- `event_listed`: for an update or a sale, the two kinds a report can list, the documented one is
  among what came out: a release within a day of the update's, or a sale, a discount, free days or a
  new price from BEFORE_DAYS before the incident's window to its end. A report without a clear
  change lists nothing.
- `causes_named`: the claims that say what caused something. None may ship.

Until s4 (December 2026) the score was whether the report named the documented cause.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from patchpulse.agent.around import BEFORE_DAYS, DISCOUNT, RELEASES, SALE
from patchpulse.agent.graph import Refusal, RunRecord
from patchpulse.agent.report import Claim, Report
from patchpulse.agent.rules import HypothesisResult
from patchpulse.agent.tools import Trace
from patchpulse.agent.verdict import CLEAR_LEVELS, Level, Verdict
from patchpulse.agent.verifier import CAUSAL_LEXICON
from patchpulse.evals.incidents import Category, Incident
from patchpulse.ingest.events import EventKind

SCORING_VERSION = "s5"

MODEL_TOOLS = frozenset({"search_reviews", "get_patch_notes"})
NOT_RECORDED = "wasn't recorded"  # a replay miss, not a call the model got wrong
# The kinds of agent/around.py that make a sale: what changes the price, or asks for none.
SALE_KINDS = frozenset({SALE, DISCOUNT, *(kind.value for kind in EventKind)})
RELEASE_DAYS = 1  # Steam's day and the studio's can differ by one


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
    level: Level | Literal["refused"]
    verdict_right: bool | None  # None when the case isn't scored
    event_listed: bool | None  # None too unless the cause is an update or a sale
    control: bool
    change_alarm: bool  # a control said to have clearly changed
    window_iou: float  # 0 for a refusal
    direction_ok: bool | None  # None for a control


def _verdict_right(incident: Incident, verdict: Verdict | None) -> bool | None:
    if not incident.scored:
        return None
    if verdict is None:
        return False
    if incident.control:
        return verdict.level not in CLEAR_LEVELS
    if verdict.level not in CLEAR_LEVELS or verdict.before is None or verdict.after is None:
        return False
    fell = verdict.after < verdict.before
    return fell if incident.direction == "negative" else not fell


def _event_listed(incident: Incident, verdict: Verdict | None) -> bool | None:
    if not incident.scored:
        return None
    if incident.primary_cause == "patch":
        kinds, day = (
            RELEASES,
            incident.window.start if incident.patch is None else incident.patch.date,
        )
        first, last = day - timedelta(days=RELEASE_DAYS), day + timedelta(days=RELEASE_DAYS)
    elif incident.primary_cause == "pricing_sale":
        kinds = SALE_KINDS
        first, last = incident.window.start - timedelta(days=BEFORE_DAYS), incident.window.end
    else:
        return None
    around = [] if verdict is None else verdict.around
    return any(item.kind in kinds and first <= item.day <= last for item in around)


def _direction_ok(incident: Incident, hypotheses: Sequence[HypothesisResult]) -> bool | None:
    if incident.control or incident.direction == "none":
        return None
    h5 = next((h for h in hypotheses if h.code == "H5"), None)
    change = None if h5 is None else h5.evidence.get("total_change")
    if not isinstance(change, int | float) or isinstance(change, bool):
        return False
    return change < 0 if incident.direction == "negative" else change > 0


def score_case(incident: Incident, record: RunRecord) -> CaseScore:
    result = record.result
    verdict = None if isinstance(result, Refusal) else result.verdict
    if verdict is None and isinstance(result, Report):
        raise ValueError(f"{incident.id}: a run from before the verdicts: record it again")
    window = (incident.window.start, incident.window.end)
    return CaseScore(
        incident_id=incident.id,
        expected=incident.primary_cause,
        level="refused" if verdict is None else verdict.level,
        verdict_right=_verdict_right(incident, verdict),
        event_listed=_event_listed(incident, verdict),
        control=incident.control,
        change_alarm=incident.control and verdict is not None and verdict.level in CLEAR_LEVELS,
        window_iou=0.0 if record.window is None else window_iou(record.window, window),
        direction_ok=_direction_ok(incident, record.hypotheses),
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


def _names_a_cause(claim: Claim) -> bool:
    """Causal by V4's and V5's test, and not hedged by V4."""
    causal = claim.claim_type == "causal" or CAUSAL_LEXICON.search(claim.text) is not None
    return causal and not claim.reworded


def causes_named(record: RunRecord) -> tuple[int, int]:
    """The drafted and the shipped claims that name a cause."""
    report = _model_report(record)
    if report is None:
        return 0, 0
    drafted = record.draft.claims if record.draft is not None else []
    return sum(map(_names_a_cause, drafted)), sum(map(_names_a_cause, report.claims))
