"""The claim verifier (design D7, spec §10.5): fixed rules, run in order on every claim before
anyone sees it. The first rule a claim fails withholds it, except V4, which rewords a causal claim
it can't allow when there's an estimate to state.

- V1 evidence exists: the cited call is in this run's trace; a claim without a call has no value
  and quotes its reviews (V3 then checks the quotes), so its words are tied to them.
- V2 the numbers match: the cited call re-executed on the same bundle (the model's network tools
  are read from the trace) gives a number at the JSON path within the claim's tolerance; every
  other number the sentence states is the value or a number in this run's results of the cited
  tool, as rounded (a claim without a value states none), in digits (a number in words fails);
  rise or fall words agree with the sign of a change. Labels (dates, durations, horizons,
  playtime groups, patch versions) aren't numbers.
- V3 quotes hold: every cited review was returned by search_reviews in this run, and every quote
  is part of its text once whitespace is normalised.
- V4 the causal gate: a claim typed causal, or using causal words, needs an estimate_patch_effect
  row the gate allows (its caveat is appended), given the change the page shows and whether the
  rules support a review bomb (H3); otherwise it's reworded by a fixed hedge when the row has an
  estimate, and withheld when it hasn't. While no report may name a cause (`names_causes`), no
  report asks for an estimate, so every such claim is withheld.
- V5 type consistency: a descriptive or comparative claim using causal words is withheld.
- V7 no review text: a claim whose text or unit repeats LEAK_WORDS words in a row from a review
  retrieved in this run is withheld (casefolded, punctuation and spacing ignored).
V6 checked the summary while a model wrote it; the verdict's fixed sentences replaced it (ADR-030).

A claim that passes and cites a tool result records how many reviews its figure was computed
from (`review_basis`), whatever the draft said; the site shows it as "from N reviews".
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from patchpulse.agent.gate import (
    AFTER_AWARDS,
    BUSY_WINDOW,
    CAUSES_OFF,
    CLEAR_PTS,
    CLOSE_UPDATE,
    CONFOUNDED,
    NO_BURST,
    NOT_CONFIRMED,
    NOT_MENTIONED,
    NOT_VALIDATED,
    OPPOSITE,
    OTHER_DAYS,
    OTHER_EVENT,
    OTHER_START,
    PLACEBO_FAILED,
    RANGE_INCLUDES_ZERO,
    REVIEW_BOMB,
    SMALL_CHANGE,
    VOLUME_SPIKE,
    Change,
    Gate,
    causal_gate,
)
from patchpulse.agent.report import Claim, Finding, WithheldClaim
from patchpulse.agent.rules import CoreEvidence
from patchpulse.agent.tools import NEW_PLAYERS_CHANGE, ToolCall, Tools, Trace
from patchpulse.causal.config import CausalConfig
from patchpulse.causal.decompose import PARTS
from patchpulse.causal.its import POSITIVE_SHARE, VOLUME
from patchpulse.causal.store import StoredEstimate
from patchpulse.labeling.taxonomy import ASPECT_NAMES

LEAK_WORDS = 8
NETWORK_TOOLS = frozenset({"search_reviews", "get_patch_notes"})  # V2 reads their recorded result

# Spec §10.5's causal words and their common forms.
_CAUSAL_PHRASES = (
    r"caus(?:e|es|ed|ing)",
    r"(?:lead|leads|led|leading) to",
    r"due to",
    r"because",
    r"as a result of",
    r"result(?:s|ed|ing)? in",
    r"drove",
    r"driven by",
    r"triggered",
    r"owing to",
    r"thanks to",
    r"responsible for",
    r"attribut(?:able|ed) to",
    r"brought about",
    r"impacted",
)
CAUSAL_LEXICON = re.compile(
    r"\b(?:" + "|".join(p.replace(" ", r"\s+") for p in _CAUSAL_PHRASES) + r")\b", re.IGNORECASE
)

HYPOTHESIS_TITLES = {
    "H1": "The patch",
    "H2": "A price change or sale",
    "H3": "Off-topic reviews or a review bomb",
    "H4": "A change in who reviewed",
    "H5": "Noise or seasonality",
}
# The aspects' names in the middle of a sentence: "stability and bugs", but "UX and controls".
ASPECT_WORDS = {
    code: name if name[:2].isupper() else name[0].lower() + name[1:]
    for code, name in ASPECT_NAMES.items()
}
METHOD_WORDS = {"its": "interrupted time series", "synth": "synthetic control"}
# Why a hedged claim stops short of crediting the patch, by the gate's blocker.
HEDGE_REASONS = {
    CAUSES_OFF: "our rule for crediting one wasn't reliable enough on games it had never seen",
    RANGE_INCLUDES_ZERO: "its 90% range includes no change at all",
    PLACEBO_FAILED: "the method's placebo check didn't pass",
    NOT_VALIDATED: "the method's benchmark doesn't cover this estimate",
    CONFOUNDED: "a sale or discount ran within 3 days of the patch",
    VOLUME_SPIKE: "reviews came in a burst that the method can't tell apart from the patch",
    NO_BURST: "no burst of reviews came with it, and without one such an effect is as common on "
    "dates without an update",
    CLOSE_UPDATE: "another update came out less than 14 days before, which the method can't tell "
    "apart from this one",
    AFTER_AWARDS: "the Steam Awards week fell in the 28 days before, and after it the method "
    "raises too many false alarms",
    REVIEW_BOMB: "a review bomb hit in the same days, which the method can't tell apart from the "
    "patch",
    OTHER_DAYS: "it covers other days than the ones asked about",
    SMALL_CHANGE: f"the share itself moved by under {CLEAR_PTS} points",
    NOT_CONFIRMED: "the game's share moves as much in weeks without an update",
    OPPOSITE: "the share itself moved the other way",
    OTHER_START: "the change started on other days than the update",
    BUSY_WINDOW: "a sale, a discount or the Steam Awards week ran on those days",
    OTHER_EVENT: "free days or a new price came with it, which the method can't tell apart from "
    "the patch",
    NOT_MENTIONED: "nothing shows that the reviews mention an update much more than before",
}

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# A number in words escapes V2's check, so a claim states numbers in digits; "one" counts only
# before a unit ("no one" is fine).
NUMBER_WORDS = re.compile(
    r"\b(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    r"|eighty|ninety|hundred|thousand|million|billion)\b"
    r"|\bone(?=[\s-]+(?:point|percent|percentage|hundred|thousand)\b)",
    re.IGNORECASE,
)
# A period in words states no figure, as "14 days" and "2 hours" don't (_EXEMPT_AFTER, _LABELS).
# Kept apart from NUMBER_WORDS, which "What players say" reads too.
_PERIOD_WORDS = re.compile(
    rf"(?:(?:{NUMBER_WORDS.pattern})[\s-]+)+(?=(?:days?|weeks?|hours?)\b)", re.IGNORECASE
)
# Labels that name things rather than state values: a horizon, a patch version, a playtime
# group (the rehearsal's summaries and claims use all three).
_LABELS = re.compile(
    r"\bhorizons?\s+\d+\b"
    r"|\b(?:v|ver\.?|version)\s*\d+(?:\.\d+)*[a-z0-9]*"
    r"|\b\d+(?:\.\d+){2,}[a-z0-9]*"
    r"|\bs\d+\.\d+\b"
    r"|\b(?:patch|update|hotfix|season)\s+\d+(?:\.\d+)?\b"
    r"(?!\s*(?:%|percent|points?|pp\b|reviews?))"
    r"|\b\d+(?:\.\d+)?(?=\s*(?:patch|update|hotfix)\b)"
    r"|\b\d+\s*(?:-|to|and)\s*\d+\s*\+?\s*(?:h|hrs?|hours?)\b"
    r"|\b\d+\s*\+?\s*(?:h|hrs?|hours?)\b(?:\s*plus)?",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# Whole month names with their capital: "40 declined" and "35 may have" aren't dates.
_EXEMPT_AFTER = re.compile(
    r"\s*-?\s*(?:days?\b|weeks?\b|% (?:range|interval)\b|"
    r"(?-i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b)",
    re.IGNORECASE,
)
_YEAR = re.compile(r"(?:19|20)\d\d")
_COUNTED = re.compile(
    r"\s*(?:%|percent|points?\b|reviews?\b|players?\b|mentions?\b)", re.IGNORECASE
)


# V2's direction check: words for a rise or a fall, read against the sign of a change.
_FALL = re.compile(
    r"\b(?:fell|fall(?:s|ing)?|drop(?:s|ped|ping)?|declin(?:e|ed|es|ing)|"
    r"decreas(?:e|ed|es|ing)|lower(?:ed)?|shr(?:ank|unk|inks?)|dip(?:s|ped)?|"
    r"slip(?:s|ped)?|reduc(?:e|ed|es|ing)|cut)\b",
    re.IGNORECASE,
)
_RISE = re.compile(
    r"\b(?:r(?:ose|ise|ises|ising|isen)|increas(?:e|ed|es|ing)|higher|"
    r"gr(?:ew|ow|ows|owing|own)|gain(?:s|ed)?|climb(?:s|ed)?|jump(?:s|ed)?)\b",
    re.IGNORECASE,
)
# Result fields holding a signed change; the rest are levels, which a fall can't make negative.
CHANGE_FIELDS = frozenset({"change", "effect", *PARTS, NEW_PLAYERS_CHANGE})

NO_ESTIMATE_CITED = "no_estimate_cited"  # V4's cause when a causal claim cites no estimate row


@dataclass(frozen=True)
class CausalCheck:
    """What V4 did with one causal claim, and the gate's blocker when it didn't allow it
    (NO_ESTIMATE_CITED when the claim cites no estimate row)."""

    claim_id: str
    outcome: Literal["allowed", "reworded", "withheld"]
    blocked_by: str | None


@dataclass(frozen=True)
class Verified:
    claims: list[Claim]
    withheld: list[WithheldClaim]
    pass_rates: dict[str, float]  # per rule: claims that passed / claims it applied to
    causal_checks: tuple[CausalCheck, ...] = ()  # V4's outcome per causal claim reaching it


# Helpers shared by the rules.


def _segments(path: str) -> list[str]:
    parts: list[str] = []
    for piece in path.strip().lstrip("$").strip(".").split("."):
        name, *indexes = piece.split("[")
        if name:
            parts.append(name)
        parts += [i.rstrip("]") for i in indexes]
    return parts


def extract(result: Any, path: str) -> Any:
    """The value at a dotted path (`aspects.performance.negative.change`, `points[2].share` or
    `points.2.share`); KeyError, IndexError or ValueError when it isn't there."""
    node = result
    for part in _segments(path):
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict):
            node = node[part]
        else:
            raise KeyError(path)
    return node


def _spaces(text: str) -> str:
    return " ".join(text.split())


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.casefold()).split()


def _runs(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + LEAK_WORDS]) for i in range(len(words) - LEAK_WORDS + 1)}


def retrieved_runs(texts: Iterable[str]) -> set[tuple[str, ...]]:
    return set().union(*(_runs(t) for t in texts))


def leaks(text: str, runs: set[tuple[str, ...]]) -> bool:
    return not _runs(text).isdisjoint(runs)


def _outcome_words(row: StoredEstimate) -> str:
    if row.outcome == POSITIVE_SHARE:
        words = "the positive share"
    elif row.outcome == VOLUME:
        words = "review volume"
    elif row.outcome.startswith("aspect:"):
        code = row.outcome.removeprefix("aspect:")
        words = f"the share of negative reviews mentioning {ASPECT_WORDS.get(code, code)}"
    else:
        words = row.outcome
    if row.sample == "established":
        words += " among players with 10 or more hours"
    return words


def _amount(row: StoredEstimate, value: float) -> str:
    return f"{value:+.1f}%" if row.outcome == VOLUME else f"{value:+.1f} points"


def hedge(row: StoredEstimate, gate: Gate) -> str:
    """V4's fixed rewording of a causal claim the gate blocks, stating the estimate without
    crediting the patch."""
    if row.effect is None or row.lo90 is None or row.hi90 is None:
        raise ValueError("a hedge states an estimate: this row has none")
    outcome = _outcome_words(row)
    reason = HEDGE_REASONS.get(gate.blocked_by or "", "the causal checks didn't pass")
    return (
        f"Over the {row.horizon} days from the patch, {outcome} was {_amount(row, row.effect)} "
        f"against the {METHOD_WORDS.get(row.method, row.method)} estimate of what it would have "
        f"been without the patch (90% range {row.lo90:+.1f} to {row.hi90:+.1f}). That isn't "
        f"enough to credit the patch: {reason}."
    )


# The rules.


class _Tally:
    def __init__(self) -> None:
        self.applied: dict[str, int] = {}
        self.passed: dict[str, int] = {}

    def check(self, rule: str, ok: bool) -> bool:
        self.applied[rule] = self.applied.get(rule, 0) + 1
        self.passed[rule] = self.passed.get(rule, 0) + int(ok)
        return ok

    def rates(self) -> dict[str, float]:
        return {rule: self.passed[rule] / n for rule, n in sorted(self.applied.items())}


def _cited_result(call: ToolCall, tools: Tools) -> Any:
    """The cited call's result: executed again on this bundle, or as recorded for the model's
    network tools."""
    return call.result if call.tool in NETWORK_TOOLS else tools.rerun(call)


def _cited_figure(claim: Claim, call: ToolCall | None, tools: Tools) -> float | None:
    """The number where the claim says its value is; None when there's none."""
    if claim.evidence is None or call is None:
        return None
    result = _cited_result(call, tools)
    try:
        actual = extract(result, claim.evidence.json_path)
    except (KeyError, IndexError, ValueError):
        return None
    if isinstance(actual, bool) or not isinstance(actual, int | float):
        return None
    return float(actual)


def _leaves(value: Any) -> list[float]:
    if isinstance(value, Mapping):
        return [x for v in value.values() for x in _leaves(v)]
    if isinstance(value, list | tuple):
        return [x for v in value for x in _leaves(v)]
    if isinstance(value, int | float) and not isinstance(value, bool):
        return [float(value)]
    return []


# What V2 found wrong with a claim, in the order it looks.
NUMBER_FAULTS = {
    "missing": "no figure where the claim says it is",
    "value": "another figure than the tool's",
    "in_words": "a number in words",
    "not_cited": "a figure with nothing cited for it",
    "figure": "a figure the tool never gave",
    "direction": "a rise called a fall, or the reverse",
}


def _number_fault(claim: Claim, call: ToolCall | None, tools: Tools, trace: Trace) -> str | None:
    """Which of NUMBER_FAULTS a claim has; None when its numbers match the data."""
    if claim.value is not None:
        actual = _cited_figure(claim, call, tools)
        if actual is None:
            return "missing"
        if not claim.tolerance.accepts(claim.value, actual):
            return "value"
    if NUMBER_WORDS.search(_PERIOD_WORDS.sub(" ", claim.text)):
        return "in_words"
    if claim.value is None and _stated(claim.text):
        return "not_cited"
    if not _numbers_hold(claim, call, trace):
        return "figure"
    return None if _direction_holds(claim, call) else "direction"


def _numbers_hold(claim: Claim, call: ToolCall | None, trace: Trace) -> bool:
    """Every number the sentence states is the claim's value (within its tolerance) or, as
    rounded, a number in this run's results of the cited tool (the window's and the baseline's
    series are two calls of one tool); a claim without a value states no number."""
    stated = _stated(claim.text)
    if not stated:
        return True
    if claim.value is None:
        return False
    value = claim.value
    pool = [value]
    if call is not None:
        pool += [x for c in trace.calls if c.tool == call.tool for x in _leaves(c.result)]
    return all(
        claim.tolerance.accepts(number, abs(value))
        or any(_as_rounded(number, decimals, x) for x in pool)
        for number, decimals in stated
    )


def _direction_holds(claim: Claim, call: ToolCall | None) -> bool:
    """Rise or fall words agree with the sign of a change the claim states. Speaking of
    negative reviews flips the direction of a positive-share quantity (the patch's estimate
    of the positive share, the decomposition): their share moves the other way."""
    if claim.value is None or claim.value == 0 or claim.evidence is None or call is None:
        return True
    leaf = _segments(claim.evidence.json_path)[-1]
    if leaf not in CHANGE_FIELDS:
        return True
    falls, rises = bool(_FALL.search(claim.text)), bool(_RISE.search(claim.text))
    if falls == rises:  # no direction stated, or both
        return True
    positive_share = (call.tool == "decompose_change" and leaf in PARTS) or (
        call.tool == "estimate_patch_effect"
        and call.args.get("outcome", POSITIVE_SHARE) == POSITIVE_SHARE
    )
    upward = rises != (positive_share and re.search(r"\bnegative\b", claim.text, re.I) is not None)
    return upward == (claim.value > 0)


def _quotes_hold(claim: Claim, retrieved: Mapping[int, str]) -> bool:
    if any(rid not in retrieved for rid in claim.review_ids):
        return False
    for quote in claim.quote_spans:
        text = retrieved.get(quote.review_id)
        span = _spaces(quote.text)
        if text is None or not span or span not in _spaces(text):
            return False
    return True


def _cited_row(claim: Claim, call: ToolCall | None, tools: Tools) -> StoredEstimate | None:
    """The estimate row a claim cites: the horizon its path names, or the only one served."""
    if call is None or claim.evidence is None or call.tool != "estimate_patch_effect":
        return None
    rows = tools.estimate_rows(call)
    parts = _segments(claim.evidence.json_path)
    if len(parts) >= 2 and parts[0] == "horizons":
        return next((r for r in rows if str(r.horizon) == parts[1]), None)
    return rows[0] if len(rows) == 1 else None


def _is_causal(claim: Claim) -> bool:
    return claim.claim_type == "causal" or CAUSAL_LEXICON.search(claim.text) is not None


def _verify(
    claim: Claim,
    trace: Trace,
    tools: Tools,
    runs: set[tuple[str, ...]],
    tally: _Tally,
    checks: list[CausalCheck],
    gate_of: Callable[[StoredEstimate], Gate],
) -> tuple[Claim | None, str | None, str | None]:
    """The claim as shipped, or None with the rule that withheld it and, for V2, why."""
    call = None if claim.evidence is None else trace.find(claim.evidence.call_id)
    v1 = call is not None if claim.evidence is not None else (
        claim.value is None and bool(claim.quote_spans)
    )  # fmt: skip
    if not tally.check("V1", v1):
        return None, "V1", None
    fault = _number_fault(claim, call, tools, trace)
    if not tally.check("V2", fault is None):
        return None, "V2", fault
    if claim.supporting_reviews and not tally.check("V3", _quotes_hold(claim, trace.retrieved)):
        return None, "V3", None
    if _is_causal(claim):
        row = _cited_row(claim, call, tools)
        gate = None if row is None else gate_of(row)
        tally.check("V4", gate is not None and gate.allowed)
        if row is None or gate is None:
            checks.append(CausalCheck(claim.claim_id, "withheld", NO_ESTIMATE_CITED))
            return None, "V4", None
        if gate.allowed:
            checks.append(CausalCheck(claim.claim_id, "allowed", None))
            if gate.caveat:
                claim = claim.model_copy(update={"text": f"{claim.text} {gate.caveat}"})
        elif row.effect is None or row.lo90 is None or row.hi90 is None:
            checks.append(CausalCheck(claim.claim_id, "withheld", gate.blocked_by))
            return None, "V4", None
        else:
            checks.append(CausalCheck(claim.claim_id, "reworded", gate.blocked_by))
            claim = claim.model_copy(
                update={"text": hedge(row, gate), "claim_type": "comparative", "reworded": True}
            )
    if claim.claim_type != "causal" and not tally.check(
        "V5", CAUSAL_LEXICON.search(claim.text) is None
    ):
        return None, "V5", None
    leaked = leaks(claim.text, runs) or (claim.unit is not None and leaks(claim.unit, runs))
    if not tally.check("V7", not leaked):
        return None, "V7", None
    basis = None
    if call is not None and claim.evidence is not None:
        basis = review_basis(call.tool, _cited_result(call, tools), claim.evidence.json_path)
    return claim.model_copy(update={"based_on": basis}), None, None


def verify_claims(
    claims: Sequence[Claim],
    trace: Trace,
    tools: Tools,
    config: CausalConfig,
    *,
    review_bomb: bool = False,
    change: Change | None = None,
) -> Verified:
    """Every claim through V1-V5 and V7, in order; the stored claim as drafted when withheld.
    What V4's gate reads: `review_bomb`, the rules support H3 for this window; `change`, what the
    page shows of the change."""

    def gate_of(row: StoredEstimate) -> Gate:
        return causal_gate(row, config, review_bomb=review_bomb, change=change)

    runs = retrieved_runs(trace.retrieved.values())
    tally = _Tally()
    kept: list[Claim] = []
    withheld: list[WithheldClaim] = []
    checks: list[CausalCheck] = []
    for claim in claims:
        verified, rule, why = _verify(claim, trace, tools, runs, tally, checks, gate_of)
        if verified is not None:
            kept.append(verified)
        else:
            withheld.append(WithheldClaim(claim=claim, rule=rule or "V1", why=why))
    return Verified(kept, withheld, tally.rates(), tuple(checks))


def safe_findings(
    findings: Sequence[Finding], verified: Sequence[Claim], retrieved: Mapping[int, str]
) -> list[Finding]:
    """Findings whose title repeats review text, or uses causal words without a verified causal
    claim under it, get their explanation's plain title instead."""
    runs = retrieved_runs(retrieved.values())
    causal = {c.claim_id for c in verified if c.claim_type == "causal" and not c.reworded}
    safe = []
    for finding in findings:
        overclaims = CAUSAL_LEXICON.search(finding.title) and not causal & set(finding.claim_ids)
        if leaks(finding.title, runs) or overclaims:
            finding = finding.model_copy(update={"title": HYPOTHESIS_TITLES[finding.hypothesis]})
        safe.append(finding)
    return safe


# The reviews behind each figure of the core tools' results.
_PERIOD_FIGURES = frozenset(
    {"reviews", "positives", "share", "lo90", "hi90", "new_players", "new_players_share"}
)
_ASPECT_FIGURES = {
    "window_mentions": "window",
    "window_share": "window",
    "window_scored": "window",
    "baseline_mentions": "baseline",
    "baseline_share": "baseline",
    "baseline_scored": "baseline",
    "change": "both",
    "lo90": "both",
    "hi90": "both",
}
_MENTION_FIGURES = {
    "window_mentions": "window",
    "window_share": "window",
    "window_reviews": "window",
    "baseline_mentions": "baseline",
    "baseline_share": "baseline",
    "baseline_reviews": "baseline",
    "change": "both",
}
_BUCKET_FIGURES = {
    "window_share": "window",
    "window_reviews": "window",
    "baseline_share": "baseline",
    "baseline_reviews": "baseline",
}
_MIX_FIGURES = {"window_mix": "window", "baseline_mix": "baseline"}  # of the period's reviews


def _periods(counts: Mapping[str, Any], which: str, count: str) -> int:
    window, baseline = int(counts[f"window_{count}"]), int(counts[f"baseline_{count}"])
    return {"window": window, "baseline": baseline, "both": window + baseline}[which]


def review_basis(tool: str, result: Any, json_path: str) -> int | None:
    """How many reviews the figure at `json_path` in a core tool's result was computed from: a
    period's reviews for its share and counts, an aspect's scored reviews of that polarity (both
    periods' for its change and the change's interval), the negative or positive reviews read for
    mentions of an update, the who-reviewed split's reviews (both periods' for its parts). None
    where no review count stands behind the figure: an estimate, a price field, a patch list, the
    model's network tools, an error."""
    try:
        parts = _segments(json_path)
        leaf = parts[-1]
        if tool in ("get_game_overview", "sentiment_timeseries"):
            period = extract(result, ".".join(parts[:-1]))
            return int(period["reviews"]) if leaf in _PERIOD_FIGURES else None
        if tool == "aspect_breakdown" and leaf in _ASPECT_FIGURES:
            side = extract(result, ".".join(parts[:-1]))  # an aspect's, or no_reason's
            return _periods(side, _ASPECT_FIGURES[leaf], "scored")
        if tool == "update_mentions" and leaf in _MENTION_FIGURES:
            side = extract(result, ".".join(parts[:-1]))
            return _periods(side, _MENTION_FIGURES[leaf], "reviews")
        if tool == "decompose_change":
            if (parts[1] if parts[0] == "intervals" else parts[0]) in (*PARTS, NEW_PLAYERS_CHANGE):
                return _periods(result, "both", "reviews")
            if len(parts) == 1 and leaf in ("window_reviews", "baseline_reviews"):
                return int(result[leaf])
            if parts[0] == "buckets" and len(parts) == 3 and leaf in _MIX_FIGURES:
                return _periods(result, _MIX_FIGURES[leaf], "reviews")
            if parts[0] == "buckets" and len(parts) == 3 and leaf in _BUCKET_FIGURES:
                return _periods(result["buckets"][parts[1]], _BUCKET_FIGURES[leaf], "reviews")
    except (KeyError, IndexError, ValueError, TypeError):
        return None
    return None


def _stated(text: str) -> list[tuple[float, int]]:
    """The numbers a sentence states as values, unsigned (the sign is in the words), each with
    its decimal places: not dates, years, durations, the 90% range, horizons, playtime groups
    or patch versions."""
    text = _LABELS.sub(" ", _ISO_DATE.sub(" ", text))
    values = []
    for match in _NUMBER.finditer(text):
        token = match.group()
        if _EXEMPT_AFTER.match(text, match.end()):
            continue
        if _YEAR.fullmatch(token) and not _COUNTED.match(text, match.end()):
            continue
        value = float(token.replace(",", ""))
        values.append((value, len(token.partition(".")[2])))
    return values


def _as_rounded(stated: float, decimals: int, actual: float) -> bool:
    """`stated` is `actual` (unsigned) rounded to the places it shows."""
    return abs(stated - abs(actual)) <= 0.5 * 10.0**-decimals + 1e-9


def basic_claims(evidence: CoreEvidence) -> list[Claim]:
    """The basic report's fixed sentences (design D8), each citing its core tool call."""
    ids = evidence.call_ids
    drafts: list[dict[str, Any]] = []
    window, baseline = evidence.window, evidence.baseline
    if "window" in ids and window.get("share") is not None and baseline.get("share") is not None:
        drafts.append(
            {
                "text": f"The positive share went from {baseline['share']:.1f}% before "
                f"to {window['share']:.1f}%.",
                "claim_type": "comparative",
                "value": window["share"],
                "unit": "%",
                "evidence": {"call_id": ids["window"], "json_path": "total.share"},
            }
        )
    if "window" in ids and window.get("new_players_share") is not None:
        drafts.append(
            {
                "text": f"Players with under 2 hours wrote {window['new_players_share']:.1f}% of "
                "the reviews.",
                "claim_type": "descriptive",
                "value": window["new_players_share"],
                "unit": "%",
                "evidence": {"call_id": ids["window"], "json_path": "total.new_players_share"},
            }
        )
    row = evidence.estimate
    if (
        "estimate" in ids
        and row is not None
        and row.effect is not None
        and row.lo90 is not None
        and row.hi90 is not None
    ):
        drafts.append(
            {
                "text": f"Over the {row.horizon} days from the patch, the positive share was "
                f"{row.effect:+.1f} points against the {METHOD_WORDS.get(row.method, row.method)} "
                f"estimate of what it would have been without the patch (90% range "
                f"{row.lo90:+.1f} to {row.hi90:+.1f}).",
                "claim_type": "comparative",
                "value": round(row.effect, 2),
                "unit": "pp",
                "evidence": {
                    "call_id": ids["estimate"],
                    "json_path": f"horizons.{row.horizon}.effect",
                },
            }
        )
    split = evidence.decomposition
    if "decomposition" in ids and "error" not in split:
        drafts.append(
            {
                "text": f"Of the {split['total']:+.1f}-point change in the positive share, "
                f"{split['composition']:+.1f} points came with a change in who reviewed "
                "(their playtime at review).",
                "claim_type": "comparative",
                "value": split["composition"],
                "unit": "pp",
                "evidence": {"call_id": ids["decomposition"], "json_path": "composition"},
            }
        )
    moved = []  # aspects whose share among negative reviews changed, its interval excluding 0
    for code, sides in evidence.aspects.get("aspects", {}).items():
        side = sides["negative"]
        if side["change"] is not None and not side["lo90"] <= 0 <= side["hi90"]:
            moved.append((abs(side["change"]), code, side))
    if "aspects" in ids and moved:
        _, code, side = max(moved, key=lambda m: (m[0], m[1]))
        drafts.append(
            {
                "text": f"Among negative reviews, mentions of {ASPECT_WORDS.get(code, code)} went "
                f"from {side['baseline_share']:.1f}% to {side['window_share']:.1f}%.",
                "claim_type": "comparative",
                "value": side["change"],
                "unit": "pp",
                "evidence": {
                    "call_id": ids["aspects"],
                    "json_path": f"aspects.{code}.negative.change",
                },
            }
        )
    return [Claim.model_validate({**d, "claim_id": f"b{i}"}) for i, d in enumerate(drafts, 1)]
