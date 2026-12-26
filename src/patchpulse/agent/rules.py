"""The hypothesis rules (design D5, spec §10.3): H1-H5 set from the core evidence by fixed rules,
never by the model. Each result names the rule that set it and the values it read.

The thresholds are below, each with its reason; Seif reviews them before the first acceptance run,
and after Phase 6 has graded the golden set they change only through a ledgered ruling with a
re-run (the discipline of ADR-007). Intervals are 90%; changes are in percentage points, window
against baseline. The change in the positive share, its parts and new players' share are judged
against the game's own past weeks (ADR-029); an explanation needs a change to explain, so H2 and
H4 aren't supported unless the positive share clearly moved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from patchpulse.agent.gate import Change, causal_gate
from patchpulse.agent.timing import Start
from patchpulse.agent.tools import NEW_PLAYERS_CHANGE
from patchpulse.causal.config import CausalConfig
from patchpulse.causal.store import StoredEstimate
from patchpulse.labeling.taxonomy import NO_REASON

# H1: a range inside +-2 points around 0 rules out an effect the site would call meaningful (the
# positive share's day-to-day noise on a game with tens of reviews a day is several points).
H1_NULL_BAND_PTS = 2.0
# H2: new players' share up by 5 points or more: a sale's audience, not week-to-week drift.
H2_NEW_PLAYERS_PTS = 5.0
# H3: what a review bomb brings among negative reviews, from which any one counts: reviews that give
# no reason, or complaints about the publisher or the players rather than the game.
H3_SIGNALS = (NO_REASON, "access_drm", "developer_trust", "community")
# H3: how big the rise must be, in points, at the low end of its range. Measured with the 15-topic
# model (23 Dec 2026): 24 to 30 in the golden set's three review bombs, 7 at most in its 24 other
# incidents. Of 133 patch weeks, 2 pass: one is a golden bomb, the other Helldivers 2's last week of
# May 2025, with a burst of negative reviews that give no reason. A burst isn't asked for, though:
# one of the three bombs had none.
H3_RISE_PTS = 15.0
# The reviews back the update when, among those that moved the share (negative ones for a fall,
# positive ones for a rise), the share mentioning an update rose by more than this many points, with
# enough reviews before and after to tell. The line is the measured one, not rounded: 19 in 20 clear
# changes without an update stay under it (25 December 2026, ADR-030). 8 of 10 changes known to come
# from an update pass it, and none of 7 from something else.
MENTION_RISE_PTS = 10.1
MIN_MENTION_REVIEWS = 30
# H4: the mix of reviewers explains at least half of the change in the positive share.
H4_COMPOSITION_SHARE = 0.5
# H4: a composition part under 1 point is too small to matter for the share.
H4_SMALL_PTS = 1.0
# H5: a change of 8 points or more isn't called an ordinary week's only because the game swings too
# much to tell: 3% of quiet weeks move that far (before April 2026, a week against four).
H5_BIG_PTS = 8.0

# A change is dated when the days it can have started on are at most a week.
DATED_DAYS = 7

Status = Literal["supported", "rejected", "inconclusive"]
Evidence = dict[str, float | bool | None]
Result = dict[str, Any]


class HypothesisResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: Literal["H1", "H2", "H3", "H4", "H5"]
    status: Status
    rule: str  # "<code>.<rule id>": which branch of the rule set the status
    evidence: Evidence


@dataclass(frozen=True)
class CoreEvidence:
    """The core tool results (design D4, step 2) the rules read.

    `estimate` is the served positive-share row at the report's horizon (None without a patch or
    an estimate); `window`, `baseline` and `near_start` are sentiment_timeseries totals over the
    window, the baseline and the 7 days around the bundle's start (or the window's first day);
    `aspects` and `decomposition` are aspect_breakdown and decompose_change over the window
    against the baseline (decomposition may be an error result). `call_ids` names the trace's
    call behind each of them (keys: estimate, window, baseline, near_start, aspects,
    decomposition), so the basic report's claims can cite them. `awards_days` counts the window's
    days in a Steam Awards week; `same_days` says the estimate covers exactly the window's days,
    which a visitor's question may not ask for. `start` is when the change started (None with too
    few days to tell). `mentions` is update_mentions over the same days
    (an error while a day isn't counted). `events` is other_events from 3 days before the start to
    the window's last day. `usual` is usual_level before the window, and `around` came_out: of the
    days close to the start of a clear change when we can date it (`dated_start`), of all the days
    otherwise."""

    estimate: StoredEstimate | None
    window: Result
    baseline: Result
    near_start: Result
    aspects: Result
    decomposition: Result
    call_ids: Mapping[str, str] = field(default_factory=dict)
    awards_days: int = 0
    same_days: bool = True
    start: Start | None = None
    mentions: Result | None = None
    events: tuple[Result, ...] = ()
    usual: Result | None = None
    around: Result | None = None


def is_supported(hypotheses: Sequence[HypothesisResult], code: str) -> bool:
    return any(h.code == code and h.status == "supported" for h in hypotheses)


def _excludes_zero(lo: float | None, hi: float | None) -> bool | None:
    if lo is None or hi is None:
        return None
    return not lo <= 0 <= hi


def _interval(result: Result, part: str) -> tuple[float | None, float | None]:
    if "error" in result:
        return None, None
    lo, hi = result["intervals"][part]
    return lo, hi


def _value(result: Result, part: str) -> float | None:
    return None if "error" in result else result[part]


def mention_side(evidence: CoreEvidence) -> tuple[str, Result] | None:
    """The reviews that moved the share, "negative" for a fall and "positive" for a rise, with how
    many of them mention an update before and after. None while that isn't counted."""
    mentions = evidence.mentions
    before, after = evidence.baseline["share"], evidence.window["share"]
    if mentions is None or "error" in mentions or before is None or after is None:
        return None
    side = "negative" if after < before else "positive"
    return side, mentions[side]


def enough_to_check(side: Result) -> bool:
    return bool(min(side["window_reviews"], side["baseline_reviews"]) >= MIN_MENTION_REVIEWS)


def _mentioned(evidence: CoreEvidence) -> bool | None:
    """Whether the reviews mention an update much more than before; None when we can't tell."""
    found = mention_side(evidence)
    if found is None or not enough_to_check(found[1]):
        return None
    return bool(found[1]["change"] > MENTION_RISE_PTS)


def change_in(evidence: CoreEvidence) -> Change:
    """The change as a page shows it: whole percentages, and whether the game's own quiet weeks
    confirm it (ADR-029)."""
    return Change.of(
        evidence.baseline["share"],
        evidence.window["share"],
        _excludes_zero(*_interval(evidence.decomposition, "total")),
        sale_days=evidence.window["sale_days"],
        discount_days=evidence.window["discount_days"],
        awards_days=evidence.awards_days,
        same_days=evidence.same_days,
        on_time=evidence.start is None or evidence.start.on_time,
        mentioned=_mentioned(evidence),
        other_event=bool(evidence.events),
    )


def dated_start(evidence: CoreEvidence) -> Start | None:
    """When a clear change started, if the days say it to within a week and the share moved the
    same way from there."""
    change, start = change_in(evidence), evidence.start
    if start is None or not change.clear or start.width > DATED_DAYS:
        return None
    return start if start.up == ((change.points or 0) > 0) else None


def _h1(evidence: CoreEvidence, config: CausalConfig, h3: HypothesisResult) -> HypothesisResult:
    row = evidence.estimate
    if row is None or row.effect is None or row.lo90 is None or row.hi90 is None:
        values: Evidence = {"effect": None, "lo90": None, "hi90": None, "gate_allowed": False}
        return HypothesisResult(
            code="H1", status="inconclusive", rule="H1.no_estimate", evidence=values
        )
    gate = causal_gate(
        row, config, review_bomb=h3.status == "supported", change=change_in(evidence)
    )
    values = {
        "effect": row.effect,
        "lo90": row.lo90,
        "hi90": row.hi90,
        "gate_allowed": gate.allowed,
    }
    if gate.allowed:
        status: Status = "supported"
        rule = "H1.gate_allows"
    elif -H1_NULL_BAND_PTS <= row.lo90 <= 0 <= row.hi90 <= H1_NULL_BAND_PTS:
        status, rule = "rejected", "H1.null_band"
    elif row.lo90 <= 0 <= row.hi90:
        status, rule = "inconclusive", "H1.wide_range"
    else:
        status, rule = "inconclusive", f"H1.blocked.{gate.blocked_by}"
    return HypothesisResult(code="H1", status=status, rule=rule, evidence=values)


def _h2(evidence: CoreEvidence) -> HypothesisResult:
    near = evidence.near_start
    change = _value(evidence.decomposition, NEW_PLAYERS_CHANGE)
    lo, hi = _interval(evidence.decomposition, NEW_PLAYERS_CHANGE)
    comp_lo, comp_hi = _interval(evidence.decomposition, "composition")
    values: Evidence = {
        "sale_days": near["sale_days"],
        "discount_days": near["discount_days"],
        "price_unknown_days": near["price_unknown_days"],
        "new_players_change": change,
        "new_players_lo90": lo,
        "new_players_hi90": hi,
        "composition_lo90": comp_lo,
        "composition_hi90": comp_hi,
    }
    on_sale = near["sale_days"] > 0 or near["discount_days"] > 0
    new_players_up = (
        change is not None and lo is not None and change >= H2_NEW_PLAYERS_PTS and lo > 0
    )
    mix_moved = new_players_up or _excludes_zero(comp_lo, comp_hi) is True
    share_moved = _excludes_zero(*_interval(evidence.decomposition, "total"))
    status: Status
    if not on_sale and evidence.events:  # free days and a new price are a change of price too
        status, rule = "inconclusive", "H2.other_event"
    elif not on_sale and near["price_unknown_days"] == 0:
        status, rule = "rejected", "H2.no_sale"
    elif not on_sale:
        status, rule = "inconclusive", "H2.discounts_unknown"
    elif share_moved is None:
        status, rule = "inconclusive", "H2.unknown_change"
    elif not share_moved:
        status, rule = "inconclusive", "H2.no_change"
    elif mix_moved:
        status, rule = "supported", "H2.sale_and_mix"
    else:
        status, rule = "inconclusive", "H2.mix_steady"
    return HypothesisResult(code="H2", status=status, rule=rule, evidence=values)


def signal_side(aspects: Result, signal: str) -> dict[str, Any]:
    """One review-bomb signal's share among negative reviews: its change and range. All None when
    there is no breakdown, as in data that still has an earlier list of topics."""
    if "error" in aspects:
        return {"change": None, "lo90": None, "hi90": None}
    shares = aspects if signal == NO_REASON else aspects["aspects"]
    side: dict[str, Any] = shares[signal]["negative"]
    return side


def _h3(evidence: CoreEvidence) -> HypothesisResult:
    spike = None if evidence.estimate is None else "volume_spike" in evidence.estimate.flags
    values: Evidence = {"volume_spike": spike}
    ranges: list[tuple[float, float]] = []
    for signal in H3_SIGNALS:
        side = signal_side(evidence.aspects, signal)
        values |= {f"{signal}_{part}": side[part] for part in ("change", "lo90", "hi90")}
        if side["lo90"] is not None and side["hi90"] is not None:
            ranges.append((side["lo90"], side["hi90"]))
    status: Status
    if not ranges:
        status, rule = "inconclusive", "H3.unknown"
    elif max(lo for lo, _ in ranges) >= H3_RISE_PTS:
        status, rule = "supported", "H3.big_rise"
    elif max(hi for _, hi in ranges) < H3_RISE_PTS:
        status, rule = "rejected", "H3.no_big_rise"
    else:
        status, rule = "inconclusive", "H3.wide_range"
    return HypothesisResult(code="H3", status=status, rule=rule, evidence=values)


def _h4(evidence: CoreEvidence, h2: HypothesisResult) -> HypothesisResult:
    composition = _value(evidence.decomposition, "composition")
    total = _value(evidence.decomposition, "total")
    lo, hi = _interval(evidence.decomposition, "composition")
    h2_supported = h2.status == "supported"
    values: Evidence = {
        "composition": composition,
        "composition_lo90": lo,
        "composition_hi90": hi,
        "total_change": total,
        "h2_supported": h2_supported,
    }
    mix_moved = _excludes_zero(lo, hi)
    share_moved = _excludes_zero(*_interval(evidence.decomposition, "total"))
    status: Status
    if composition is None or total is None:
        status, rule = "inconclusive", "H4.no_decomposition"
    elif mix_moved is None or share_moved is None:
        status, rule = "inconclusive", "H4.unknown_change"
    elif not mix_moved and abs(composition) < H4_SMALL_PTS:
        status, rule = "rejected", "H4.composition_small"
    elif not share_moved:
        status, rule = "inconclusive", "H4.no_change"
    elif mix_moved and composition * total < 0:
        status, rule = "rejected", "H4.opposite"
    elif mix_moved and abs(composition) >= H4_COMPOSITION_SHARE * abs(total):
        if h2_supported:
            status, rule = "inconclusive", "H4.explained_by_price"
        else:
            status, rule = "supported", "H4.composition_large"
    else:
        status, rule = "inconclusive", "H4.otherwise"
    return HypothesisResult(code="H4", status=status, rule=rule, evidence=values)


def _h5(evidence: CoreEvidence, others: list[HypothesisResult]) -> HypothesisResult:
    row = evidence.estimate
    effect_lo = None if row is None else row.lo90
    effect_hi = None if row is None else row.hi90
    total = _value(evidence.decomposition, "total")
    total_lo, total_hi = _interval(evidence.decomposition, "total")
    other_supported = any(r.status == "supported" for r in others)
    values: Evidence = {
        "effect_lo90": effect_lo,
        "effect_hi90": effect_hi,
        "total_change": total,
        "total_lo90": total_lo,
        "total_hi90": total_hi,
        "other_supported": other_supported,
    }
    effect_moved = _excludes_zero(effect_lo, effect_hi)
    total_moved = _excludes_zero(total_lo, total_hi)
    status: Status
    if effect_moved or total_moved:
        status, rule = "rejected", "H5.change_established"
    elif total_moved is None:
        status, rule = "inconclusive", "H5.unknown"
    elif other_supported:
        status, rule = "inconclusive", "H5.other_explanation"
    elif total is not None and abs(total) >= H5_BIG_PTS:
        status, rule = "inconclusive", "H5.big_change"
    else:
        status, rule = "supported", "H5.no_change"
    return HypothesisResult(code="H5", status=status, rule=rule, evidence=values)


def decide(evidence: CoreEvidence, config: CausalConfig) -> list[HypothesisResult]:
    """H1 to H5, in order. H3 is decided first: a supported review bomb blocks H1 (the gate)."""
    h3 = _h3(evidence)
    h1 = _h1(evidence, config, h3)
    h2 = _h2(evidence)
    h4 = _h4(evidence, h2)
    return [h1, h2, h3, h4, _h5(evidence, [h1, h2, h3, h4])]
