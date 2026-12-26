"""The verdict (ADR-030): what a report opens with. Was it the update, and how sure are we?

Four levels, checked in this order, plus a missing answer:
- `none`, no clear change: under CLEAR_PTS points on the whole percentages shown, or no more than
  the game does in its quiet weeks (ADR-029);
- `established`: a clear change with an estimated effect and a burst of reviews that mention an
  update much more than before, and nothing else going on: it passes every check of the causal gate.
  The only level that says "caused";
- `likely`: the same beside a doubt that keeps the sign common at real updates and rare elsewhere
  (`_likely`);
- `clear`, cause unknown: a clear change and neither of the above. Beside free days, a new price or
  going free to play it is this level too, with both named: nothing tells the two apart;
- `no_data`: too few reviews or past weeks to tell.

The levels and their lines were tested on dates without an update, where any level that credits the
update is wrong; ADR-030 has the rates. The sentences are fixed: no model writes or changes one, so
the site, the stored reports and Ask can't disagree. A change to a line or a sentence needs a new
VERDICT_VERSION, which makes every stored report due again.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict

from patchpulse.agent import gate
from patchpulse.agent.evidence import NEAR_START_DAYS, Scope, days_in
from patchpulse.agent.gate import CLEAR_PTS, NO_BURST, NOT_MENTIONED, Change, no_effect
from patchpulse.agent.rules import (
    H3_RISE_PTS,
    H3_SIGNALS,
    CoreEvidence,
    HypothesisResult,
    change_in,
    enough_to_check,
    is_supported,
    mention_side,
    signal_side,
)
from patchpulse.causal.config import CausalConfig
from patchpulse.causal.placebos import MIN_PLACEBOS
from patchpulse.ingest.events import EventKind
from patchpulse.labeling.taxonomy import NO_REASON

VERDICT_VERSION = "v2"

Level = Literal["established", "likely", "clear", "none", "no_data"]
CLEAR_LEVELS = frozenset({"established", "likely", "clear"})
PERIODS = ("window", "baseline")

# What keeps a clear change with an estimated effect from being the update's, with the gate's
# NO_BURST and NOT_MENTIONED.
SALE = "sale"
AFTER_AWARDS = "after_awards"
AWARDS_WEEK = "awards_week"
CLOSE_UPDATE = "close_update"
REVIEW_BOMB = "review_bomb"
WHO_REVIEWED = "who_reviewed"
# What else happened, in the order a title names one (ingest/events.py's kinds).
EVENTS = (EventKind.FREE_TO_PLAY, EventKind.FREE_DAYS, EventKind.NEW_PRICE)
EVENT_CODES = frozenset(kind.value for kind in EVENTS)
WEEKEND_DAYS = 5  # free days up to this many, over a Saturday and a Sunday, are a weekend

TITLES: dict[Level, str] = {
    "established": "Established: the update caused it",
    "likely": "Likely the update",
    "clear": "A clear change, cause unknown",
    "none": "No clear change",
    "no_data": "Not enough data to tell",
}
# With one of these, the cause isn't quite unknown; the first that applies is in the title.
NAMED_TITLES = {
    REVIEW_BOMB: "A clear change, with the marks of a review bomb",
    AWARDS_WEEK: "A clear change, most likely Steam Awards week",
    WHO_REVIEWED: "A clear change, mostly from who reviewed",
}
WHO_RULES = frozenset({"H4.composition_large", "H4.explained_by_price"})  # half the change or more

_AWARDS = "Steam Awards week fell in these days, and it lifts almost every game's reviews."
_BOMB_SIGNS = {
    NO_REASON: "that give no reason",
    "access_drm": "about access or DRM",
    "developer_trust": "about trust in the developer",
    "community": "about the community",
}
# The estimate's own reason for having no number, by how it starts.
_NO_ESTIMATE_WHY = {
    "window not complete": "the days after the update aren't over",
    "pre-period": "the game had too few days of reviews before the update",
    "too few reviews": "the game gets too few reviews a day",
    "no reviews": "no reviews came after the update",
    "the Steam Awards week covers": "Steam Awards week covers most of the days after the update",
    "too little quiet history": "the game has too few quiet weeks to check it against",
}


class OtherEvent(BaseModel):
    """Free days, a new price or going free to play, with Steam's id of the post that says it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EventKind
    first: date
    last: date | None
    gid: str


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = VERDICT_VERSION
    level: Level
    title: str
    lede: str
    before: int | None  # the share of positive reviews, in whole percent
    after: int | None
    reasons: list[str]  # why this level
    held_back: list[str]  # why not a surer one, or what still can't be ruled out
    also: list[str]  # what else was going on
    doubts: list[str]  # codes: everything that isn't as it should be for "established"
    named: list[str]  # codes: the other causes the report names
    events: list[OtherEvent] = []  # those named; none in a report from before v2


def _day(day: date) -> str:
    return f"{day.day} {day:%B} {day.year}"


def _points(value: float) -> str:
    whole = round(abs(value))
    return "1 point" if whole == 1 else f"{whole} points"


def _doubts(evidence: CoreEvidence, config: CausalConfig, change: Change, bomb: bool) -> list[str]:
    """What the update lacks, and what else went on that the estimate can't tell apart from it."""
    flags = frozenset() if evidence.estimate is None else evidence.estimate.flags
    found = {
        NO_BURST: "volume_spike" not in flags,
        SALE: bool("confounded" in flags or change.sale_days or change.discount_days),
        CLOSE_UPDATE: "close_update" in flags and not config.close_causal_ok,
        AFTER_AWARDS: "after_awards" in flags and not config.awards_causal_ok,
        AWARDS_WEEK: change.awards_days > 0,
        REVIEW_BOMB: bomb,
        NOT_MENTIONED: change.mentioned is not True,
    }
    happened = {e["kind"] for e in evidence.events}
    return [
        *(code for code, there in found.items() if there),
        *(kind.value for kind in EVENTS if kind in happened),
    ]


def _likely(doubts: Sequence[str]) -> bool:
    """Every doubt "likely the update" allows was measured at dates without an update (ADR-030).
    The others aren't among them: without a burst of reviews and with an awards day in the window
    the sign failed, and one more update just before, or free days or a new price, was never
    tested."""
    return not {NO_BURST, CLOSE_UPDATE, AWARDS_WEEK, *EVENT_CODES} & set(doubts)


def _named(
    evidence: CoreEvidence,
    hypotheses: Sequence[HypothesisResult],
    change: Change,
    bomb: bool,
    beside: bool,
) -> list[str]:
    """`beside`: an update was asked about and our own data don't speak against it, so an event is
    named with it, in the title. Otherwise it is only told, after who reviewed."""
    rules = {h.code: h.rule for h in hypotheses}
    near = evidence.near_start
    points = change.points or 0
    happened = {e["kind"] for e in evidence.events}
    events = {kind.value: kind in happened for kind in EVENTS}
    who = {WHO_REVIEWED: rules["H4"] in WHO_RULES}
    found = {
        REVIEW_BOMB: bomb and points < 0,
        AWARDS_WEEK: change.awards_days > 0 and points > 0,
        **(events | who if beside else who | events),
        SALE: bool(
            near["sale_days"] or near["discount_days"] or change.sale_days or change.discount_days
        ),
    }
    return [code for code, there in found.items() if there]


def _event(evidence: CoreEvidence, code: str) -> OtherEvent:
    """The first of its kind around the update."""
    return next(OtherEvent(**e) for e in evidence.events if e["kind"] == code)


def _event_title(event: OtherEvent, start: date) -> str:
    if event.kind is EventKind.FREE_TO_PLAY:
        return "A clear change: the update, or the game going free to play"
    what = "new price" if event.kind is EventKind.NEW_PRICE else "free days"
    if event.kind is EventKind.FREE_DAYS and event.last is not None:
        length = (event.last - event.first).days + 1
        weekdays = {(event.first + timedelta(days=k)).weekday() for k in range(length)}
        if length <= WEEKEND_DAYS and {5, 6} <= weekdays:
            what = "free weekend"
    when = "with" if event.first <= start + timedelta(days=NEAR_START_DAYS) else "after"
    return f"A clear change: the update, or the {what} that came {when} it"


def _event_line(event: OtherEvent, *, apart: bool) -> str:
    """`apart`: say that the update's part can't be told from it."""
    first, last = event.first, event.last
    who = "players"
    if event.kind is EventKind.NEW_PRICE:
        line, who = f"The game has had a new price since {_day(first)}.", "buyers"
    elif event.kind is EventKind.FREE_TO_PLAY:
        line = f"The game went free to play on {_day(first)}."
    elif last is None:
        line = f"The game was free to play for a few days from {_day(first)}."
    elif (first.year, first.month) == (last.year, last.month):
        line = f"The game was free to play from {first.day} to {_day(last)}."
    elif first.year == last.year:
        line = f"The game was free to play from {first.day} {first:%B} to {_day(last)}."
    else:
        line = f"The game was free to play from {_day(first)} to {_day(last)}."
    line += f" That can bring in other {who}"
    return f"{line}, and we can't tell the two apart." if apart else f"{line}."


def _lede(level: Level, change: Change, scope: Scope) -> str:
    first, last = scope.window
    from_update = scope.bundle_id is not None and (scope.patch is None or scope.patch.day == first)
    days = (
        f"in the {days_in(scope.window)} days from the update of {_day(first)}"
        if from_update
        else f"between {_day(first)} and {_day(last)}"
    )
    before, after = change.before, change.after
    if after is None:
        return f"No reviews came {days}."
    if before is None:
        return f"{after}% of reviews were positive {days}, with none before them to compare."
    if from_update:
        if before == after:
            line = f"Positive reviews stayed at {after}% {days}."
        else:
            moved = "went" if level not in CLEAR_LEVELS else "rose" if after > before else "fell"
            line = f"Positive reviews {moved} from {before}% to {after}% {days}."
    else:
        line = f"{after}% of reviews were positive {days}, against {before}% in the days before."
    if level == "clear" and from_update:
        line += " We can't say the update did it."
    return line


def _swing(evidence: CoreEvidence) -> tuple[float | None, str]:
    """How far the game's share moves by itself, and in which weeks that was measured."""
    split = evidence.decomposition
    low, high = split["intervals"]["total"]
    quiet = split.get("compared_with", {}).get("quiet", False)
    weeks = "in weeks without an update" if quiet else "in its other weeks"
    if low is None or high is None:
        return None, weeks
    return max(split["total"] - low, high - split["total"]), weeks


def _effect_line(evidence: CoreEvidence) -> str:
    row = evidence.estimate
    if row is None or row.effect is None or row.lo90 is None or row.hi90 is None:
        raise ValueError("no estimate to state")
    side = "higher" if row.effect > 0 else "lower"
    low, high = sorted((abs(row.lo90), abs(row.hi90)))
    return (
        f"The share was {_points(row.effect)} {side} than we'd expect without the update "
        f"(from {round(low) or 'under 1'} to {round(high)})."
    )


def _reasons(level: Level, evidence: CoreEvidence, change: Change) -> list[str]:
    if level == "no_data":
        if change.after is None:
            return ["There is nothing to compare."]
        if change.before is None:
            return ["There are no reviews from the days before."]
        weeks = evidence.decomposition.get("compared_with", {}).get("weeks", 0)
        return [
            f"We need {MIN_PLACEBOS} past weeks to learn what is normal for a game, "
            f"and it has {weeks}."
        ]
    points = change.points or 0
    if not change.large:
        if points == 0:
            return [f"The share didn't move. We call a change clear from {CLEAR_PTS} points."]
        return [f"The share moved by {_points(points)}. We call a change clear from {CLEAR_PTS}."]
    swing, weeks = _swing(evidence)
    if level == "none":
        return [
            f"A move of {_points(points)} isn't unusual for this game: its share can swing by "
            f"{_points(swing or 0)} {weeks}."
        ]
    lines = [f"That is more than this game moves by itself {weeks}."]
    if level in ("established", "likely"):
        lines.append(_effect_line(evidence))
        lines.append("Reviews came in a burst too. Both together are rare without an update.")
    if level == "established":
        side, words = _mention_words(evidence)
        lines.append(
            f"{words['window']} of {side} reviews mention an update, against "
            f"{words['baseline']} before."
        )
        lines.append("No sale or Steam Awards week ran on those days.")
    return lines


def _mention_words(evidence: CoreEvidence) -> tuple[str, dict[str, str]]:
    found = mention_side(evidence)
    if found is None or not enough_to_check(found[1]):
        raise ValueError("no count of mentions to state")
    side, counts = found
    return side, {period: f"{round(counts[f'{period}_share'])}%" for period in PERIODS}


def _silence(evidence: CoreEvidence) -> str:
    """Why the reviews themselves don't settle it."""
    found = mention_side(evidence)
    if found is None:
        return "We haven't counted yet how many of these reviews mention an update."
    side, counts = found
    if not enough_to_check(counts):
        return f"There are too few {side} reviews to check whether they mention the update."
    _, words = _mention_words(evidence)
    share, before = words["window"], words["baseline"]
    if counts["change"] <= 0 or share == before:
        return (
            f"{side.capitalize()} reviews don't mention an update more than before: "
            f"{share}, against {before}."
        )
    return (
        f"More {side} reviews mention an update than before, but not enough to be sure: "
        f"{share}, against {before}."
    )


def _why_no_effect(evidence: CoreEvidence, scope: Scope, failed: str) -> str:
    row = evidence.estimate
    if scope.bundle_id is None:
        return "No update was named in the question, so we tested none."
    if failed == gate.NO_ESTIMATE:
        known = "" if row is None or row.reason is None else row.reason
        why = next((w for start, w in _NO_ESTIMATE_WHY.items() if known.startswith(start)), None)
        return "We couldn't estimate the update's part" + (f": {why}." if why else ".")
    if row is None or row.effect is None or row.lo90 is None or row.hi90 is None:
        raise ValueError(f"{failed} is about an estimate, and there is none")
    if failed == gate.RANGE_INCLUDES_ZERO:
        return (
            "Our estimate isn't sure the update did anything: its part is between "
            f"{_side(row.lo90)} and {_side(row.hi90)}."
        )
    if failed == gate.OPPOSITE:
        return f"Our estimate points the other way: the update's part is {_side(row.effect)}."
    if failed == gate.OTHER_START and evidence.start is not None:
        start = evidence.start
        when = f"{start.offset} days after the update" if start.offset > 0 else "before the update"
        return (
            f"The change started around {_day(start.day)}, {when}, "
            "so the update doesn't explain it."
        )
    if failed == gate.PLACEBO_FAILED:
        return "We compared with similar games, and that comparison failed its own check."
    if failed == gate.OTHER_DAYS:
        return (
            f"Our estimate covers the {row.horizon} days from the update, not the days asked about."
        )
    return "Our estimate comes from an earlier or untested method."


def _side(value: float) -> str:
    whole = round(abs(value))
    return "0" if whole == 0 else f"{_points(value)} {'up' if value > 0 else 'down'}"


def _sale_words(evidence: CoreEvidence, change: Change) -> str:
    near = evidence.near_start
    if near["sale_days"] or change.sale_days:
        return "A Steam sale was running"
    if near["discount_days"] or change.discount_days:
        return "The game was on discount"
    return "A sale or discount was running"


def _bomb_sign(evidence: CoreEvidence) -> str:
    """The review-bomb sign that rose the most, of those past the line."""

    def rise(signal: str) -> tuple[float, float]:
        side = signal_side(evidence.aspects, signal)
        return side["lo90"] or 0.0, side["change"] or 0.0

    signal = max(H3_SIGNALS, key=rise)
    if rise(signal)[0] < H3_RISE_PTS:
        raise ValueError("no sign of a review bomb to state")
    return f"egative reviews {_BOMB_SIGNS[signal]} rose by {_points(rise(signal)[1])}"


def _doubt_lines(doubts: Sequence[str], evidence: CoreEvidence, change: Change) -> list[str]:
    """One sentence each, an event first: it is what took the credit away. The awards week is told
    once, and "the two apart" only of an event that is the update's one rival."""
    told = [c for c in doubts if c != AFTER_AWARDS or AWARDS_WEEK not in doubts]
    told.sort(key=lambda code: code not in EVENT_CODES)
    apart = not {REVIEW_BOMB, AWARDS_WEEK} & set(doubts)
    return [
        _event_line(_event(evidence, code), apart=apart)
        if code in EVENT_CODES
        else _doubt_line(code, evidence, change)
        for code in told
    ]


def _doubt_line(code: str, evidence: CoreEvidence, change: Change) -> str:
    if code == NO_BURST:
        return (
            "Our estimate points to the update, but no burst of reviews came with it, and such "
            "moves happen without an update too."
        )
    if code == REVIEW_BOMB:
        if (change.points or 0) < 0:
            return "Our estimate can't separate the update from the review bomb."
        return f"N{_bomb_sign(evidence)}, so something else may be going on."
    if code == SALE:
        return f"{_sale_words(evidence, change)}. That rarely moves the share."
    if code == CLOSE_UPDATE:
        return "Another update came out less than two weeks before."
    if code == AFTER_AWARDS:
        return "Steam Awards week was less than four weeks before, which weakens our estimate."
    if code == AWARDS_WEEK:
        return _AWARDS
    if code == NOT_MENTIONED:
        return _silence(evidence)
    raise ValueError(f"no sentence for the doubt {code}")


def _also_line(code: str, evidence: CoreEvidence, change: Change) -> str:
    if code == REVIEW_BOMB:
        return f"It has the marks of a review bomb: n{_bomb_sign(evidence)}."
    if code == AWARDS_WEEK:
        return _AWARDS
    if code == WHO_REVIEWED:
        return "At least half of the change comes from another mix of new and long-time players."
    if code in EVENT_CODES:
        return _event_line(_event(evidence, code), apart=False)
    return f"{_sale_words(evidence, change)}. That rarely moves the share."


def decide_verdict(
    evidence: CoreEvidence,
    hypotheses: Sequence[HypothesisResult],
    config: CausalConfig,
    scope: Scope,
) -> Verdict:
    """The verdict on the scope's days, from the core evidence and the rules' results alone."""
    change = change_in(evidence)
    row = evidence.estimate
    bomb = is_supported(hypotheses, "H3")
    failed = no_effect(row, config, change)
    doubts = _doubts(evidence, config, change, bomb)

    level: Level
    if change.points is None or (change.large and change.confirmed is None):
        level = "no_data"
    elif not change.clear:
        level = "none"
    elif failed is None and not doubts:
        level = "established"
    elif failed is None and _likely(doubts):
        level = "likely"
    else:
        level = "clear"

    held_back: list[str] = []
    named: list[str] = []
    beside = scope.bundle_id is not None and failed not in (gate.OPPOSITE, gate.OTHER_START)
    # Without a burst the rest of the doubts change nothing; what else ran is still named below.
    stated = [NO_BURST] if NO_BURST in doubts else doubts
    if level != "none" and change.points is not None:
        named = _named(evidence, hypotheses, change, bomb, beside)
    if level in CLEAR_LEVELS:
        if failed is not None:
            held_back.append(_why_no_effect(evidence, scope, failed))
        else:
            held_back += _doubt_lines(stated, evidence, change)
    flags = frozenset() if row is None else row.flags
    if level == "established":
        held_back.append("Other news of those days could have played a part.")
    if level == "established" and "close_update" in flags:
        held_back.append("Another update came out less than two weeks before.")
    if level in ("established", "likely") and "discounts_unknown" in flags and SALE not in doubts:
        held_back.append("We have no price records for those days, so a discount is possible.")
    in_held_back = set(stated) if failed is None and level in CLEAR_LEVELS else set()
    also = [
        _also_line(code, evidence, change)
        for code in named
        if code == REVIEW_BOMB or code not in in_held_back
    ]
    title = TITLES[level]
    if level == "clear":
        titles = dict(NAMED_TITLES)
        if beside:
            events = [_event(evidence, c) for c in named if c in EVENT_CODES]
            titles |= {e.kind.value: _event_title(e, scope.start) for e in events}
        title = next((titles[c] for c in named if c in titles), title)
    return Verdict(
        level=level,
        title=title,
        lede=_lede(level, change, scope),
        before=change.before,
        after=change.after,
        reasons=_reasons(level, evidence, change),
        held_back=held_back,
        also=also,
        doubts=[*([failed] if failed is not None else []), *doubts],
        named=named,
        events=[OtherEvent(**e) for e in evidence.events if e["kind"] in named],
    )


def verdict_text(verdict: Verdict) -> str:
    """The verdict in one paragraph, as a stored report's summary."""
    return " ".join([verdict.lede, *verdict.reasons, *verdict.held_back, *verdict.also])
