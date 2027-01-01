"""The verdict: what a report opens with. What changed, since when, and what came out around then.

It names no cause. The rules that did (ADR-030) failed on 30 games they had never seen
(reports/evals/new-games.md), so a report says what can be counted and leaves the why to the reader.

Three levels, checked in this order, plus a missing answer:
- `none`, no clear change: under CLEAR_PTS points on the whole percentages shown, or no more than
  the game does in its quiet weeks (ADR-029);
- `back`: a clear change that brings the share back to the game's usual level (agent/level.py);
- `clear`: any other clear change;
- `no_data`: too few reviews or past weeks to tell.

A clear change comes with the days it can have started on, what came out close to them with how
often that happens anyway, and the complaints that moved with it. The sentences are fixed: no model
writes or changes one, so the site, the stored reports and Ask can't disagree. A change to a line or
a sentence needs a new VERDICT_VERSION, which makes every stored report due again.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from math import sqrt
from typing import Literal

from pydantic import BaseModel, ConfigDict

from patchpulse.agent.around import (
    AWARDS,
    CONTENT,
    DISCOUNT,
    HOTFIX,
    SALE,
    UPDATE,
    YEAR_DAYS,
)
from patchpulse.agent.evidence import Scope, days_in
from patchpulse.agent.gate import CLEAR_PTS, Change
from patchpulse.agent.level import AWAY_PTS
from patchpulse.agent.rules import (
    H3_RISE_PTS,
    H3_SIGNALS,
    CoreEvidence,
    HypothesisResult,
    change_in,
    dated_start,
    enough_to_check,
    is_supported,
    mention_side,
    signal_side,
)
from patchpulse.agent.timing import EXTRA_VARIANCE
from patchpulse.causal.placebos import MIN_PLACEBOS
from patchpulse.ingest.events import EventKind
from patchpulse.labeling.taxonomy import ASPECT_NAMES, NO_REASON

VERDICT_VERSION = "v3"

Level = Literal["clear", "back", "none", "no_data"]
CLEAR_LEVELS = frozenset({"clear", "back"})
TITLES: dict[Level, str] = {
    "back": "Back to its usual level",
    "none": "No clear change",
    "no_data": "Not enough data to tell",
}  # a clear change's title is the change itself

LIMIT = (
    "We don't name a cause: our rule for that wasn't reliable enough on 30 games it had never seen."
)

# The complaints that moved with the share, per 100 reviews. Measured on 71 clear changes at real
# updates and 6,343 quiet weeks (26 December 2026): a line shows for 49 and for 60 of them (0.9%).
COMPLAINT_PTS = 3.0
COMPLAINT_Z = 1.645  # a 90% range, with the variance `EXTRA_VARIANCE` times the sampling one
MIN_COMPLAINT_REVIEWS = 100  # before and after
MAX_COMPLAINTS = 3
# Not complaints to show: `enjoyment` says the game is bad, not what is; and the topic model gets
# access_drm wrong too often (F1 0.46; the others are all over 0.5).
NOT_SHOWN = frozenset({"enjoyment", "access_drm"})

DAY_WIDTH = 3  # days a start can fall on and still be "around" one day
MAX_AROUND = 5
RARE_PCT = 10  # periods with something like it, of 100, under which we call it rare
# Which ones a full list keeps.
IMPORTANCE = (
    UPDATE,
    CONTENT,
    EventKind.FREE_TO_PLAY.value,
    EventKind.FREE_DAYS.value,
    EventKind.NEW_PRICE.value,
    AWARDS,
    SALE,
    DISCOUNT,
    HOTFIX,
)

# Codes of what else marks a change, for the evals.
AWARDS_WEEK = "awards_week"
REVIEW_BOMB = "review_bomb"
WHO_REVIEWED = "who_reviewed"
WHO_RULES = frozenset({"H4.composition_large", "H4.explained_by_price"})  # half the change or more

_BOMB_SIGNS = {
    NO_REASON: "that give no reason",
    "access_drm": "about access or DRM",
    "developer_trust": "about trust in the developer",
    "community": "about the community",
}


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Around(_Model):
    """Something that came out or changed on a day."""

    kind: str  # agent/around.py's kinds
    day: date
    ends: bool = False  # an awards week that ends that day
    last: date | None = None
    title: str | None = None  # a release's post
    gid: str | None = None  # Steam's id of the post that tells of it
    percent: int | None = None  # a discount's


class Complaint(_Model):
    """A topic of complaint, per 100 reviews."""

    aspect: str
    before: float
    after: float


class Verdict(_Model):
    version: str = VERDICT_VERSION
    level: Level
    title: str
    lede: str
    before: int | None  # the share of positive reviews, in whole percent
    after: int | None
    usual: int | None  # the game's usual level, in whole percent
    reasons: list[str]  # why this level
    started: str | None = None  # since when; None without a clear change
    start_first: date | None = None  # the days it can have started on; None when we can't tell
    start_last: date | None = None
    around: list[Around] = []
    around_more: int = 0  # further ones, not listed
    around_note: str | None = None
    complaints: list[Complaint] = []
    complaints_note: str | None = None  # why there are none
    also: list[str] = []
    marks: list[str] = []  # codes: what else marks the change
    limit: str | None = None


def fell(verdict: Verdict) -> bool:
    """Whether the verdict is a clear fall in the share of positive reviews."""
    return (
        verdict.level in CLEAR_LEVELS
        and verdict.before is not None
        and verdict.after is not None
        and verdict.after < verdict.before
    )


def _day(day: date) -> str:
    return f"{day.day} {day:%B} {day.year}"


def _days(first: date, last: date) -> str:
    """Two days, without repeating their month or year."""
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day} and {_day(last)}"
    start = f"{first.day} {first:%B}" if first.year == last.year else _day(first)
    return f"{start} and {_day(last)}"


def _points(value: float) -> str:
    whole = round(abs(value))
    return "1 point" if whole == 1 else f"{whole} points"


def _moved(change: Change) -> str:
    fell = (change.points or 0) < 0
    return f"{'fell' if fell else 'rose'} from {change.before}% to {change.after}%"


def _level(change: Change, usual: int | None) -> Level:
    if change.points is None or (change.large and change.confirmed is None):
        return "no_data"
    if not change.clear:
        return "none"
    if change.before is None or change.after is None or usual is None:
        return "clear"
    was_away = abs(change.before - usual) >= AWAY_PTS
    return "back" if was_away and abs(change.after - usual) < AWAY_PTS else "clear"


def _lede(level: Level, change: Change, scope: Scope) -> str:
    first, last = scope.window
    from_update = scope.bundle_id is not None and (scope.patch is None or scope.patch.day == first)
    days = (
        f"in the {days_in(scope.window)} days from the update of {_day(first)}"
        if from_update
        else f"between {_days(first, last)}"
    )
    if change.after is None:
        return f"No reviews came {days}."
    if change.before is None:
        return f"{change.after}% of reviews were positive {days}, with none before to compare."
    if level in CLEAR_LEVELS:
        return f"Positive reviews {_moved(change)} {days}."
    if change.before == change.after:
        return f"Positive reviews stayed at {change.after}% {days}."
    return f"Positive reviews went from {change.before}% to {change.after}% {days}."


def _swing(evidence: CoreEvidence) -> tuple[float | None, str]:
    """How far the game's share moves by itself, and in which weeks that was measured."""
    split = evidence.decomposition
    low, high = split["intervals"]["total"]
    quiet = split.get("compared_with", {}).get("quiet", False)
    weeks = "in weeks without an update" if quiet else "in its other weeks"
    if low is None or high is None:
        return None, weeks
    return max(split["total"] - low, high - split["total"]), weeks


def _usual_line(level: Level, change: Change, usual: int) -> str:
    before, after = change.before or 0, change.after or 0
    if level == "back":
        side = "below" if before < usual else "above"
        return (
            f"Its usual level is {usual}%, and the days before were "
            f"{_points(before - usual)} {side} it."
        )
    if abs(after - usual) < AWAY_PTS:
        return f"It is now close to its usual {usual}%."
    side = "below" if after < usual else "above"
    return f"Its usual level is {usual}%, so it is now {_points(after - usual)} {side} that."


def _reasons(level: Level, evidence: CoreEvidence, change: Change, usual: int | None) -> list[str]:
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
    lines = [f"This game rarely moves that much by itself {weeks}."]
    if usual is not None:
        lines.append(_usual_line(level, change, usual))
    return lines


def _started(evidence: CoreEvidence, scope: Scope) -> str:
    start = dated_start(evidence)
    if start is None:
        return "We can't tell which day it started."
    if start.width > DAY_WIDTH:
        return f"It started between {_days(start.first, start.last)}."
    line = f"It started {'on' if start.width == 1 else 'around'} {_day(start.day)}"
    if scope.bundle_id is None or scope.patch is None:
        return f"{line}."
    late = (start.day - scope.patch.day).days
    if start.first <= scope.patch.day <= start.last or late == 0:
        return f"{line}, the day of the update." if start.width == 1 else f"{line}."
    side = "after" if late > 0 else "before"
    return f"{line}, {abs(late)} {'day' if abs(late) == 1 else 'days'} {side} the update."


def _around(evidence: CoreEvidence) -> tuple[list[Around], int, str | None]:
    """What came out, how many more there are, and what being on the list is worth."""
    found = evidence.around
    if found is None or "error" in found:
        return [], 0, None
    items = [Around(**item) for item in found["items"]]
    kept = sorted(items, key=lambda i: (IMPORTANCE.index(i.kind), i.day))[:MAX_AROUND]
    shown = [i for i in items if i in kept]
    more = len(items) - len(shown)
    if dated_start(evidence) is None:
        return shown, more, None
    if not items:
        note = (
            "We follow updates, new content, sales, free days, new prices and Steam Awards week. "
            "None came close to it."
        )
        return [], 0, note
    first, last = (date.fromisoformat(d) for d in found["window"])
    often, history = found["often_pct"], found["often_days"]
    if often is None:
        return shown, more, "Being close to a change doesn't make something its cause."
    span = "year" if history >= YEAR_DAYS else f"{history // 30} months"
    periods = f"{(last - first).days + 1}-day periods"
    if often < RARE_PCT:
        return (
            shown,
            more,
            (
                f"That is rare for this game: {round(often) or 'under 1'}% of the {periods} in the "
                f"{span} before had something like it. Still, being close doesn't prove anything."
            ),
        )
    return (
        shown,
        more,
        (
            f"In the {span} before, {round(often)}% of all {periods} had something like it too, so "
            "being close doesn't make it the cause."
        ),
    )


def complaint_rate(share: float, asked: int, positives: int, reviews: int) -> tuple[float, float]:
    """A complaint made in `share` of the `asked` negative reviews, per 100 reviews of all kinds,
    and the variance of that share of all reviews."""
    negative = 1 - positives / reviews
    variance = negative**2 * share * (1 - share) / asked if asked else 0.0
    return 100 * share * negative, variance + share**2 * negative * (1 - negative) / reviews


def stands_out(moved: float, variance: float) -> bool:
    """Whether a complaint that moved by `moved` per 100 reviews did so clearly."""
    return moved >= COMPLAINT_PTS and moved >= 100 * COMPLAINT_Z * sqrt(EXTRA_VARIANCE * variance)


def _complaints(evidence: CoreEvidence, change: Change) -> tuple[list[Complaint], str | None]:
    """The topics whose complaints moved the way the share did: more of them in a fall, fewer in a
    rise."""
    periods = {"baseline": evidence.baseline, "window": evidence.window}
    if min(p["reviews"] for p in periods.values()) < MIN_COMPLAINT_REVIEWS:
        return [], "There are too few reviews to compare what they complain about."
    if "error" in evidence.aspects:
        return [], "We can't compare what they complain about tonight."
    fell = (change.points or 0) < 0
    found: list[tuple[float, Complaint]] = []
    for aspect, sides in evidence.aspects["aspects"].items():
        side = sides["negative"]
        rates, variance = {}, 0.0
        for name, period in periods.items():
            scored, reviews = side[f"{name}_scored"], period["reviews"]
            if aspect in NOT_SHOWN or scored == 0:
                break
            topic = side[f"{name}_mentions"] / scored
            rates[name], added = complaint_rate(topic, scored, period["positives"], reviews)
            variance += added
        else:
            moved = (rates["window"] - rates["baseline"]) * (1 if fell else -1)
            if stands_out(moved, variance):
                before, after = round(rates["baseline"], 1), round(rates["window"], 1)
                found.append((moved, Complaint(aspect=aspect, before=before, after=after)))
    if not found:
        return [], f"No single complaint {'grew' if fell else 'shrank'} enough to stand out."
    return [c for _, c in sorted(found, key=lambda f: (-f[0], f[1].aspect))[:MAX_COMPLAINTS]], None


def _mentions(evidence: CoreEvidence) -> str | None:
    found = mention_side(evidence)
    if found is None or not enough_to_check(found[1]):
        return None
    side, counts = found
    return (
        f"{round(counts['window_share'])}% of {side} reviews mention an update, against "
        f"{round(counts['baseline_share'])}% before."
    )


def _bomb_line(evidence: CoreEvidence) -> str:
    """The review-bomb sign that rose the most, of those past the line."""

    def rise(signal: str) -> tuple[float, float]:
        side = signal_side(evidence.aspects, signal)
        return side["lo90"] or 0.0, side["change"] or 0.0

    signal = max(H3_SIGNALS, key=rise)
    if rise(signal)[0] < H3_RISE_PTS:
        raise ValueError("no sign of a review bomb to state")
    return (
        f"It has the marks of a review bomb: negative reviews {_BOMB_SIGNS[signal]} rose by "
        f"{_points(rise(signal)[1])}."
    )


def _marks(
    evidence: CoreEvidence, hypotheses: Sequence[HypothesisResult], change: Change
) -> dict[str, str]:
    """What else marks the change, each with its sentence."""
    rules = {h.code: h.rule for h in hypotheses}
    found = {}
    if is_supported(hypotheses, "H3") and (change.points or 0) < 0:
        found[REVIEW_BOMB] = _bomb_line(evidence)
    if change.awards_days:
        found[AWARDS_WEEK] = (
            "Steam Awards week fell in these days, when almost every game's share rises."
        )
    if rules["H4"] in WHO_RULES:
        found[WHO_REVIEWED] = (
            "At least half of the change is another mix of new and long-time players."
        )
    return found


def decide_verdict(
    evidence: CoreEvidence, hypotheses: Sequence[HypothesisResult], scope: Scope
) -> Verdict:
    """The verdict on the scope's days, from the core evidence and the rules' results alone."""
    change = change_in(evidence)
    usual = None if evidence.usual is None else evidence.usual["level"]
    level = _level(change, usual)
    told = Verdict(
        level=level,
        title=f"Positive reviews {_moved(change)}" if level == "clear" else TITLES[level],
        lede=_lede(level, change, scope),
        before=change.before,
        after=change.after,
        usual=usual,
        reasons=_reasons(level, evidence, change, usual),
    )
    if level not in CLEAR_LEVELS:
        return told
    start = dated_start(evidence)
    around, more, around_note = _around(evidence)
    complaints, complaints_note = _complaints(evidence, change)
    mentions, marks = _mentions(evidence), _marks(evidence, hypotheses, change)
    return told.model_copy(
        update={
            "started": _started(evidence, scope),
            "start_first": None if start is None else start.first,
            "start_last": None if start is None else start.last,
            "around": around,
            "around_more": more,
            "around_note": around_note,
            "complaints": complaints,
            "complaints_note": complaints_note,
            "also": [*([mentions] if mentions else []), *marks.values()],
            "marks": list(marks),
            "limit": LIMIT,
        }
    )


_KINDS = {
    UPDATE: "an update",
    HOTFIX: "a hotfix",
    CONTENT: "new content",
    SALE: "a Steam sale",
    EventKind.FREE_DAYS.value: "free days",
    EventKind.FREE_TO_PLAY.value: "the game going free to play",
    EventKind.NEW_PRICE.value: "a new price",
}


def _kind_words(item: Around) -> str:
    if item.kind == DISCOUNT:
        words = f"a {item.percent}% discount"
    elif item.kind == AWARDS:
        words = f"the {'end' if item.ends else 'start'} of Steam Awards week"
    elif item.kind == SALE and item.percent:
        words = f"a Steam sale ({item.percent}% off)"
    else:
        words = _KINDS[item.kind]
    return f"{words} on {item.day.day} {item.day:%B}"


def verdict_text(verdict: Verdict) -> str:
    """The verdict in one paragraph, as a stored report's summary. A release's title is left out:
    it is the studio's text."""
    parts = [verdict.lede, *verdict.reasons]
    if verdict.started:
        parts.append(verdict.started)
    if verdict.around:
        close = "Close to it" if verdict.start_first else "In these days"
        parts.append(f"{close}: {', '.join(_kind_words(i) for i in verdict.around)}.")
    if verdict.around_note:
        parts.append(verdict.around_note)
    if verdict.complaints:
        moves = ", ".join(
            f"{ASPECT_NAMES[c.aspect].lower()} from {c.before:g} to {c.after:g}"
            for c in verdict.complaints
        )
        parts.append(f"Complaints per 100 reviews: {moves}.")
    if verdict.complaints_note:
        parts.append(verdict.complaints_note)
    return " ".join([*parts, *verdict.also, *([verdict.limit] if verdict.limit else [])])
