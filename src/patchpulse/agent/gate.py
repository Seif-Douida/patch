"""The causal gate (design D7, V4; Seif's option C, 25 Oct 2026): when an estimate may be stated
as the patch's effect.

Nothing passes while no report may name a cause (`causes_off`; `names_causes` in
config/causal.yaml, off since the rules failed on 30 games they had never seen). When one may, all
must hold, checked in this order; `blocked_by` names the first that fails:
1. an estimate with a 90% range (`no_estimate`);
2. the range excludes 0; a range touching 0 includes it (`range_includes_zero`);
3. the method's placebo check: synthetic control's placebo p-value at most PLACEBO_P; interrupted
   time series' range is calibrated on the game's own past, which is its check (`placebo_failed`);
4. the benchmark validated it: `validated` in config/causal.yaml, and the estimate is of what the
   benchmark measured, the positive share of all reviews, by the version it measured: after a
   change of method some stored estimates stay the old one's for a few nights (`not_validated`);
5. no Steam sale or game discount within 3 days of the bundle's start (`confounded`);
6. for the estimate alone, a volume spike only when the benchmark's spike verdict allows it
   (`volume_spike`). Beside a change (below) it's the other way round: without a burst of reviews
   the estimate is as common at dates without an update (`no_burst`; ADR-030);
7. another update 1 to 13 days before only when the benchmark's verdict on such dates allows it
   (`close_update`; ADR-007 amendment 2);
8. a Steam Awards week in the 28 days before only when the benchmark's verdict on such dates
   allows it (`after_awards`; ADR-007 amendment 3);
9. no supported review bomb (H3) in the window: the estimate can't tell it apart from the patch
   (`review_bomb`; Seif, 3 Nov 2026, after Cities: Skylines II's 1.6.2f1 report).
Given what the page shows of the change itself (`Change`, ADR-030), eight more must hold, checked
between 4 and 5 except the last three: two after 8 and one after 9:
- the estimate covers the days shown (`other_days`);
- the share moved by CLEAR_PTS or more, on the whole percentages shown (`small_change`): at dates
  without an update, every estimate that passed 1 to 9 was a smaller change than that;
- the move is outside what the game does in its quiet weeks (`not_confirmed`; ADR-029);
- the estimate points the same way (`opposite_direction`);
- the change could have started with the update (`other_start`; `agent/timing.py`);
- no sale, discount or Steam Awards day in the window (`busy_window`);
- no free days, new price or going free to play beside the update (`other_event`): other players
  come with them, and nothing measured tells the two apart;
- the reviews mention an update much more than before (`not_mentioned`; `agent/rules.py`).
An estimate allowed by itself on a spike window carries SPIKE_CAVEAT, one soon after another update
CLOSE_CAVEAT, one after a Steam Awards week AWARDS_CAVEAT, and one from before discounts were
tracked DISCOUNTS_NOTE.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

from patchpulse.causal.config import CausalConfig
from patchpulse.causal.its import POSITIVE_SHARE
from patchpulse.causal.store import StoredEstimate

PLACEBO_P = 0.10  # spec §9.2: the placebo-in-space test at the 10% level
VALIDATED_SAMPLE = "all"  # the benchmark's trials: the positive share of all reviews
CLEAR_PTS = 5  # a clear change, on the whole percentages a page shows (as the games list)

CAUSES_OFF = "causes_off"
NO_ESTIMATE = "no_estimate"
RANGE_INCLUDES_ZERO = "range_includes_zero"
PLACEBO_FAILED = "placebo_failed"
NOT_VALIDATED = "not_validated"
CONFOUNDED = "confounded"
VOLUME_SPIKE = "volume_spike"
NO_BURST = "no_burst"
CLOSE_UPDATE = "close_update"
AFTER_AWARDS = "after_awards"
REVIEW_BOMB = "review_bomb"
OTHER_DAYS = "other_days"
SMALL_CHANGE = "small_change"
NOT_CONFIRMED = "not_confirmed"
OPPOSITE = "opposite_direction"
OTHER_START = "other_start"
BUSY_WINDOW = "busy_window"
OTHER_EVENT = "other_event"
NOT_MENTIONED = "not_mentioned"
BLOCKERS = (
    CAUSES_OFF,
    NO_ESTIMATE,
    RANGE_INCLUDES_ZERO,
    PLACEBO_FAILED,
    NOT_VALIDATED,
    OTHER_DAYS,
    SMALL_CHANGE,
    NOT_CONFIRMED,
    OPPOSITE,
    OTHER_START,
    CONFOUNDED,
    VOLUME_SPIKE,
    NO_BURST,
    CLOSE_UPDATE,
    AFTER_AWARDS,
    BUSY_WINDOW,
    OTHER_EVENT,
    REVIEW_BOMB,
    NOT_MENTIONED,
)

SPIKE_CAVEAT = (
    "Reviews came in a burst during this window; on such windows the method raised false alarms "
    "at most 10% of the time in its benchmark."
)
CLOSE_CAVEAT = (
    "Another update came out less than 14 days before; on such dates the method raised false "
    "alarms at most 10% of the time in its benchmark."
)
AWARDS_CAVEAT = (
    "The Steam Awards week, which lifts almost every game's reviews, fell in the 28 days before "
    "and isn't counted; on such dates the method raised false alarms at most 10% of the time in "
    "its benchmark."
)
DISCOUNTS_NOTE = (
    "The game's discounts weren't tracked at the time, so a price change can't be ruled out."
)


@dataclass(frozen=True)
class Gate:
    allowed: bool
    caveat: str | None
    blocked_by: str | None


def _whole(share: float | None) -> int | None:
    """A share as the pages print it: a whole percentage, a half rounded up."""
    return None if share is None else floor(share + 0.5)


@dataclass(frozen=True)
class Change:
    """The change a page shows, and what else its days hold."""

    before: int | None  # whole percentages; None without reviews
    after: int | None
    confirmed: bool | None  # outside the game's own quiet weeks; None with too few to tell
    sale_days: int = 0
    discount_days: int = 0
    awards_days: int = 0
    same_days: bool = True  # the estimate covers exactly these days
    on_time: bool = True  # False: the data rule out a start with the update
    mentioned: bool | None = None  # the reviews mention an update much more than before
    other_event: bool = False  # free days, a new price or going free to play came beside it

    @classmethod
    def of(
        cls,
        before: float | None,
        after: float | None,
        confirmed: bool | None,
        *,
        sale_days: int = 0,
        discount_days: int = 0,
        awards_days: int = 0,
        same_days: bool = True,
        on_time: bool = True,
        mentioned: bool | None = None,
        other_event: bool = False,
    ) -> Change:
        return cls(
            _whole(before),
            _whole(after),
            confirmed,
            sale_days=sale_days,
            discount_days=discount_days,
            awards_days=awards_days,
            same_days=same_days,
            on_time=on_time,
            mentioned=mentioned,
            other_event=other_event,
        )

    @property
    def points(self) -> int | None:
        return None if self.before is None or self.after is None else self.after - self.before

    @property
    def large(self) -> bool:
        return self.points is not None and abs(self.points) >= CLEAR_PTS

    @property
    def clear(self) -> bool:
        return self.large and self.confirmed is True

    @property
    def busy(self) -> bool:
        return bool(self.sale_days or self.discount_days or self.awards_days)


def _estimate_blocker(row: StoredEstimate, config: CausalConfig) -> str | None:
    if not config.names_causes:
        return CAUSES_OFF
    if row.effect is None or row.lo90 is None or row.hi90 is None:
        return NO_ESTIMATE
    if row.lo90 <= 0 <= row.hi90:
        return RANGE_INCLUDES_ZERO
    if row.method == "synth" and (row.p_value is None or row.p_value > PLACEBO_P):
        return PLACEBO_FAILED
    measured = (POSITIVE_SHARE, VALIDATED_SAMPLE, config.effects_version)
    if not config.validated or (row.outcome, row.sample, row.version) != measured:
        return NOT_VALIDATED
    return None


def _change_blocker(row: StoredEstimate, change: Change) -> str | None:
    if not change.same_days:
        return OTHER_DAYS
    if not change.large:
        return SMALL_CHANGE
    if not change.clear:
        return NOT_CONFIRMED
    if (row.effect or 0.0) * (change.points or 0) < 0:
        return OPPOSITE
    return None if change.on_time else OTHER_START


def no_effect(row: StoredEstimate | None, config: CausalConfig, change: Change) -> str | None:
    """Why the estimate shows no effect behind the change, or None when it does: conditions 1 to 4
    and those on the change itself. What else ran on those days is another question."""
    if row is None:
        return NO_ESTIMATE
    return _estimate_blocker(row, config) or _change_blocker(row, change)


def _blocker(
    row: StoredEstimate, config: CausalConfig, review_bomb: bool, change: Change | None
) -> str | None:
    blocker = _estimate_blocker(row, config) if change is None else no_effect(row, config, change)
    if blocker is not None:
        return blocker
    if "confounded" in row.flags:
        return CONFOUNDED
    burst = "volume_spike" in row.flags
    if change is None and burst and not config.spike_causal_ok:
        return VOLUME_SPIKE
    if change is not None and not burst:
        return NO_BURST
    if "close_update" in row.flags and not config.close_causal_ok:
        return CLOSE_UPDATE
    if "after_awards" in row.flags and not config.awards_causal_ok:
        return AFTER_AWARDS
    if change is not None and change.busy:
        return BUSY_WINDOW
    if change is not None and change.other_event:
        return OTHER_EVENT
    if review_bomb:
        return REVIEW_BOMB
    if change is not None and change.mentioned is not True:
        return NOT_MENTIONED
    return None


def causal_gate(
    row: StoredEstimate,
    config: CausalConfig,
    *,
    review_bomb: bool = False,
    change: Change | None = None,
) -> Gate:
    """`review_bomb`: H3 (off-topic reviews or a review bomb) is supported for the window.
    `change`: what the page shows of the change; without it only the estimate is judged."""
    blocker = _blocker(row, config, review_bomb, change)
    if blocker is not None:
        return Gate(allowed=False, caveat=None, blocked_by=blocker)
    caveats = [
        text
        for flag, text in (
            ("volume_spike", SPIKE_CAVEAT),
            ("close_update", CLOSE_CAVEAT),
            ("after_awards", AWARDS_CAVEAT),
            ("discounts_unknown", DISCOUNTS_NOTE),
        )
        if flag in row.flags and (change is None or flag != "volume_spike")
    ]
    return Gate(allowed=True, caveat=" ".join(caveats) or None, blocked_by=None)
