"""When a change started: the first day, or the days it can have been.

The days before and after are split in two at every day, each side with its own positive share. The
best-fitting split is when the change started, and every split that fits nearly as well could be it
too (`first` to `last`). Comparing the days after an update with those before credits it with
anything that moved the share in that time, however late: Cities: Skylines II's update of
15 September 2026 was once called the likely reason for a review bomb that began eight days later.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import accumulate
from math import log

from patchpulse.agent.bundle import DayRow

ON_TIME = (-1, 2)  # days from the update: a day of time zones before, players' first days after
# The 90% range for the date of a break: twice the gap in log-likelihood to the best date
# (Hansen 2000, "Sample splitting and threshold estimation", table 1).
BREAK_90 = 5.94
# Shares move about twice as much from one time to another as separate reviews would (measured on
# quiet weeks for ADR-029), so four times the variance.
EXTRA_VARIANCE = 4.0
LARGEST_GAP = BREAK_90 / 2 * EXTRA_VARIANCE
MIN_BEFORE = 3  # days in the first part of a split


@dataclass(frozen=True)
class Start:
    day: date  # the first day of the best split's second part
    offset: int  # its days from the update
    on_time: bool  # the data don't rule out a start on ON_TIME
    first: date  # the first and the last day it can have been, 9 times in 10
    last: date
    up: bool  # the share is higher from that day on

    @property
    def width(self) -> int:
        """How many days it can have been."""
        return (self.last - self.first).days + 1


def _fit(positives: int, totals: int) -> float:
    """The log-likelihood of one share over some days (0 for none, or for all of one kind)."""
    if positives in (0, totals):
        return 0.0
    share = positives / totals
    return positives * log(share) + (totals - positives) * log(1 - share)


def change_start(days: Sequence[DayRow], update: date) -> Start | None:
    """From the days compared, in order: those before the update (or the first day asked about) and
    those from it on. None when they can't tell: no reviews, or too few days on one side."""
    good = list(accumulate((d.positives for d in days), initial=0))
    seen = list(accumulate((d.totals for d in days), initial=0))
    fits = {
        (days[i].date - update).days: _fit(good[i], seen[i])
        + _fit(good[-1] - good[i], seen[-1] - seen[i])
        for i in range(MIN_BEFORE, len(days))
    }
    on_time = [fit for offset, fit in fits.items() if ON_TIME[0] <= offset <= ON_TIME[1]]
    if seen[-1] == 0 or not on_time or max(fits) < 0:
        return None
    best = max(fits, key=lambda offset: (fits[offset], -abs(offset)))
    day = update + timedelta(days=best)
    near = [offset for offset, fit in fits.items() if fits[best] - fit <= LARGEST_GAP]
    at = next(i for i, d in enumerate(days) if d.date == day)
    before, after = seen[at], seen[-1] - seen[at]
    return Start(
        day,
        best,
        on_time=fits[best] - max(on_time) <= LARGEST_GAP,
        first=update + timedelta(days=min(near)),
        last=update + timedelta(days=max(near)),
        up=before > 0 and after > 0 and (good[-1] - good[at]) / after > good[at] / before,
    )
