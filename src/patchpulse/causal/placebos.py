"""How far off a method is when nothing happened (ADR-007 amendments 1 and 2, ADR-029).

A range built from one window's sampling error or day-to-day noise is too narrow on real reviews:
a game's level also moves from week to week. So the same measurement is made at dates in the
game's own past. Their results give the game's swing (what the error doesn't explain, a
random-effects variance), and a range is the measurement plus or minus their 90% conformal
quantile, in units of swing and error together. The two add up rather than multiply: a week
measured poorly doesn't swing more for it, and one measured on 50,000 reviews doesn't swing less.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import NamedTuple

LEVEL = 0.90
TEXTBOOK = 1.6449  # 90%, had the error been the only noise: a range is never narrower than that
# The dates are weekly, so each shares the window's weekday; a year back at most; at least 9, the
# fewest for which the 90% conformal rank exists. Quiet ones have no patch, sale or discount from a
# week before one to its horizon's end.
PLACEBO_STEP_DAYS = 7
PLACEBO_LOOKBACK_DAYS = 364
PLACEBO_CALM_DAYS = 7
MIN_PLACEBOS = 9


class Change(NamedTuple):
    value: float
    error: float  # its standard error, from the window's own noise


@dataclass(frozen=True)
class Spread:
    swing: float  # the standard deviation of the past changes beyond their error
    critical: float

    def half_width(self, error: float) -> float:
        """Of the 90% range of a change measured with this error."""
        return max(TEXTBOOK * error, self.critical * math.hypot(error, self.swing))


def placebo_starts(
    start: date, horizon: int, busy_days: Collection[date], *, first_day: date
) -> list[date]:
    """The quiet dates in the game's past to rerun a measurement at: every 7 days back from
    `start`, at most a year and not before `first_day`, whose horizon ends before `start`, with no
    busy day (a patch, sale or discount) from a week before the date to the horizon's end."""
    oldest = max(first_day, start - timedelta(days=PLACEBO_LOOKBACK_DAYS))
    dates: list[date] = []
    candidate = start - timedelta(days=PLACEBO_STEP_DAYS)
    while candidate >= oldest:
        end = candidate + timedelta(days=horizon - 1)
        calm_from = candidate - timedelta(days=PLACEBO_CALM_DAYS)
        if end < start and not any(calm_from <= day <= end for day in busy_days):
            dates.append(candidate)
        candidate -= timedelta(days=PLACEBO_STEP_DAYS)
    return sorted(dates)


def conformal_critical(ratios: Sequence[float], level: float = LEVEL) -> float | None:
    """The ceil(level (m + 1))-th smallest absolute ratio of m past dates: with the real date's
    exchangeable with theirs, the range covers at least `level`. None when the rank exceeds m."""
    rank = math.ceil(level * (len(ratios) + 1))
    if rank > len(ratios):
        return None
    return sorted(abs(r) for r in ratios)[rank - 1]


def spread_of(changes: Sequence[Change]) -> Spread | None:
    """The swing and the critical value of past changes. None with fewer than MIN_PLACEBOS."""
    if len(changes) < MIN_PLACEBOS:
        return None
    beyond = sum(c.value**2 - c.error**2 for c in changes) / len(changes)
    swing = math.sqrt(max(0.0, beyond))
    totals = [math.hypot(c.error, swing) for c in changes]
    ratios = [c.value / t if t else 0.0 for c, t in zip(changes, totals, strict=True)]
    critical = conformal_critical(ratios)
    return None if critical is None else Spread(swing, critical)
