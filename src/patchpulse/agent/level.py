"""A game's usual level: the positive share of its typical month (site design, 24 Dec 2026).

The middle one of the 12 months of 30 days before a day, on the whole percentages the pages show.
Steam Awards weeks aren't counted, a month needs 100 reviews, and there must be three. The site
works out the same for the last 30 days (web/lib/level.ts).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from math import floor
from statistics import median

from patchpulse.agent.bundle import DayRow
from patchpulse.causal.awards import is_awards_day

MONTH_DAYS = 30
EARLIER_MONTHS = 12
MIN_MONTHS = 3
MIN_MONTH_REVIEWS = 100
AWAY_PTS = 5  # as far from the usual level as the site calls "below" or "above"


def usual_level(days: Sequence[DayRow], before: date) -> tuple[int | None, int]:
    """The typical month before `before`, in whole percent, and how many months it rests on."""
    shares = []
    for back in range(EARLIER_MONTHS):
        last = before - timedelta(days=1 + MONTH_DAYS * back)
        first = last - timedelta(days=MONTH_DAYS - 1)
        month = [d for d in days if first <= d.date <= last and not is_awards_day(d.date)]
        reviews = sum(d.totals for d in month)
        if reviews >= MIN_MONTH_REVIEWS:
            shares.append(100 * sum(d.positives for d in month) / reviews)
    if len(shares) < MIN_MONTHS:
        return None, len(shares)
    return floor(median(shares) + 0.5), len(shares)
