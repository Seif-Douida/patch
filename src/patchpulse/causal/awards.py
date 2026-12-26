"""The Steam Awards weeks, which no comparison counts (ADR-007 amendment 3, ADR-029 amendment 1).

In the week Steam Awards nominations open, writing a review earns part of a badge. Almost every
game's positive share rises (by 3 to 8 points at the median game) on 5 to 11 times the reviews, so
an update up to four weeks later seems to follow a fall. The other Steam sales don't move the
share. "The N days before" are therefore the last N days outside those weeks.

Each November brings a new week: a test holds this list to dbt/seeds/steam_sale_calendar.csv.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

from patchpulse.causal.series import DailySeries

AWARDS_WEEKS: tuple[tuple[date, date], ...] = (  # first and last days, both included
    (date(2024, 11, 27), date(2024, 12, 4)),
    (date(2025, 11, 24), date(2025, 12, 1)),
    (date(2026, 11, 23), date(2026, 11, 30)),
)
FLAG_DAYS = 28  # an update this soon after a week carries the `after_awards` flag
COVERED = "the Steam Awards week covers most of the days after the patch"


def is_awards_day(day: date) -> bool:
    return any(first <= day <= last for first, last in AWARDS_WEEKS)


def ordinary_days(first: date, last: date) -> int:
    """How many days from `first` to `last`, both included, are outside the awards weeks."""
    span = (last - first).days + 1
    return sum(not is_awards_day(first + timedelta(days=k)) for k in range(span))


def first_day_before(start: date, days: int) -> date:
    """The first of the last `days` days before `start` that are outside the awards weeks."""
    first = start
    while days > 0:
        first -= timedelta(days=1)
        days -= not is_awards_day(first)
    return first


def after_awards(start: date) -> bool:
    """An awards day among the FLAG_DAYS days before `start`."""
    return ordinary_days(start - timedelta(days=FLAG_DAYS), start - timedelta(days=1)) < FLAG_DAYS


def covers_most(start: date, horizon: int) -> bool:
    """Fewer than half of the `horizon` days from `start` are outside the awards weeks."""
    return 2 * ordinary_days(start, start + timedelta(days=horizon - 1)) < horizon


def without_awards(series: DailySeries) -> DailySeries:
    """The series with the awards weeks as days without data."""
    spans = [
        (max(0, (first - series.first_day).days), (last - series.first_day).days + 1)
        for first, last in AWARDS_WEEKS
        if first <= series.last_day and last >= series.first_day
    ]
    if not spans:
        return series
    positives, totals = series.positives.copy(), series.totals.copy()
    observed = series.observed.copy()
    for i, j in spans:
        positives[i:j], totals[i:j], observed[i:j] = 0, 0, False
    return replace(series, positives=positives, totals=totals, observed=observed)
