"""The Steam Awards weeks, left out of every comparison (ADR-007 amendment 3)."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from patchpulse.causal.awards import (
    AWARDS_WEEKS,
    after_awards,
    covers_most,
    first_day_before,
    ordinary_days,
    without_awards,
)
from patchpulse.causal.series import DailySeries

CALENDAR = Path("dbt/seeds/steam_sale_calendar.csv")
HISTORY_START = date(2024, 10, 1)


def test_the_awards_weeks_are_the_calendars_late_november_sales() -> None:
    # Nominations open with the sale of late November each year: a new one in the calendar needs
    # its week in AWARDS_WEEKS.
    with CALENDAR.open(encoding="utf-8", newline="") as handle:
        sales = [
            (date.fromisoformat(r["start_date"]), date.fromisoformat(r["end_date"]))
            for r in csv.DictReader(handle)
        ]

    assert [s for s in sales if s[0] >= HISTORY_START and s[0].month == 11] == list(AWARDS_WEEKS)


def test_the_days_before_reach_past_an_awards_week() -> None:
    assert first_day_before(date(2026, 6, 10), 28) == date(2026, 5, 13)
    # 2 to 11 December, then 6 to 23 November.
    assert first_day_before(date(2025, 12, 12), 28) == date(2025, 11, 6)
    assert first_day_before(date(2025, 12, 30), 28) == date(2025, 12, 2)
    assert first_day_before(date(2025, 11, 26), 28) == date(2025, 10, 27)  # inside the week
    assert ordinary_days(date(2025, 11, 6), date(2025, 12, 11)) == 28
    assert ordinary_days(date(2025, 11, 24), date(2025, 12, 1)) == 0


def test_an_update_up_to_four_weeks_after_is_flagged() -> None:
    assert after_awards(date(2025, 12, 2))
    assert after_awards(date(2025, 12, 29))  # 28 days after 1 December
    assert not after_awards(date(2025, 12, 30))
    assert not after_awards(date(2025, 11, 24))


def test_most_of_a_horizon_covered_by_the_week() -> None:
    assert not covers_most(date(2025, 11, 20), 7)  # 3 of 7 days
    assert covers_most(date(2025, 11, 21), 7)  # 4 of 7
    assert covers_most(date(2025, 11, 18), 14)  # 8 of 14
    assert not covers_most(date(2025, 11, 17), 14)  # 7 of 14: half is enough


def test_awards_days_leave_the_series_as_days_without_data() -> None:
    days = 60
    totals = np.arange(100, 100 + days, dtype=np.int64)
    series = DailySeries(1, date(2025, 11, 1), totals // 2, totals, np.ones(days, dtype=bool))

    found = without_awards(series)

    week = [(date(2025, 11, 24) + timedelta(days=k) - series.first_day).days for k in range(8)]
    rest = [i for i in range(days) if i not in week]
    assert not found.observed[week].any()
    assert found.totals[week].sum() == found.positives[week].sum() == 0
    assert found.observed[rest].all()
    assert (found.totals[rest] == totals[rest]).all()
    assert series.observed.all()  # the original is left alone


def test_a_series_that_ends_inside_the_week() -> None:
    totals = np.full(10, 50, dtype=np.int64)
    series = DailySeries(1, date(2025, 11, 17), totals, totals, np.ones(10, dtype=bool))

    assert without_awards(series).observed.tolist() == [True] * 7 + [False] * 3
