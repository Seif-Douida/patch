"""The dbt seeds the estimators read outside the database: comparison games' daily counts and the
Steam sale calendar. The benchmark and the evals' verdict check use them; the nightly job reads
the same seeds from SQL."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from patchpulse.causal.series import DailySeries, from_counts

SEED_PATH = Path("dbt/seeds/donor_daily_counts.csv")
CALENDAR_PATH = Path("dbt/seeds/steam_sale_calendar.csv")


def series_from_seed(path: Path) -> dict[int, DailySeries]:
    """Comparison games' daily counts; a day the seed lacks is unobserved."""
    counts: dict[int, dict[date, tuple[int, int]]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            positive, negative = int(row["positive"]), int(row["negative"])
            counts[int(row["appid"])][date.fromisoformat(row["day"])] = (
                positive,
                positive + negative,
            )
    return {
        appid: from_counts(appid, min(days), max(days), days, missing_is_zero=False)
        for appid, days in counts.items()
    }


def sale_days(path: Path) -> frozenset[date]:
    days: set[date] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            day, end = date.fromisoformat(row["start_date"]), date.fromisoformat(row["end_date"])
            while day <= end:
                days.add(day)
                day += timedelta(days=1)
    return frozenset(days)
