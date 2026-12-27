"""The dbt seeds the benchmark and the verdict check read as files."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from patchpulse.causal.seeds import sale_days, series_from_seed


def test_seed_days_not_fetched_are_unobserved(tmp_path: Path) -> None:
    seed = tmp_path / "seed.csv"
    seed.write_text(
        "appid,day,positive,negative\n7,2026-03-02,10,2\n7,2026-03-04,8,1\n", encoding="utf-8"
    )

    (donor,) = series_from_seed(seed).values()

    assert list(donor.totals) == [12, 0, 9]
    assert list(donor.observed) == [True, False, True]


def test_a_sale_covers_its_first_and_last_day(tmp_path: Path) -> None:
    calendar = tmp_path / "sales.csv"
    calendar.write_text(
        "name,start_date,end_date\nSummer,2026-06-25,2026-06-27\n", encoding="utf-8"
    )

    assert sale_days(calendar) == {date(2026, 6, 25), date(2026, 6, 26), date(2026, 6, 27)}
