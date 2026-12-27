"""Interrupted time series: the game's own history projected past the patch (design D5)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm

from patchpulse.causal.its import (
    POSITIVE_SHARE,
    VOLUME,
    ItsResult,
    NoEstimate,
    aspect_outcome,
    calibrated_its_effect,
    newey_west_lag,
    noise_level,
)
from patchpulse.causal.placebos import conformal_critical, placebo_starts
from patchpulse.causal.series import DailySeries

FIRST = date(2026, 1, 5)  # a Monday; its 300 days hold no Steam Awards week
START = FIRST + timedelta(days=56)


def simulate(
    *,
    per_day: int = 150,
    base: float = 0.80,
    shift: float = 0.0,
    days: int = 70,
    first: date = FIRST,
    seed: int = 7,
) -> DailySeries:
    rng = np.random.default_rng(seed)
    swings = [0.02, 0.01, 0.0, -0.01, -0.02, 0.01, -0.01]
    positives, totals = [], []
    for offset in range(days):
        day = first + timedelta(days=offset)
        p = base + swings[day.weekday()]
        if day >= START:
            p += shift
        positives.append(rng.binomial(per_day, p))
        totals.append(per_day)
    return DailySeries(
        appid=1,
        first_day=first,
        positives=np.array(positives, dtype=np.int64),
        totals=np.array(totals, dtype=np.int64),
        observed=np.ones(days, dtype=bool),
    )


def test_outcome_names() -> None:
    assert (POSITIVE_SHARE, VOLUME, aspect_outcome("performance")) == (
        "positive_share",
        "volume",
        "aspect:performance",
    )


def test_the_noise_level_matches_statsmodels() -> None:
    # On a constant alone, a coefficient's Newey-West variance is the long-run variance over n.
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(size=40))  # neighbouring days alike
    ones = np.ones((40, 1))
    reference = sm.OLS(y, ones).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True})

    assert noise_level(y - y.mean(), used=1, lag=3) == pytest.approx(
        40 * float(reference.cov_params()[0, 0])
    )


def test_neighbouring_days_that_swing_apart_dont_shrink_the_noise() -> None:
    residuals = np.tile([1.0, -1.0], 14)

    assert noise_level(residuals, used=1, lag=2) == pytest.approx(28 / 27)


def test_the_lag_rule() -> None:
    assert [newey_west_lag(n) for n in (28, 40, 70, 100, 300)] == [3, 3, 3, 4, 5]


# Calibration on the game's own past (Task 11b, ADR-007 amendment 1).

LONG_DAYS = 300
LONG_START = FIRST + timedelta(days=280)  # 36 weekly placebo dates with 21 days before them


def wobbly(
    *,
    seed: int,
    shift: float = 0.0,
    ar: float = 0.0,
    wobble: float = 0.0,
    drift: float = 0.0,
    per_day: int = 150,
) -> DailySeries:
    """Binomial days around 80% plus an AR(1) day-to-day wobble and a random-walk drift."""
    rng = np.random.default_rng(seed)
    noise = np.zeros(LONG_DAYS)
    for i in range(1, LONG_DAYS):
        noise[i] = ar * noise[i - 1] + rng.normal(0.0, wobble)
    p = 0.8 + noise + np.cumsum(rng.normal(0.0, drift, LONG_DAYS))
    p[(LONG_START - FIRST).days :] += shift
    totals = np.full(LONG_DAYS, per_day, dtype=np.int64)
    positives = rng.binomial(totals, np.clip(p, 0.02, 0.98)).astype(np.int64)
    return DailySeries(1, FIRST, positives, totals, np.ones(LONG_DAYS, dtype=bool))


def test_placebo_dates_share_the_weekday_and_skip_busy_weeks() -> None:
    start = date(2026, 6, 4)
    busy = {start - timedelta(days=60)}

    dates = placebo_starts(start, 14, busy, first_day=start - timedelta(days=500))

    assert all((start - d).days % 7 == 0 for d in dates)
    assert max(dates) == start - timedelta(days=14)  # its 14 days end the day before the patch
    assert min(dates) == start - timedelta(days=364)  # a year back at most
    # Busy from 7 days before a date to its horizon's end: the dates 56, 63 and 70 days back.
    assert {start - timedelta(days=k) for k in (56, 63, 70)}.isdisjoint(dates)
    assert {start - timedelta(days=k) for k in (49, 77)} <= set(dates)
    assert len(dates) == 51 - 3
    year = start - timedelta(days=500)
    assert max(placebo_starts(start, 7, set(), first_day=year)) == start - timedelta(days=7)
    near = placebo_starts(start, 14, set(), first_day=start - timedelta(days=100))
    assert min(near) == start - timedelta(days=98)


def test_conformal_critical_is_the_finite_sample_quantile() -> None:
    nine = [-0.5, 1.0, 0.2, -2.5, 0.7, 1.1, -0.3, 0.9, 1.4]

    assert conformal_critical(nine) == 2.5  # rank ceil(0.9 * 10) = 9 of 9: the largest |t|
    assert conformal_critical([float(i) for i in range(1, 20)]) == 18.0  # rank 18 of 19
    assert conformal_critical(nine[:8]) is None
    assert conformal_critical([]) is None


def estimate(series: DailySeries, start: date = LONG_START, **kwargs: Any) -> ItsResult:
    result = calibrated_its_effect(
        series, start, 14, kwargs.pop("earlier", []), kwargs.pop("kind", "share"),
        busy_days=kwargs.pop("busy", frozenset()),
    )  # fmt: skip
    assert isinstance(result, ItsResult)
    return result


def with_days(series: DailySeries, start: date, shares: Sequence[float]) -> DailySeries:
    """The series with the positive share of the days from `start` moved by `shares`."""
    positives = series.positives.copy()
    at = (start - series.first_day).days
    for k, shift in enumerate(shares):
        positives[at + k] = round(positives[at + k] + shift * series.totals[at + k])
    return DailySeries(1, series.first_day, positives, series.totals, series.observed)


def test_recovers_a_planted_level_shift() -> None:
    result = estimate(wobbly(seed=3, shift=-0.05))

    assert result.effect == pytest.approx(-5.0, abs=1.5)
    assert result.lo90 <= -5.0 <= result.hi90
    assert not result.binned
    assert result.n_pre == 28


def test_a_drop_that_fades_is_as_clear_as_one_that_lasts() -> None:
    # The fit reads only the days before, so the shape of what follows can't widen the range.
    base = wobbly(seed=4)
    fading = [-0.35 * float(np.exp(-k / 3)) for k in range(14)]

    lasting = estimate(with_days(base, LONG_START, [float(np.mean(fading))] * 14))
    faded = estimate(with_days(base, LONG_START, fading))

    assert faded.effect == pytest.approx(100 * float(np.mean(fading)), abs=2.0)
    assert faded.hi90 - faded.lo90 == pytest.approx(lasting.hi90 - lasting.lo90)
    assert faded.hi90 < 0


def test_an_earlier_patch_in_the_days_before_doesnt_bias_it() -> None:
    earlier = LONG_START - timedelta(days=12)
    base = wobbly(seed=8, shift=-0.05)
    series = with_days(base, earlier, [0.06] * (12 + 14))

    result = estimate(series, earlier=[earlier], busy=frozenset({earlier}))

    assert result.effect == pytest.approx(-5.0, abs=1.5)
    assert result.lo90 <= -5.0 <= result.hi90


def test_a_level_resting_on_three_days_is_less_certain() -> None:
    series = wobbly(seed=9)
    near = LONG_START - timedelta(days=3)

    close = estimate(series, earlier=[near], busy=frozenset({near}))
    alone = estimate(series)

    assert close.se > 1.5 * alone.se


def test_volume_is_a_percent_change() -> None:
    effects, covered = [], 0
    at = (LONG_START - FIRST).days
    for seed in range(200):
        rng = np.random.default_rng(seed)
        totals = np.concatenate([rng.poisson(200, at), rng.poisson(260, LONG_DAYS - at)])
        series = DailySeries(
            1, FIRST, totals // 2, totals.astype(np.int64), np.ones(LONG_DAYS, dtype=bool)
        )
        result = estimate(series, kind="volume")
        effects.append(result.effect)
        covered += result.lo90 <= 30.0 <= result.hi90

    assert float(np.mean(effects)) == pytest.approx(30.0, abs=2.0)  # a planted 30% rise
    assert covered / 200 >= 0.85


def test_low_volume_days_are_binned() -> None:
    result = estimate(wobbly(seed=10, shift=-0.05, per_day=12))

    assert result.binned
    assert np.isfinite([result.effect, result.lo90, result.hi90]).all()


def test_a_short_time_before_gives_a_reason() -> None:
    late = simulate(first=START - timedelta(days=20), days=34)

    assert calibrated_its_effect(late, START, 14, [], "share", busy_days=()) == NoEstimate(
        "pre-period under 21 days with reviews"
    )


def test_other_reasons() -> None:
    def reason(series: DailySeries, horizon: int = 14) -> ItsResult | NoEstimate:
        return calibrated_its_effect(series, START, horizon, [], "share", busy_days=())

    assert reason(simulate(days=60), 7) == NoEstimate("window not complete")
    assert reason(simulate(per_day=8)) == NoEstimate("too few reviews (median under 10 a day)")
    flat = DailySeries(1, FIRST, np.zeros(70, np.int64), np.zeros(70, np.int64), np.ones(70, bool))
    assert reason(flat) == NoEstimate("too few reviews (median under 10 a day)")


def test_too_little_quiet_history_gives_a_reason() -> None:
    # 56 days of history: placebo dates 42, 35, 28 and 21 days in have 21 days before them.
    result = calibrated_its_effect(simulate(), START, 14, [], "share", busy_days=frozenset())

    assert result == NoEstimate(
        "too little quiet history to check the interval (4 of 9 placebo dates)"
    )


def test_calibrated_intervals_cover_a_wobbling_drifting_series() -> None:
    fixed, calibrated = [], []
    for seed in range(300):
        tuned = estimate(wobbly(seed=1000 + seed, shift=-0.05, ar=0.6, wobble=0.015, drift=0.002))
        fixed.append(abs(tuned.effect + 5.0) <= 1.645 * tuned.se)
        calibrated.append(tuned.lo90 <= -5.0 <= tuned.hi90)

    assert float(np.mean(fixed)) < 0.85  # the problem: the textbook interval is too narrow
    assert 0.85 <= float(np.mean(calibrated)) <= 0.95


def test_calibrated_intervals_stay_tight_on_independent_noise() -> None:
    covered = []
    for seed in range(300):
        tuned = estimate(wobbly(seed=2000 + seed, shift=-0.05))
        covered.append(tuned.lo90 <= -5.0 <= tuned.hi90)

    assert 0.85 <= float(np.mean(covered)) <= 0.95


def test_a_games_swing_adds_to_the_error_and_isnt_multiplied_by_it() -> None:
    # The game's level moves from week to week, which its days inside a month don't show. After an
    # update two days before, the projection rests on two days: its error is several times larger,
    # but the game doesn't swing more for it. A multiplied range came out at +-180 points.
    series = wobbly(seed=11, ar=0.95, wobble=0.02)
    near = LONG_START - timedelta(days=2)

    alone = estimate(series)
    close = estimate(series, earlier=[near], busy=frozenset({near}))

    assert alone.swing > 1.5 * alone.se
    assert close.se > 2 * alone.se
    half = {name: (r.hi90 - r.lo90) / 2 for name, r in (("alone", alone), ("close", close))}
    assert half["alone"] == pytest.approx(alone.critical * np.hypot(alone.se, alone.swing))
    assert half["alone"] < half["close"] < 0.7 * half["alone"] * close.se / alone.se


def test_a_range_holds_only_effects_a_share_can_have() -> None:
    # The share was between 0 and 100% without the update, whatever the game's swings say.
    series = wobbly(seed=2, ar=0.97, wobble=0.12)
    at = (LONG_START - FIRST).days
    positives = series.positives.copy()
    positives[at : at + 14] = 15  # one review in ten
    result = estimate(DailySeries(1, FIRST, positives, series.totals, series.observed))

    assert result.critical * np.hypot(result.se, result.swing) > 30
    assert result.lo90 <= result.effect <= result.hi90
    assert result.lo90 >= 10 - 100
    assert result.hi90 == pytest.approx(10)


def test_calibration_reads_nothing_from_the_patch_window() -> None:
    base = wobbly(seed=5, ar=0.6, wobble=0.015)
    at = (LONG_START - FIRST).days
    positives = base.positives.copy()
    positives[at : at + 14] = positives[at : at + 14] * 9 // 10
    hit = DailySeries(1, FIRST, positives, base.totals, base.observed)

    before = calibrated_its_effect(base, LONG_START, 14, [], "share", busy_days=frozenset())
    after = calibrated_its_effect(hit, LONG_START, 14, [], "share", busy_days=frozenset())

    assert isinstance(before, ItsResult)
    assert isinstance(after, ItsResult)
    assert (before.swing, before.critical) == (after.swing, after.critical)
    assert before.placebos == after.placebos
    assert before.placebos == 36
    assert after.effect < before.effect - 5


# The Steam Awards week (ADR-007 amendment 3).

AWARDS_FIRST = date(2025, 1, 6)
AWARDS_WEEK = (date(2025, 11, 24), date(2025, 12, 1))


def through_awards(*, lift: float, factor: int, days: int = 360) -> DailySeries:
    """A steady game whose share and reviews jump in the Steam Awards week of 2025. Its reviews vary
    from day to day: with the same number every day the error is rounding alone, which some
    processors round to exactly 0, and the estimate then has no quiet date left."""
    rng = np.random.default_rng(4)
    totals = rng.poisson(120, days).astype(np.int64)
    positives = rng.binomial(totals, 0.75).astype(np.int64)
    for i in range(days):
        if AWARDS_WEEK[0] <= AWARDS_FIRST + timedelta(days=i) <= AWARDS_WEEK[1]:
            totals[i] = 120 * factor
            positives[i] = round(totals[i] * (0.75 + lift))
    return DailySeries(1, AWARDS_FIRST, positives, totals, np.ones(days, dtype=bool))


@pytest.mark.parametrize("kind", ["share", "volume"])
@pytest.mark.parametrize("start", [date(2025, 11, 20), date(2025, 12, 5), date(2025, 12, 12)])
def test_an_awards_week_changes_no_estimate(start: date, kind: Any) -> None:
    def estimate(series: DailySeries) -> ItsResult | NoEstimate:
        busy = {AWARDS_WEEK[0] + timedelta(days=k) for k in range(8)}  # the calendar holds it
        return calibrated_its_effect(series, start, 7, [], kind, busy_days=busy)

    lifted = estimate(through_awards(lift=0.15, factor=9))

    assert isinstance(lifted, ItsResult)
    assert lifted == estimate(through_awards(lift=0.0, factor=1))
    assert lifted.n_pre == 28


def test_no_estimate_when_the_awards_week_covers_most_of_the_horizon() -> None:
    series = through_awards(lift=0.1, factor=5)

    found = calibrated_its_effect(series, date(2025, 11, 21), 7, [], "share", busy_days=set())

    assert found == NoEstimate("the Steam Awards week covers most of the days after the patch")
