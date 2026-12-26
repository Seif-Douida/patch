"""Interrupted time series (design D5, spec §9.2 M1): the game's own history, projected past the
patch.

Weighted least squares on the daily outcome over the 28 days before the patch: a level, day-of-week
effects and a step for each earlier patch inside them. The effect is the mean gap between the
horizon's days and that projection. Nothing after the patch enters the fit or the error (ADR-007
amendment 2): fitted together, a drop that recovered within days bent the trend and widened its own
range, and 35-point crashes went unseen. Days in a Steam Awards week are never counted, before or
after (amendment 3, `awards`).

The error is one noise level, the long-run variance of the days before (neighbouring days are
alike), applied to the projection and to the horizon's days at their review counts. The same fit at
quiet dates in the game's own past adds how much the game swings from week to week, which the days
before can't show, and the interval's critical value (`placebos`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

import numpy as np

from patchpulse.causal.awards import COVERED, covers_most, first_day_before, without_awards
from patchpulse.causal.placebos import (
    MIN_PLACEBOS,
    PLACEBO_LOOKBACK_DAYS,
    Change,
    Spread,
    placebo_starts,
    spread_of,
)
from patchpulse.causal.series import DailySeries, FloatArray, bin_span, needs_bins, too_thin

POSITIVE_SHARE = "positive_share"
VOLUME = "volume"
Kind = Literal["share", "volume"]

PRE_DAYS = 28
MIN_PRE_DAYS = 21


def reads_from(start: date) -> date:
    """The first day an estimate at `start` reads: the days before its earliest placebo date."""
    return first_day_before(start - timedelta(days=PLACEBO_LOOKBACK_DAYS), PRE_DAYS)


def aspect_outcome(code: str) -> str:
    """An aspect's share among scored negative reviews, as an outcome name."""
    return f"aspect:{code}"


@dataclass(frozen=True)
class NoEstimate:
    reason: str


@dataclass(frozen=True)
class ItsResult:
    """The effect and its interval: percentage points for a share, a percent change for volume."""

    effect: float
    lo90: float
    hi90: float
    se: float  # of the effect, in points (share) or log points x 100 (volume)
    n_pre: int  # rows before the patch
    binned: bool
    swing: float  # of the game from week to week beyond se, in se's units
    critical: float  # the interval's half-width over the two together
    placebos: int  # placebo dates the critical value came from


def newey_west_lag(n: int) -> int:
    """Newey and West's (1994) rule of thumb for the Bartlett kernel: floor(4 (n / 100)^(2/9))."""
    return int(4 * (n / 100) ** (2 / 9))


def noise_level(residuals: FloatArray, *, used: int, lag: int) -> float:
    """The long-run variance of a fit's residuals: Bartlett weights over `lag` lags, over n less
    the `used` coefficients. Never under the plain variance: days that swing apart say nothing
    about the days to come."""
    plain = float(residuals @ residuals)
    total = plain
    for distance in range(1, lag + 1):
        weight = 1.0 - distance / (lag + 1)
        total += 2 * weight * float(residuals[distance:] @ residuals[:-distance])
    return max(total, plain) / (len(residuals) - used)


@dataclass(frozen=True)
class _Rows:
    days: list[date]  # each row's first day (a bin's start when binned)
    y: FloatArray
    weights: FloatArray


def _day_rows(series: DailySeries, first: date, end: date, kind: Kind) -> _Rows:
    part = series.require_span(first, end)
    days: list[date] = []
    y: list[float] = []
    weights: list[float] = []
    for index in range(len(part.totals)):
        total = int(part.totals[index])
        if not part.observed[index] or (kind == "share" and total == 0):
            continue
        days.append(first + timedelta(days=index))
        if kind == "share":
            y.append(int(part.positives[index]) / total)
            weights.append(float(total))
        else:
            y.append(float(np.log1p(total)))
            weights.append(1.0)
    return _Rows(days, np.array(y), np.array(weights))


def _bin_rows(series: DailySeries, first: date, end: date, start: date) -> _Rows:
    binned = bin_span(series, anchor=start, start=first, end=end)
    keep = binned.totals > 0
    days = [day for day, kept in zip(binned.starts, keep, strict=True) if kept]
    y = binned.positives[keep] / binned.totals[keep]
    return _Rows(days, y.astype(np.float64), binned.totals[keep].astype(np.float64))


def _design(rows: _Rows, steps: Sequence[date], weekdays: bool) -> FloatArray:
    columns = [np.ones(len(rows.days))]
    if weekdays:
        weekday = np.array([day.weekday() for day in rows.days])
        columns += [(weekday == d).astype(np.float64) for d in range(6) if (weekday == d).any()]
    columns += [np.array([day >= step for day in rows.days], dtype=np.float64) for step in steps]
    return np.column_stack(columns)


def _pre_days_with_data(series: DailySeries, first: date, start: date, kind: Kind) -> int:
    part = series.require_span(first, start - timedelta(days=1))
    data = part.observed & (part.totals > 0) if kind == "share" else part.observed
    return int(data.sum())


@dataclass(frozen=True)
class _Fit:
    gap: float  # a share's fraction or log(1 + reviews)
    after: float  # the horizon's own mean, in the same units
    se: float
    n_pre: int
    binned: bool


def _fit(
    series: DailySeries, start: date, horizon: int, earlier_starts: Sequence[date], kind: Kind
) -> _Fit | NoEstimate:
    """The horizon's mean gap to the projection of the days before `start`, and its error. The
    series has no data in the awards weeks (`without_awards`)."""
    end = start + timedelta(days=horizon - 1)
    if end > series.last_day:
        return NoEstimate("window not complete")
    if covers_most(start, horizon):
        return NoEstimate(COVERED)
    too_short = NoEstimate(f"pre-period under {MIN_PRE_DAYS} days with reviews")
    first = max(series.first_day, first_day_before(start, PRE_DAYS))
    if first >= start:
        return too_short
    if too_thin(series, first, end):
        return NoEstimate("too few reviews (median under 10 a day)")
    if _pre_days_with_data(series, first, start, kind) < MIN_PRE_DAYS:
        return too_short

    binned = kind == "share" and needs_bins(series, first, end)
    rows = _bin_rows(series, first, end, start) if binned else _day_rows(series, first, end, kind)
    steps = sorted(step for step in set(earlier_starts) if first < step < start)
    design = _design(rows, steps, weekdays=not binned)
    before = np.array([day < start for day in rows.days])
    if before.all():
        return NoEstimate("no reviews after the patch")
    root = np.sqrt(rows.weights[before])
    x, y = design[before] * root[:, None], rows.y[before] * root
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k:
        return NoEstimate("singular design")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    noise = noise_level(y - x @ beta, used=k, lag=newey_west_lag(n))
    after = design[~before]
    projected = after.mean(axis=0)
    leverage = float(projected @ np.linalg.inv(x.T @ x) @ projected)
    own = float(np.mean(1.0 / rows.weights[~before])) / len(after)
    gap = float((rows.y[~before] - after @ beta).mean())
    level = float(rows.y[~before].mean())
    return _Fit(gap, level, float(np.sqrt(noise * (leverage + own))), n, binned)


def _result(fit: _Fit, kind: Kind, spread: Spread, placebos: int) -> ItsResult:
    half = spread.half_width(fit.se)
    bounds = (fit.gap, fit.gap - half, fit.gap + half)
    if kind == "share":
        effect, lo, hi = (100 * v for v in bounds)
        # Without the patch the share was between 0 and 100%, so the effect can't be larger.
        lo = min(effect, max(lo, 100 * fit.after - 100))
        hi = max(effect, min(hi, 100 * fit.after))
    else:
        effect, lo, hi = (100 * float(np.expm1(v)) for v in bounds)
    return ItsResult(
        effect=effect,
        lo90=lo,
        hi90=hi,
        se=100 * fit.se,
        n_pre=fit.n_pre,
        binned=fit.binned,
        swing=100 * spread.swing,
        critical=spread.critical,
        placebos=placebos,
    )


def calibrated_its_effect(
    series: DailySeries,
    start: date,
    horizon: int,
    earlier_starts: Sequence[date],
    kind: Kind,
    *,
    busy_days: Collection[date],
) -> ItsResult | NoEstimate:
    """The patch's effect over `horizon` days from `start` (the patch day included), with a range
    from the same fit at the game's quiet past dates, which read nothing from `start` on."""
    series = without_awards(series)
    fit = _fit(series, start, horizon, earlier_starts, kind)
    if isinstance(fit, NoEstimate):
        return fit
    past: list[Change] = []
    for placebo in placebo_starts(start, horizon, busy_days, first_day=series.first_day):
        other = _fit(series, placebo, horizon, earlier_starts, kind)
        if isinstance(other, _Fit) and other.se > 0:
            past.append(Change(other.gap, other.se))
    spread = spread_of(past)
    if spread is None:
        return NoEstimate(
            f"too little quiet history to check the interval ({len(past)} of {MIN_PLACEBOS} "
            "placebo dates)"
        )
    return _result(fit, kind, spread, len(past))
