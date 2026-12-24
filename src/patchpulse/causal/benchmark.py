"""The semi-synthetic benchmark (design D12, spec §9.4 and §11.3): known effects injected into real
quiet stretches of review history, so each method's error and interval behaviour can be measured.

- **Quiet windows:** 42-day stretches (28 before a start day, 14 from it) with no treatment patch
  of that game in them or in the 14 days before, no Steam sale, and data on every day.
- **Injection:** from the start day, reviews change side with the probability that moves that day's
  share by the effect on average: a step, a ramp reaching it on day 7, or a drop that fades, a
  third of it gone every day or so (ADR-007 amendment 2). Totals stay as they were, so the noise
  stays real. Volume effects thin each day's reviews.
- **Trials:** both methods on each injected window, as the nightly stage runs them (synthetic
  control falls back to interrupted time series when it would); the effect-0 trials on tracked
  games are the placebo-in-time runs. Placebo-in-space runs both methods on comparison games at
  the tracked games' real patch dates.
- **Close updates and awards weeks:** both methods, no injection, on dates 1 to 13 days after a
  game's update, and on dates 1 to 28 days after a Steam Awards week or just before one.
- **The default** follows ADR-007's rule, fixed before any run.

Every trial has its own seed, so the results don't depend on the number of processes.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from patchpulse.causal.awards import after_awards, first_day_before, ordinary_days
from patchpulse.causal.bundles import JOIN_DAYS, Bundle, Patch, bundle_patches
from patchpulse.causal.estimate import SALE_WINDOW_DAYS, close_update, volume_spike
from patchpulse.causal.its import (
    POSITIVE_SHARE,
    VOLUME,
    ItsResult,
    Kind,
    NoEstimate,
    calibrated_its_effect,
)
from patchpulse.causal.rules import (
    FIT_DAYS,
    MIN_DONORS,
    POST_DAYS,
    eligible_donors,
    genre_group,
)
from patchpulse.causal.series import DailySeries
from patchpulse.causal.synth import SynthFit, conformal_interval, placebo_p_value, synth_effect

log = logging.getLogger("patchpulse.causal")

LINGER_DAYS = 14  # no patch this long before a window's fit days either
RAMP_DAYS = 7
FADE_DAYS = 3  # the time constant of a fading effect: exp(-days / 3)
SHARE_EFFECTS = (0.0, -2.0, -5.0, -10.0, 5.0, 10.0, -20.0, -35.0)  # points
VOLUME_EFFECTS = (0.0, -10.0, -25.0)  # percent
SHAPES = ("step", "ramp", "fade")
NO_SHAPE = "none"  # an effect of 0
# ADR-007 amendment 2 compared the designs of interrupted time series on windows starting before
# this day only, so the later ones played no part in the choice.
HELD_OUT_FROM = date(2026, 4, 1)
COVERAGE_RANGE = (0.85, 0.95)
MAX_FPR = 0.10
# The causal gate (V4): causal wording on volume-spike windows (Seif's option C, 25 Oct), soon
# after another update and after a Steam Awards week (ADR-007 amendments 2 and 3) is allowed only
# if the default method's false alarms there stay within ADR-007's own bar.
VERDICT_MIN_TRIALS = 20
VERDICT_MAX_FPR = 0.10


@dataclass(frozen=True)
class QuietWindow:
    """A date to try the methods at: `quiet_windows` and the other `_windows` functions list
    them."""

    appid: int
    start: date


@dataclass(frozen=True)
class Trial:
    appid: int
    start: date
    effect_pts: float  # injected: points (share) or percent (volume)
    truth: float  # the effect that happened, averaged over the horizon
    shape: str
    tier: str
    outcome: str
    horizon: int
    method: str  # "its", or "synth" as served (with its fallback to "its")
    estimate: float | None
    lo90: float | None  # None: no interval (wider than the grid)
    hi90: float | None
    p_value: float | None
    fallback: bool  # synthetic control fell back to interrupted time series
    volume_spike: bool  # the site's flag on the (injected) window: a real event the calendar missed
    pair: int  # shared by both methods' rows on the same injected series and horizon


@dataclass(frozen=True)
class Metrics:
    truth: float  # the trials' mean
    bias: float | None
    rmse: float | None
    coverage: float | None
    fpr: float | None  # at an injected 0: intervals excluding 0
    power: float | None  # at a non-zero effect: intervals excluding 0
    n: int


@dataclass(frozen=True)
class Choice:
    method: str
    validated: bool
    reason: str
    table: dict[str, dict[str, float]]


@dataclass(frozen=True)
class Verdict:
    trials: int
    false_alarms: float | None
    allowed: bool


def verdict(trials: Iterable[Trial], method: str) -> Verdict:
    """`method`'s positive-share trials without an effect, as served, both horizons pooled: allowed
    when at least VERDICT_MIN_TRIALS have an estimate and at most VERDICT_MAX_FPR of them excluded
    0."""
    mine = [
        t
        for t in trials
        if t.method == method
        and t.outcome == POSITIVE_SHARE
        and t.effect_pts == 0
        and t.estimate is not None
    ]
    if not mine:
        return Verdict(0, None, False)
    rate = float(np.mean([not _covers(t, 0.0) for t in mine]))
    return Verdict(len(mine), rate, len(mine) >= VERDICT_MIN_TRIALS and rate <= VERDICT_MAX_FPR)


def spike_verdict(trials: Sequence[Trial], method: str) -> Verdict:
    """The verdict on the trials whose window had a volume spike."""
    return verdict((t for t in trials if t.volume_spike), method)


def _clean(series: DailySeries, first: date, last: date) -> bool:
    part = series.span(first, last)
    return part is not None and bool(part.observed.all())


def quiet_windows(
    series: Mapping[int, DailySeries],
    patches: Mapping[int, Sequence[date]],
    sale_days: frozenset[date],
    *,
    pre: int = FIT_DAYS,
    post: int = POST_DAYS,
) -> list[QuietWindow]:
    windows: list[QuietWindow] = []
    for appid in sorted(series):
        data = series[appid]
        days = sorted(patches.get(appid, ()))
        start = data.first_day + timedelta(days=pre)
        while start + timedelta(days=post - 1) <= data.last_day:
            first, last = start - timedelta(days=pre), start + timedelta(days=post - 1)
            calm = first - timedelta(days=LINGER_DAYS)
            if (
                not any(calm <= d <= last for d in days)
                and not any(first <= d <= last for d in sale_days)
                and _clean(data, first, last)
            ):
                windows.append(QuietWindow(appid, start))
            start += timedelta(days=1)
    return windows


def _dates_between_updates(
    series: Mapping[int, DailySeries],
    patches: Mapping[int, Sequence[date]],
    pre: int,
    post: int,
    wanted: Callable[[date, Sequence[date]], bool],
) -> list[QuietWindow]:
    """The `wanted` dates (given the date and the game's update days) on which an update could
    have come out and none did: none follows in the `post` days from the date, and a date in the 7
    days from a bundle's first patch is left out, since its patch would join that bundle. Data on
    every day read."""
    windows: list[QuietWindow] = []
    for appid in sorted(series):
        data = series[appid]
        days = sorted(patches.get(appid, ()))
        starts = [b.start for b in _bundles(appid, days)]
        start = data.first_day + timedelta(days=pre)
        while start + timedelta(days=post - 1) <= data.last_day:
            last = start + timedelta(days=post - 1)
            if (
                wanted(start, days)
                and not any(start - timedelta(days=JOIN_DAYS) < s <= start for s in starts)
                and not any(start <= d <= last for d in days)
                and _clean(data, first_day_before(start, pre), last)
            ):
                windows.append(QuietWindow(appid, start))
            start += timedelta(days=1)
    return windows


def close_windows(
    series: Mapping[int, DailySeries],
    patches: Mapping[int, Sequence[date]],
    sale_days: frozenset[date],
    *,
    pre: int = FIT_DAYS,
    post: int = POST_DAYS,
) -> list[QuietWindow]:
    """The dates the site would flag `close_update` had an update come out on them: another came 1
    to 13 days before. Sales rule a date out as they do for the quiet windows."""

    def wanted(start: date, days: Sequence[date]) -> bool:
        first, last = start - timedelta(days=pre), start + timedelta(days=post - 1)
        return close_update(days, start) and not any(first <= d <= last for d in sale_days)

    return _dates_between_updates(series, patches, pre, post, wanted)


def awards_windows(
    series: Mapping[int, DailySeries],
    patches: Mapping[int, Sequence[date]],
    sale_days: frozenset[date],
    *,
    pre: int = FIT_DAYS,
    post: int = POST_DAYS,
) -> list[QuietWindow]:
    """The dates the site would flag `after_awards`, a Steam Awards week in the 28 days before,
    and not refuse for a sale within 3 days (ADR-007 amendment 3)."""

    def wanted(start: date, days: Sequence[date]) -> bool:
        return after_awards(start) and not _beside_a_sale(start, sale_days)

    return _dates_between_updates(series, patches, pre, post, wanted)


def before_awards_windows(
    series: Mapping[int, DailySeries],
    patches: Mapping[int, Sequence[date]],
    sale_days: frozenset[date],
    *,
    pre: int = FIT_DAYS,
    post: int = POST_DAYS,
) -> list[QuietWindow]:
    """The dates whose `post` days run into a Steam Awards week, where an estimate rests on the days
    left, and that the site would not refuse for a sale within 3 days (ADR-007 amendment 3)."""

    def wanted(start: date, days: Sequence[date]) -> bool:
        return _loses_days(start, post) and not _beside_a_sale(start, sale_days)

    return _dates_between_updates(series, patches, pre, post, wanted)


def _beside_a_sale(start: date, sale_days: frozenset[date]) -> bool:
    span = range(-SALE_WINDOW_DAYS, SALE_WINDOW_DAYS + 1)
    return any(start + timedelta(days=k) in sale_days for k in span)


def _loses_days(start: date, horizon: int) -> bool:
    return ordinary_days(start, start + timedelta(days=horizon - 1)) < horizon


def _bundles(appid: int, days: Sequence[date]) -> list[Bundle]:
    return bundle_patches([Patch(f"p{i}", appid, day) for i, day in enumerate(days)])


def _weights(shape: str, days: int) -> np.ndarray:
    """How much of the effect each day carries."""
    if shape == "ramp":
        return np.minimum(1.0, np.arange(1, days + 1) / RAMP_DAYS)
    if shape == "fade":
        faded: np.ndarray = np.exp(-np.arange(days) / FADE_DAYS)
        return faded
    return np.ones(days)


def inject(
    series: DailySeries,
    start: date,
    effect_pts: float,
    shape: str,
    rng: np.random.Generator,
    *,
    days: int = POST_DAYS,
) -> DailySeries:
    """The series with an effect on the positive share from `start` for `days` days."""
    if effect_pts == 0:
        return series
    positives = series.positives.copy()
    offset = series.index_of(start)
    for k, weight in enumerate(_weights(shape, days)):
        i = offset + k
        if i >= len(positives) or series.totals[i] == 0:
            continue
        share = positives[i] / series.totals[i]
        change = abs(effect_pts) / 100 * weight
        if effect_pts < 0 and share > 0:
            positives[i] -= rng.binomial(positives[i], min(1.0, change / share))
        elif effect_pts > 0 and share < 1:
            negatives = series.totals[i] - positives[i]
            positives[i] += rng.binomial(negatives, min(1.0, change / (1 - share)))
    return replace(series, positives=positives)


def inject_volume(
    series: DailySeries,
    start: date,
    effect_pct: float,
    shape: str,
    rng: np.random.Generator,
    *,
    days: int = POST_DAYS,
) -> DailySeries:
    """The series with fewer reviews from `start`: each review kept with probability 1 + effect."""
    if effect_pct == 0:
        return series
    positives, totals = series.positives.copy(), series.totals.copy()
    offset = series.index_of(start)
    for k, weight in enumerate(_weights(shape, days)):
        i = offset + k
        if i >= len(totals):
            continue
        keep = max(0.0, 1 + effect_pct / 100 * weight)
        kept_positive = rng.binomial(positives[i], keep)
        kept_negative = rng.binomial(totals[i] - positives[i], keep)
        positives[i], totals[i] = kept_positive, kept_positive + kept_negative
    return replace(series, positives=positives, totals=totals)


def _truth(
    base: DailySeries, start: date, effect: float, shape: str, horizon: int, outcome: str
) -> float:
    """What `inject` or `inject_volume` changed on average over the horizon."""
    if effect == 0:
        return 0.0
    weights = _weights(shape, horizon)
    if outcome == VOLUME:  # the average multiplicative change, as the methods report it
        return 100 * (float(np.exp(np.mean(np.log1p(effect / 100 * weights)))) - 1)
    offset = base.index_of(start)
    share = 100 * base.share()[offset : offset + horizon]
    room = share if effect < 0 else 100 - share  # a share stops at 0 and at 100
    changes = np.minimum(abs(effect) * weights, room)[np.isfinite(share)]
    return float(math.copysign(changes.mean(), effect)) if len(changes) else 0.0


def _tier(series: DailySeries, start: date) -> str:
    median = series.median_total(start - timedelta(days=FIT_DAYS), start + timedelta(POST_DAYS - 1))
    return "under 50" if median < 50 else "50-150" if median <= 150 else "over 150"


Row = tuple[str, float | None, float | None, float | None, float | None, bool]


def _estimate(
    treated: DailySeries,
    pool: Mapping[int, DailySeries],
    groups: Mapping[int, Sequence[str]],
    patch_days: Mapping[int, Sequence[date]],
    start: date,
    horizon: int,
    kind: Kind,
    sale_days: frozenset[date],
) -> list[Row]:
    """(method, estimate, lo, hi, p-value, fallback) for interrupted time series and for synthetic
    control as served (falling back to interrupted time series when it would)."""
    own = patch_days.get(treated.appid, ())
    # Steps at the earlier bundles' starts, as the nightly estimates fit them.
    earlier = [b.start for b in _bundles(treated.appid, own) if b.start < start]
    busy = frozenset(own) | sale_days
    its = calibrated_its_effect(treated, start, horizon, earlier, kind, busy_days=busy)
    values = (its.effect, its.lo90, its.hi90) if isinstance(its, ItsResult) else (None, None, None)
    its_row: Row = ("its", *values, None, False)
    synth_row: Row = ("synth", *values, None, True)
    bundle = Bundle(treated.appid, start, ("trial",), True)
    candidates = {a: genre_group(g) for a, g in groups.items() if a in pool}
    group = genre_group(groups[treated.appid])
    chosen = eligible_donors(bundle, group, candidates, patch_days, pool)
    # Synthetic control isn't fitted over another update of the game (rules.own_fit_window_clear).
    clear = not any(first_day_before(start, FIT_DAYS) <= day for day in earlier)
    if clear and len(chosen) >= MIN_DONORS:
        donors = {a: pool[a] for a in chosen}
        fit = synth_effect(treated, donors, start, horizon, kind)
        if isinstance(fit, SynthFit) and fit.fit_ok:
            interval = conformal_interval(treated, donors, start, horizon, kind)
            # Without a range the site serves the fallback instead.
            if not isinstance(interval, NoEstimate):
                p_value = placebo_p_value(treated, donors, start, horizon, kind, fit)
                synth_row = ("synth", fit.effect, *interval, p_value, False)
    return [its_row, synth_row]


@dataclass(frozen=True)
class _Job:
    """One window's trials: both methods at each horizon."""

    index: int
    appid: int
    start: date
    outcome: str
    effect: float
    shape: str
    seed: int


@dataclass(frozen=True, eq=False)
class _World:
    treated: Mapping[int, DailySeries]
    pool: Mapping[int, DailySeries]  # the games it may be compared with (itself left out)
    groups: Mapping[int, Sequence[str]]
    patch_days: Mapping[int, Sequence[date]]
    sale_days: frozenset[date]
    horizons: tuple[int, ...]


def _trials_of(job: _Job, world: _World) -> list[Trial]:
    base = world.treated[job.appid]
    rng = np.random.default_rng([job.seed, job.index])
    kind: Kind = "share" if job.outcome == POSITIVE_SHARE else "volume"
    change = inject if kind == "share" else inject_volume
    hit = change(base, job.start, job.effect, job.shape, rng)
    pool = {a: s for a, s in world.pool.items() if a != job.appid}
    tier = _tier(base, job.start)
    trials: list[Trial] = []
    for number, horizon in enumerate(world.horizons):
        truth = _truth(base, job.start, job.effect, job.shape, horizon, job.outcome)
        spike = volume_spike(hit, job.start, horizon)
        rows = _estimate(
            hit, pool, world.groups, world.patch_days, job.start, horizon, kind, world.sale_days
        )
        for method, estimate, lo, hi, p_value, fallback in rows:
            trials.append(
                Trial(
                    appid=job.appid,
                    start=job.start,
                    effect_pts=job.effect,
                    truth=truth,
                    shape=job.shape,
                    tier=tier,
                    outcome=job.outcome,
                    horizon=horizon,
                    method=method,
                    estimate=estimate,
                    lo90=lo,
                    hi90=hi,
                    p_value=p_value,
                    fallback=fallback,
                    volume_spike=spike,
                    pair=job.index * len(world.horizons) + number,
                )
            )
    return trials


_shared: _World | None = None  # a worker process's own copy


def _start_worker(world: _World) -> None:
    global _shared
    _shared = world


def _work(job: _Job) -> list[Trial]:
    if _shared is None:
        raise RuntimeError("the worker process has no data")
    return _trials_of(job, _shared)


def _run(jobs: Sequence[_Job], world: _World, processes: int) -> list[Trial]:
    if processes <= 1 or len(jobs) < 2:
        return [trial for job in jobs for trial in _trials_of(job, world)]
    trials: list[Trial] = []
    step = max(1, len(jobs) // 10)
    with ProcessPoolExecutor(processes, initializer=_start_worker, initargs=(world,)) as workers:
        for done, rows in enumerate(workers.map(_work, jobs, chunksize=4), start=1):
            trials += rows
            if done % step == 0:
                log.info("benchmark: %d of %d windows", done, len(jobs))
    return trials


def run_trials(
    windows: Sequence[QuietWindow],
    series: Mapping[int, DailySeries],
    donors: Mapping[int, DailySeries],
    groups: Mapping[int, Sequence[str]],
    patch_days: Mapping[int, Sequence[date]],
    *,
    sale_days: frozenset[date],
    effects: Sequence[float] = SHARE_EFFECTS,
    volume_effects: Sequence[float] = VOLUME_EFFECTS,
    shapes: Sequence[str] = SHAPES,
    per_cell: int = 200,
    seed: int,
    horizons: Sequence[int] = (7, 14),
    outcomes: Sequence[str] = (POSITIVE_SHARE, VOLUME),
    processes: int = 1,
) -> list[Trial]:
    """`per_cell` windows drawn (with replacement, seeded) for every outcome, effect and shape;
    both methods at each horizon on the same injected series. An effect of 0 has no shape, and as
    many windows as another effect has over all of them. `donors` are the games `series` may be
    compared with, tracked ones included."""
    rng = np.random.default_rng(seed)
    jobs: list[_Job] = []
    for outcome in outcomes:
        for effect in effects if outcome == POSITIVE_SHARE else volume_effects:
            cells = [(shape, per_cell) for shape in shapes]
            if effect == 0:
                cells = [(NO_SHAPE, per_cell * len(shapes))]
            for shape, count in cells:
                for index in rng.integers(0, len(windows), size=count):
                    window = windows[int(index)]
                    jobs.append(
                        _Job(len(jobs), window.appid, window.start, outcome, effect, shape, seed)
                    )
    world = _World(series, donors, groups, patch_days, sale_days, tuple(horizons))
    return _run(jobs, world, processes)


def untouched_trials(
    windows: Sequence[QuietWindow],
    series: Mapping[int, DailySeries],
    donors: Mapping[int, DailySeries],
    groups: Mapping[int, Sequence[str]],
    patch_days: Mapping[int, Sequence[date]],
    *,
    sale_days: frozenset[date],
    count: int,
    seed: int,
    horizons: Sequence[int] = (7, 14),
    processes: int = 1,
) -> list[Trial]:
    """Both methods at up to `count` of the dates (seeded, each once): no update came out on them
    and nothing is injected, so any interval excluding 0 is a false alarm."""
    order = np.random.default_rng(seed).permutation(len(windows))[:count]
    jobs = [
        _Job(n, windows[i].appid, windows[i].start, POSITIVE_SHARE, 0.0, NO_SHAPE, seed)
        for n, i in enumerate(order)
    ]
    world = _World(series, donors, groups, patch_days, sale_days, tuple(horizons))
    return _run(jobs, world, processes)


def placebo_in_space(
    donors: Mapping[int, DailySeries],
    patch_dates: Sequence[date],
    groups: Mapping[int, Sequence[str]],
    patch_days: Mapping[int, Sequence[date]],
    *,
    seed: int,
    sale_days: frozenset[date],
    horizon: int = POST_DAYS,
    processes: int = 1,
) -> list[Trial]:
    """Both methods on each comparison game that is quiet at a tracked patch's date; no injection,
    so any interval excluding 0 is a false alarm on real data."""
    jobs: list[_Job] = []
    for start in sorted(set(patch_dates)):
        for appid in sorted(donors):
            fitted = first_day_before(start, FIT_DAYS)
            first = fitted - timedelta(days=LINGER_DAYS)
            last = start + timedelta(days=horizon - 1)
            if any(first <= d <= last for d in patch_days.get(appid, ())):
                continue
            if not _clean(donors[appid], fitted, last):
                continue
            jobs.append(_Job(len(jobs), appid, start, POSITIVE_SHARE, 0.0, NO_SHAPE, seed))
    return _run(jobs, _World(donors, donors, groups, patch_days, sale_days, (horizon,)), processes)


def _covers(trial: Trial, value: float) -> bool:
    lo = -math.inf if trial.lo90 is None else trial.lo90
    hi = math.inf if trial.hi90 is None else trial.hi90
    return lo <= value <= hi


def _metrics(trials: Sequence[Trial]) -> Metrics:
    scored = [t for t in trials if t.estimate is not None]
    errors = np.array([t.estimate - t.truth for t in scored if t.estimate is not None])
    effect = trials[0].effect_pts
    excludes = [not _covers(t, 0.0) for t in scored]
    return Metrics(
        truth=float(np.mean([t.truth for t in trials])),
        bias=float(errors.mean()) if len(errors) else None,
        rmse=float(np.sqrt((errors**2).mean())) if len(errors) else None,
        coverage=float(np.mean([_covers(t, t.truth) for t in scored])) if scored else None,
        fpr=float(np.mean(excludes)) if effect == 0 and scored else None,
        power=float(np.mean(excludes)) if effect != 0 and scored else None,
        n=len(scored),
    )


Cell = tuple[str, str, int, float, str]


def summarise(trials: Sequence[Trial]) -> dict[Cell, Metrics]:
    """Metrics per (method, outcome, horizon, effect, shape)."""
    groups: dict[Cell, list[Trial]] = defaultdict(list)
    for t in trials:
        groups[(t.method, t.outcome, t.horizon, t.effect_pts, t.shape)].append(t)
    return {key: _metrics(group) for key, group in sorted(groups.items())}


def choose_default(trials: Sequence[Trial]) -> Choice:
    """ADR-007's rule, on the positive-share trials with an estimate, every tier and horizon
    pooled: coverage of the non-zero effects within 85-95% and a false-alarm rate at 0 of at most
    10% make a method eligible; the eligible one with the lower RMSE is the default; with none,
    interrupted time series, unvalidated."""
    table: dict[str, dict[str, float]] = {}
    for method in sorted({t.method for t in trials}):
        mine = [
            t
            for t in trials
            if t.method == method and t.outcome == POSITIVE_SHARE and t.estimate is not None
        ]
        hits = [t for t in mine if t.effect_pts != 0]
        nulls = [t for t in mine if t.effect_pts == 0]
        errors = [t.estimate - t.truth for t in mine if t.estimate is not None]
        table[method] = {
            "coverage": float(np.mean([_covers(t, t.truth) for t in hits])) if hits else math.nan,
            "fpr": float(np.mean([not _covers(t, 0.0) for t in nulls])) if nulls else math.nan,
            "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else math.nan,
        }
    eligible = [
        m
        for m, row in table.items()
        if COVERAGE_RANGE[0] <= row["coverage"] <= COVERAGE_RANGE[1] and row["fpr"] <= MAX_FPR
    ]
    if not eligible:
        return Choice(
            "its", False, "no method met the rule: interrupted time series, unvalidated", table
        )
    best = min(eligible, key=lambda m: table[m]["rmse"])
    return Choice(best, True, f"eligible: {', '.join(eligible)}; lowest RMSE: {best}", table)


def _fmt(value: float | None, percent: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{100 * value:.0f}%" if percent else f"{value:+.2f}"


Pooled = tuple[int, float | None, float | None, float | None, float | None]


def _pooled(trials: Sequence[Trial]) -> Pooled:
    """(trials with an estimate, bias, RMSE, coverage of the non-zero effects, false alarms at 0),
    every effect, shape, tier and horizon pooled."""
    scored = [t for t in trials if t.estimate is not None]
    errors = np.array([t.estimate - t.truth for t in scored if t.estimate is not None])
    hits = [t for t in scored if t.effect_pts != 0]
    nulls = [t for t in scored if t.effect_pts == 0]
    return (
        len(scored),
        float(errors.mean()) if len(errors) else None,
        float(np.sqrt((errors**2).mean())) if len(errors) else None,
        float(np.mean([_covers(t, t.truth) for t in hits])) if hits else None,
        float(np.mean([not _covers(t, 0.0) for t in nulls])) if nulls else None,
    )


def _shared_section(trials: Sequence[Trial]) -> list[str]:
    """Both methods on the positive-share trials where each has an estimate: the rule uses each
    method's own, and interrupted time series has none where the quiet history is too short."""
    share = [t for t in trials if t.outcome == POSITIVE_SHARE]
    estimated: dict[int, set[str]] = defaultdict(set)
    for t in share:
        if t.estimate is not None:
            estimated[t.pair].add(t.method)
    methods = sorted({t.method for t in share})
    both = {pair for pair, have in estimated.items() if have == set(methods)}
    if len(methods) < 2 or not both:
        return []
    lines = [
        "## Both methods on the same trials",
        "",
        f"The {len(both)} positive-share trials where both methods had an estimate (the rule "
        "above counts each method's own).",
        "",
        "| Method | Trials | Coverage | False alarms at 0 | RMSE (points) |",
        "|---|---|---|---|---|",
    ]
    for method in methods:
        n, _, rmse, coverage, fpr = _pooled(
            [t for t in share if t.method == method and t.pair in both]
        )
        lines.append(
            f"| {method} | {n} | {_fmt(coverage, True)} | {_fmt(fpr, True)} | "
            f"{'-' if rmse is None else f'{rmse:.2f}'} |"
        )
    lines.append("")
    return lines


def _synth_only_section(trials: Sequence[Trial]) -> list[str]:
    """Synthetic control on the positive-share trials where interrupted time series has no range:
    what those windows are served when it is the default."""
    share = [t for t in trials if t.outcome == POSITIVE_SHARE]
    missing = {t.pair for t in share if t.method == "its" and t.estimate is None}
    n, _, rmse, coverage, fpr = _pooled(
        [t for t in share if t.method == "synth" and t.pair in missing]
    )
    if n == 0:
        return []
    return [
        "## Where only synthetic control has a range",
        "",
        "Positive-share trials without enough quiet history to calibrate interrupted time series. "
        "When that is the default, the site serves these windows synthetic control's estimate.",
        "",
        "| Trials | Coverage | False alarms at 0 | RMSE (points) |",
        "|---|---|---|---|",
        f"| {n} | {_fmt(coverage, True)} | {_fmt(fpr, True)} | "
        f"{'-' if rmse is None else f'{rmse:.2f}'} |",
        "",
    ]


def _spike_section(trials: Sequence[Trial], default: str) -> list[str]:
    share = float(np.mean([t.volume_spike for t in trials]))
    lines = [
        "## Windows with a volume spike",
        "",
        f"{100 * share:.0f}% of the trials ran on a window with a volume spike: the site's "
        "`volume_spike` flag, a day in the horizon with reviews 3 SD above the 28 days before "
        "(log scale). Quiet windows avoid patches and Steam's seasonal sales, so these are events "
        "neither list holds: a game's own discount before 30 Sep 2026, an anniversary, an update "
        "the classifier didn't mark as a patch. The rule above pools them, as the nightly "
        "estimates meet them; the table shows how much less a flagged estimate can be trusted. "
        "Bias and RMSE in points (positive share) or percent (volume).",
        "",
        "| Outcome | Method | Volume spike | Trials | Bias | RMSE | Coverage | False alarms at 0 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for outcome in sorted({t.outcome for t in trials}):
        for method in sorted({t.method for t in trials}):
            for spike in (False, True):
                group = [
                    t
                    for t in trials
                    if (t.outcome, t.method, t.volume_spike) == (outcome, method, spike)
                ]
                if not group:
                    continue
                n, bias, rmse, coverage, fpr = _pooled(group)
                lines.append(
                    f"| {outcome.replace('_', ' ').capitalize()} | {method} | "
                    f"{'yes' if spike else 'no'} | {n} | {_fmt(bias)} | "
                    f"{'-' if rmse is None else f'{rmse:.2f}'} | {_fmt(coverage, True)} | "
                    f"{_fmt(fpr, True)} |"
                )
    spikes = spike_verdict(trials, default)
    lines += [
        "",
        _verdict_line(
            "volume-spike windows (Phase 5)", spikes, "spike-window trials at an injected 0"
        ),
        "",
    ]
    return lines


def _verdict_line(where: str, found: Verdict, trials: str) -> str:
    measured = (
        f"no {trials}"
        if found.false_alarms is None
        else f"false alarms on {_fmt(found.false_alarms, True)} of {found.trials} {trials}"
    )
    return (
        f"Causal wording on {where}: {'allowed' if found.allowed else 'blocked'}. The default "
        f"method raised {measured} (allowed: at most {100 * VERDICT_MAX_FPR:.0f}% over at least "
        f"{VERDICT_MIN_TRIALS} trials)."
    )


def _close_section(close: Sequence[Trial], default: str) -> list[str]:
    return [
        "## Soon after another update",
        "",
        "Dates 1 to 13 days after an update of the game, with none on them or in the 14 days "
        "from them, and nothing injected: the site's `close_update` flag. The level before the "
        "date rests on the few days since the last update, so ordinary swings look like effects "
        "more often. Synthetic control isn't possible there, so both methods serve interrupted "
        "time series. These dates aren't in the rule above.",
        "",
        _verdict_line(
            "an update that came 1 to 13 days after another",
            verdict(close, default),
            "trials",
        ),
        "",
    ]


def _awards_section(awards: Sequence[Trial], default: str) -> list[str]:
    seasons = {(t.appid, t.start.year) for t in awards if t.estimate is not None}
    lines = [
        "## After a Steam Awards week",
        "",
        "Dates 1 to 28 days after the week Steam Awards nominations open, when almost every game's "
        "share rises, with no update on them and nothing injected: the site's `after_awards` "
        "flag. The week itself is never counted (ADR-007 amendment 3). The quiet windows hold no "
        "sale, so these dates aren't in the rule above. They come from "
        f"{len(seasons)} Decembers of a game, so neighbouring dates share their reviews.",
        "",
        *_untouched_table(awards),
        "",
        _verdict_line(
            "an update 1 to 28 days after a Steam Awards week", verdict(awards, default), "trials"
        ),
        "",
    ]
    return lines


def _before_awards_section(trials: Sequence[Trial]) -> list[str]:
    cut = [t for t in trials if _loses_days(t.start, t.horizon)]
    seasons = {(t.appid, t.start.year) for t in cut if t.estimate is not None}
    return [
        "## Just before a Steam Awards week",
        "",
        "Dates whose days after run into the week, with no update on them and nothing injected. "
        "The estimate rests on the days left, at least half of them; with fewer there is none. "
        f"They come from {len(seasons)} Novembers of a game.",
        "",
        *_untouched_table(cut),
        "",
    ]


def _untouched_table(trials: Sequence[Trial]) -> list[str]:
    """One row per horizon and method, on dates where nothing was injected."""
    lines = ["| Days | Method | Trials | False alarms | RMSE (points) |", "|---|---|---|---|---|"]
    for horizon in sorted({t.horizon for t in trials}):
        for method in sorted({t.method for t in trials}):
            n, _, rmse, _, fpr = _pooled(
                [t for t in trials if (t.horizon, t.method) == (horizon, method)]
            )
            lines.append(
                f"| {horizon} | {method} | {n} | {_fmt(fpr, True)} | "
                f"{'-' if rmse is None else f'{rmse:.2f}'} |"
            )
    return lines


def _held_out_section(trials: Sequence[Trial]) -> list[str]:
    cutoff = f"{HELD_OUT_FROM.day} {HELD_OUT_FROM:%B %Y}"
    lines = [
        "## Windows no design was chosen on",
        "",
        "The current form of interrupted time series was chosen among four on windows starting "
        f"before {cutoff} (ADR-007 amendment 2). The later ones played no part, so they are the "
        "fairer test. Positive share, every effect, shape and horizon.",
        "",
        "| Windows | Method | Trials | Coverage | False alarms at 0 | RMSE (points) |",
        "|---|---|---|---|---|---|",
    ]
    share = [t for t in trials if t.outcome == POSITIVE_SHARE]
    for label, later in ((f"before {cutoff}", False), (f"from {cutoff}", True)):
        for method in sorted({t.method for t in share}):
            n, _, rmse, coverage, fpr = _pooled(
                [t for t in share if t.method == method and (t.start >= HELD_OUT_FROM) == later]
            )
            lines.append(
                f"| {label} | {method} | {n} | {_fmt(coverage, True)} | {_fmt(fpr, True)} | "
                f"{'-' if rmse is None else f'{rmse:.2f}'} |"
            )
    lines.append("")
    return lines


def _tier_section(trials: Sequence[Trial]) -> list[str]:
    lines = [
        "## By the game's reviews a day",
        "",
        "Positive share, every effect, shape and horizon.",
        "",
        "| Reviews a day | Method | Trials | Coverage | False alarms at 0 | RMSE (points) |",
        "|---|---|---|---|---|---|",
    ]
    share = [t for t in trials if t.outcome == POSITIVE_SHARE]
    for tier in ("under 50", "50-150", "over 150"):
        for method in sorted({t.method for t in share}):
            group = [t for t in share if (t.tier, t.method) == (tier, method)]
            if not group:
                continue
            n, _, rmse, coverage, fpr = _pooled(group)
            lines.append(
                f"| {tier} | {method} | {n} | {_fmt(coverage, True)} | {_fmt(fpr, True)} | "
                f"{'-' if rmse is None else f'{rmse:.2f}'} |"
            )
    lines.append("")
    return lines


def render_benchmark_report(
    choice: Choice,
    trials: Sequence[Trial],
    placebos: Sequence[Trial],
    close: Sequence[Trial],
    awards: Sequence[Trial],
    meta: Mapping[str, object],
    *,
    before_awards: Sequence[Trial] = (),
) -> str:
    lines = [
        "# Phase 4 causal benchmark",
        "",
        "Known effects injected into real quiet stretches of review history (design D12): each",
        "method's error and 90% interval behaviour, measured where the truth is known.",
        "",
        "| Run | |",
        "|---|---|",
        *(f"| {k} | {v} |" for k, v in meta.items()),
        "",
        "## The rule (ADR-007, fixed before the first run)",
        "",
        "Among methods whose 90% intervals contain the injected effect in 85% to 95% of the",
        "positive-share trials (non-zero effects) and whose false-alarm rate at an injected 0",
        "is at most 10%, the default is the one with the lower RMSE. With none, interrupted time",
        "series, and the method note says its intervals weren't validated.",
        "",
        "| Method | Coverage | False alarms at 0 | RMSE (points) |",
        "|---|---|---|---|",
        *(
            f"| {m} | {_fmt(r['coverage'], True)} | {_fmt(r['fpr'], True)} | {r['rmse']:.2f} |"
            for m, r in choice.table.items()
        ),
        "",
        f"Default method: {choice.method} ({choice.reason}).",
        "",
    ]
    lines += _shared_section(trials)
    fallbacks = [t for t in trials if t.method == "synth"]
    if fallbacks:
        rate = np.mean([t.fallback for t in fallbacks])
        lines += [
            f"Synthetic control fell back to interrupted time series in {100 * rate:.0f}% "
            "of its trials (another patch in its fit window, fewer than 5 qualifying "
            "comparison games, or a twin that didn't track).",
            "",
        ]
    its_trials = [t for t in trials if t.method == "its"]
    if its_trials:
        missing = np.mean([t.estimate is None for t in its_trials])
        lines += [
            "Interrupted time series' intervals are calibrated on quiet dates in the game's own "
            f"past (ADR-007 amendment 1); {100 * missing:.0f}% of its trials had no estimate "
            "(too little quiet history to calibrate, or too few reviews).",
            "",
        ]
    if trials:
        lines += _synth_only_section(trials)
        lines += _held_out_section(trials)
        lines += _spike_section(trials, choice.method)
    if close:
        lines += _close_section(close, choice.method)
    if awards:
        lines += _awards_section(awards, choice.method)
    if before_awards:
        lines += _before_awards_section(before_awards)
    if trials:
        lines += _tier_section(trials)
    summary = summarise(trials)
    for outcome in sorted({key[1] for key in summary}):
        unit = "points" if outcome == POSITIVE_SHARE else "percent"
        lines += [
            f"## {outcome.replace('_', ' ').capitalize()} ({unit})",
            "",
            "A range that leaves out 0 is a false alarm at an effect of 0 and a change seen at any "
            "other. The true average is what the effect came to over the horizon: a fading drop "
            "leaves less than a lasting one, and a share stops at 0% and 100%.",
            "",
            "| Method | Horizon | Effect | Shape | True average | n | Bias | RMSE | Coverage | "
            "False alarms | Seen |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for (method, out, horizon, effect, shape), m in summary.items():
            if out != outcome:
                continue
            lines.append(
                f"| {method} | {horizon} | {effect:+g} | {shape} | {_fmt(m.truth)} | {m.n} | "
                f"{_fmt(m.bias)} | {_fmt(m.rmse)} | {_fmt(m.coverage, True)} | "
                f"{_fmt(m.fpr, True)} | {_fmt(m.power, True)} |"
            )
        lines.append("")
    if placebos:
        lines += [
            "## Placebo-in-space (comparison games at real patch dates, no injection)",
            "",
            "| Method | Trials | False alarms |",
            "|---|---|---|",
        ]
        for method in sorted({t.method for t in placebos}):
            mine = [t for t in placebos if t.method == method and t.estimate is not None]
            alarms = np.mean([not _covers(t, 0.0) for t in mine]) if mine else math.nan
            lines.append(f"| {method} | {len(mine)} | {_fmt(float(alarms), True)} |")
        lines.append("")
    lines += [
        "## Limitations",
        "",
        "- The effect-0 trials on tracked games are the placebo-in-time runs: fake patch dates "
        "where none happened.",
        "- Aspect shares among negative reviews use the same interrupted time series but aren't "
        "benchmarked separately; their counts are thinner, so their intervals are wider.",
        "- Patch dates come from a rules classifier (rules-v1): a missed patch can leave a "
        '"quiet" window or a comparison game contaminated.',
        "- Game-specific discounts are known only since 30 Sep 2026; quiet windows avoid Steam's "
        "seasonal sales but not earlier game discounts (the volume-spike table shows their "
        "weight).",
        "- Steam Awards weeks are left out of every fit. There have been three since the history "
        "starts, so how well that works rests on three Decembers.",
        "- Injected effects are level shifts, 7-day ramps or drops and rises that fade within "
        "about a week; real ones can take other shapes.",
        "",
    ]
    return "\n".join(lines)
