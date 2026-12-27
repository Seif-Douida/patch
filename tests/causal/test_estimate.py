"""Both methods put together for a patch: rows, flags, fallbacks and fingerprints (design D2-D7)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from causal_fixtures import (
    DONORS,
    FIRST,
    PATCH_DAY,
    TREATED,
    day,
    steady,
    world,
)

from patchpulse.causal import estimate
from patchpulse.causal.bundles import Bundle, Patch
from patchpulse.causal.estimate import (
    EFFECTS_VERSION,
    EffectInputs,
    Estimate,
    EstimateKey,
    GameInfo,
    Method,
    Sample,
    bundles_to_estimate,
    estimate_bundle,
    fingerprint,
    flags_for,
    volume_spike,
)
from patchpulse.causal.its import POSITIVE_SHARE, VOLUME, aspect_outcome
from patchpulse.causal.series import DailySeries

BUNDLE = Bundle(TREATED, PATCH_DAY, ("p1",), True)


def assert_clean(rows: list[Estimate]) -> None:
    for row in rows:
        for value in (row.effect, row.lo90, row.hi90, row.p_value, row.pre_fit_rmse):
            assert value is None or math.isfinite(value), row
        if row.effect is None:
            assert row.reason, row
        assert row.version == EFFECTS_VERSION
        assert len(row.fingerprint) == 64


def find(
    rows: list[Estimate],
    outcome: str,
    method: Method,
    horizon: int = 14,
    sample: Sample = Sample.ALL,
) -> Estimate:
    matches = [
        r
        for r in rows
        if (r.outcome, r.method, r.horizon, r.sample) == (outcome, method, horizon, sample)
    ]
    assert len(matches) == 1, [(r.outcome, r.method, r.horizon, r.sample) for r in rows]
    return matches[0]


def uneven_world() -> EffectInputs:
    """The world with a number of reviews that varies from day to day, at the same share. With the
    same number every day the error of the volume and topic estimates is rounding alone, which some
    processors round to exactly 0: no quiet date is left, and no estimate."""
    own = world().series[TREATED]
    extra = np.random.default_rng(8).integers(0, 30, len(own.totals))
    positives = own.positives + np.round(extra * own.positives / own.totals).astype(np.int64)
    return world(treated=replace(own, totals=own.totals + extra, positives=positives))


def test_a_full_bundle_gets_every_row() -> None:
    rows = estimate_bundle(BUNDLE, uneven_world())

    assert_clean(rows)
    # Per horizon: ITS for share, volume, one aspect and established players; synth for share and
    # volume.
    assert len(rows) == 12
    its = find(rows, POSITIVE_SHARE, Method.ITS)
    synth = find(rows, POSITIVE_SHARE, Method.SYNTH)
    # The world's shared drift rises 1.8 points above its own trend in the 14 days after the
    # patch: interrupted time series can't tell that from the patch (ADR-007), but its calibrated
    # interval still holds the planted -5; synthetic control sees the drift in the donors.
    assert its.lo90 is not None
    assert its.hi90 is not None
    assert its.lo90 <= -5.0 <= its.hi90
    assert synth.effect == pytest.approx(-5.0, abs=2.5)
    assert synth.lo90 is not None
    assert synth.hi90 is not None
    assert synth.p_value is not None
    assert len(synth.donors) >= 1
    assert find(rows, aspect_outcome("performance"), Method.ITS).effect is not None
    assert find(rows, POSITIVE_SHARE, Method.ITS, sample=Sample.ESTABLISHED).effect is not None
    assert {r.key for r in rows} == {
        (r.bundle_id, r.outcome, r.sample, r.horizon, r.method) for r in rows
    }


def test_one_outcome_alone_gives_the_same_rows() -> None:
    whole = [row for row in estimate_bundle(BUNDLE, world()) if row.outcome == POSITIVE_SHARE]

    assert estimate_bundle(BUNDLE, world(), outcomes={POSITIVE_SHARE}) == whole


def test_estimates_handle_odd_series() -> None:
    gaps = steady(TREATED, seed=1, shift=-0.05)
    totals, positives = gaps.totals.copy(), gaps.positives.copy()
    totals[::9], positives[::9] = 0, 0  # days with no reviews
    holey = replace(gaps, totals=totals, positives=positives)
    assert find(estimate_bundle(BUNDLE, world(treated=holey)), POSITIVE_SHARE, Method.ITS).effect

    one_missing = steady(DONORS[0], per_day=60, seed=5)
    observed = one_missing.observed.copy()
    observed[(day(-3) - FIRST).days] = False  # a comparison game's day not fetched
    five = {a: steady(a, per_day=60, seed=a) for a in DONORS[1:5]}
    five[DONORS[0]] = replace(one_missing, observed=observed)
    rows = estimate_bundle(BUNDLE, world(donors=five))
    assert "too few comparison games" in (find(rows, POSITIVE_SHARE, Method.SYNTH).reason or "")

    launched = steady(TREATED, first=PATCH_DAY - timedelta(days=20), days=40)
    rows = estimate_bundle(BUNDLE, world(treated=launched))
    assert find(rows, POSITIVE_SHARE, Method.ITS).reason == "pre-period under 21 days with reviews"
    assert find(rows, POSITIVE_SHARE, Method.SYNTH).effect is None

    from_day_one = steady(TREATED, first=PATCH_DAY, days=40)
    rows = estimate_bundle(BUNDLE, world(treated=from_day_one))
    assert find(rows, POSITIVE_SHARE, Method.ITS).effect is None
    assert_clean(rows)

    assert estimate_bundle(BUNDLE, world(last_day=PATCH_DAY + timedelta(days=3))) == []

    perfect = steady(TREATED, seed=1)
    all_positive = replace(perfect, positives=perfect.totals.copy())
    assert_clean(estimate_bundle(BUNDLE, world(treated=all_positive)))

    thin = steady(TREATED, per_day=8, seed=1)
    rows = estimate_bundle(BUNDLE, world(treated=thin))
    assert (
        find(rows, POSITIVE_SHARE, Method.ITS).reason == "too few reviews (median under 10 a day)"
    )
    assert_clean(rows)


def test_each_flag() -> None:
    def flags(**kwargs: object) -> frozenset[str]:
        return flags_for(BUNDLE, 14, world(**kwargs))  # type: ignore[arg-type]

    assert "confounded" in flags(sale_days=frozenset({day(-3)}))
    assert "confounded" in flags(sale_days=frozenset({day(3)}))
    assert "confounded" not in flags(sale_days=frozenset({day(-4)}))
    assert "confounded" in flags(discounts={TREATED: frozenset({day(1)})})
    assert "discounts_unknown" in flags(known_from=day(-2))
    assert "discounts_unknown" not in flags(known_from=day(-3))

    spiky = steady(TREATED, seed=1)
    totals, positives = spiky.totals.copy(), spiky.positives.copy()
    totals[(day(2) - FIRST).days] *= 5
    positives[(day(2) - FIRST).days] *= 5
    assert "volume_spike" in flags(treated=replace(spiky, totals=totals, positives=positives))
    assert "volume_spike" not in flags()

    rows = estimate_bundle(BUNDLE, world(treated=steady(TREATED, per_day=15, seed=1)))
    assert "binned" in find(rows, POSITIVE_SHARE, Method.ITS).flags


def test_an_update_shortly_before_flags_a_close_update() -> None:
    def close(*offsets: int, appid: int = TREATED) -> bool:
        patches = [Patch("p1", TREATED, PATCH_DAY)]
        patches += [Patch(f"o{o}", appid, day(o)) for o in offsets]
        by_game = {a: [p for p in patches if p.appid == a] for a in (TREATED, appid)}
        return "close_update" in flags_for(BUNDLE, 14, replace(world(), patches=by_game))

    assert not close()
    assert close(-1)
    assert close(-13)
    assert not close(-14)
    assert not close(3)  # the bundle's own later patches
    assert not close(-5, appid=DONORS[0])  # another game's
    # The day of the last patch before counts, not its bundle's first day.
    assert close(-16, -12)


def test_volume_spike_is_a_day_three_sds_above_the_month_before() -> None:
    def jumped(series: DailySeries, offset: int, factor: float) -> DailySeries:
        totals, positives = series.totals.copy(), series.positives.copy()
        i = series.index_of(day(offset))
        totals[i], positives[i] = int(totals[i] * factor), int(positives[i] * factor)
        return replace(series, totals=totals, positives=positives)

    base = steady(TREATED, seed=1)

    assert not volume_spike(base, PATCH_DAY, 14)
    assert volume_spike(jumped(base, 2, 5), PATCH_DAY, 14)
    assert volume_spike(jumped(base, 2, 5), PATCH_DAY, 7)
    assert not volume_spike(jumped(base, 10, 5), PATCH_DAY, 7)  # after the horizon
    assert not volume_spike(jumped(base, 2, 0.2), PATCH_DAY, 14)  # a drop isn't a spike
    late = steady(TREATED, first=PATCH_DAY - timedelta(days=5), days=40, seed=1)
    assert not volume_spike(jumped(late, 2, 5), PATCH_DAY, 14)  # under 7 days before


def test_synth_falls_back_with_its_reason() -> None:
    earlier = [Patch("p0", TREATED, day(-10)), Patch("p1", TREATED, PATCH_DAY)]
    rows = estimate_bundle(BUNDLE, world(patches=earlier))
    synth = find(rows, POSITIVE_SHARE, Method.SYNTH)
    assert synth.effect is None
    assert synth.reason == "the game had another patch in the 28 days before"
    assert find(rows, POSITIVE_SHARE, Method.ITS).effect is not None

    four = {a: steady(a, per_day=60, seed=a) for a in DONORS[:4]}
    rows = estimate_bundle(BUNDLE, world(donors=four))
    assert find(rows, POSITIVE_SHARE, Method.SYNTH).reason == (
        "too few comparison games without their own patch (4 of 5 needed)"
    )

    own = steady(TREATED, seed=1)
    weekly = 0.10 * np.sin(2 * np.pi * np.arange(len(own.totals)) / 7)
    patterned = replace(
        own, positives=np.round(np.clip(own.share() + weekly, 0, 1) * own.totals).astype(np.int64)
    )
    rows = estimate_bundle(BUNDLE, world(treated=patterned))
    assert find(rows, POSITIVE_SHARE, Method.SYNTH).reason == (
        "the comparison games didn't track the game before the patch"
    )


def test_a_game_only_shown_is_never_a_comparison_game() -> None:
    # Role `tracked` (the games added on 2026-12-22): shown and estimated, never compared with.
    # Path of Exile 2 posts few of its patches on Steam, so it would look patch-free.
    base = world()
    shown = 999
    common = steady(shown, per_day=60, share=0.75, seed=5)

    def rows(role: str) -> list[Estimate]:
        games = {**base.games, shown: GameInfo(shown, ("Action",), role)}
        return estimate_bundle(
            BUNDLE, replace(base, games=games, series={**base.series, shown: common})
        )

    assert [r.fingerprint for r in rows("tracked")] == [
        r.fingerprint for r in estimate_bundle(BUNDLE, base)
    ]
    assert [r.fingerprint for r in rows("both")] != [r.fingerprint for r in rows("tracked")]


def test_seven_day_synth_waits_for_the_comparison_games_fourteen_days() -> None:
    def night(last: date) -> EffectInputs:
        """The inputs a night reads: every series ends at the last complete day."""

        def cut(series: DailySeries) -> DailySeries:
            part = series.span(series.first_day, last)
            assert part is not None
            return part

        full = world()
        return replace(
            full,
            series={a: cut(s) for a, s in full.series.items()},
            established={a: cut(s) for a, s in full.established.items()},
            aspects={a: {c: cut(s) for c, s in m.items()} for a, m in full.aspects.items()},
            donors={a: cut(s) for a, s in full.donors.items()},
            last_complete_day=last,
        )

    waiting = [
        find(estimate_bundle(BUNDLE, night(day(n))), POSITIVE_SHARE, Method.SYNTH, 7)
        for n in (8, 9)
    ]

    assert {row.effect for row in waiting} == {None}
    assert {row.reason for row in waiting} == {
        "the comparison games are checked over the 14 days after the patch, which end on "
        "17 Jun 2026"
    }
    assert waiting[0].fingerprint == waiting[1].fingerprint  # not recomputed every night
    ready = find(estimate_bundle(BUNDLE, night(day(13))), POSITIVE_SHARE, Method.SYNTH, 7)
    assert ready.effect is not None
    assert ready.fingerprint != waiting[0].fingerprint


def test_fourteen_days_only_when_allowed_and_complete() -> None:
    def horizons(rows: list[Estimate]) -> set[int]:
        return {r.horizon for r in rows}

    assert horizons(estimate_bundle(BUNDLE, world())) == {7, 14}
    assert horizons(estimate_bundle(replace(BUNDLE, allow_14=False), world())) == {7}
    assert horizons(estimate_bundle(BUNDLE, world(last_day=PATCH_DAY + timedelta(days=10)))) == {7}


def test_fingerprint_is_the_same_in_every_process() -> None:
    # Each night is a new process, and a set's order follows that process's string hashing.
    code = (
        "from patchpulse.causal.estimate import fingerprint; print(fingerprint('k', "
        "frozenset({'confounded', 'discounts_unknown', 'volume_spike'}), "
        "('p1', frozenset({'binned', 'volume_spike'}))))"
    )
    prints = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in range(1, 7)
    }

    assert len(prints) == 1


def test_fingerprint_changes_with_any_input_and_the_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = fingerprint(np.arange(5), "share", 14)

    assert fingerprint(np.arange(5), "share", 14) == base
    assert fingerprint(np.arange(1, 6), "share", 14) != base
    assert fingerprint(np.arange(5), "share", 7) != base
    monkeypatch.setattr(estimate, "EFFECTS_VERSION", "e0")
    assert fingerprint(np.arange(5), "share", 14) != base


def test_rows_follow_their_own_window() -> None:
    series = steady(TREATED, seed=1, shift=-0.05)
    rows = {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, world(treated=series))}

    def changed(offset: int) -> DailySeries:
        positives = series.positives.copy()
        positives[(day(offset) - FIRST).days] -= 1
        return replace(series, positives=positives)

    inside = {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, world(treated=changed(-5)))}
    outside = {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, world(treated=changed(20)))}
    key = EstimateKey(BUNDLE.bundle_id, POSITIVE_SHARE, Sample.ALL, 14, Method.ITS)
    assert inside[key] != rows[key]
    assert outside[key] == rows[key]  # 20 days after is past the 14-day horizon


def test_its_fingerprint_covers_the_calibration_history() -> None:
    series = steady(TREATED, seed=1, shift=-0.05)
    key = EstimateKey(BUNDLE.bundle_id, POSITIVE_SHARE, Sample.ALL, 14, Method.ITS)
    base = {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, world(treated=series))}
    positives = series.positives.copy()
    positives[(day(-140) - FIRST).days] -= 1
    early = world(treated=replace(series, positives=positives))
    sale = world(treated=series, sale_days=frozenset({day(-100)}))

    # Both are long before the 56-day pre-period, inside the placebo dates' history.
    assert {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, early)}[key] != base[key]
    assert {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, sale)}[key] != base[key]


def test_bundles_to_estimate_skips_unchanged() -> None:
    inputs = world()
    stored = {r.key: r.fingerprint for r in estimate_bundle(BUNDLE, inputs)}

    assert bundles_to_estimate(inputs, stored) == []
    assert bundles_to_estimate(inputs, {}) == [BUNDLE]
    older = {k: v for k, v in stored.items() if k[3] == 7}
    assert bundles_to_estimate(inputs, older) == [BUNDLE]  # the 14-day rows are new


def test_volume_rows_are_percent_changes() -> None:
    rows = estimate_bundle(BUNDLE, uneven_world())

    volume = find(rows, VOLUME, Method.ITS)
    assert volume.effect is not None
    assert abs(volume.effect) < 15  # volume didn't change in this world


def test_an_update_after_an_awards_week_is_flagged() -> None:
    def flagged(start: date) -> bool:
        return "after_awards" in flags_for(Bundle(TREATED, start, ("p1",), True), 7, world())

    assert flagged(date(2025, 12, 12))
    assert not flagged(date(2025, 12, 30))
    assert not flagged(PATCH_DAY)


def test_an_awards_week_isnt_a_volume_spike() -> None:
    first, days = date(2025, 10, 1), 80
    totals = np.full(days, 100, dtype=np.int64)
    for k in range(8):
        totals[(date(2025, 11, 24) - first).days + k] = 900
    series = DailySeries(TREATED, first, totals // 2, totals, np.ones(days, dtype=bool))
    jump = series.totals.copy()
    jump[series.index_of(date(2025, 12, 7))] = 400
    jumped = replace(series, totals=jump)

    assert not volume_spike(series, date(2025, 11, 20), 7)  # the week falls in its horizon
    # Hidden before by the week's own peak in the days before.
    assert volume_spike(jumped, date(2025, 12, 5), 7)


def test_the_fingerprint_covers_the_days_an_awards_week_adds() -> None:
    # A year before the start plus 28 days lands after the week of 2025: 8 more days are read.
    start = date(2026, 12, 15)
    first = date(2025, 10, 1)
    days = (date(2026, 12, 31) - first).days + 1
    base = steady(TREATED, first=first, days=days, seed=3)
    bundle = Bundle(TREATED, start, ("p1",), True)

    def print_of(changed: date | None) -> str:
        series = base
        if changed is not None:
            positives = base.positives.copy()
            positives[base.index_of(changed)] -= 5
            series = replace(base, positives=positives)
        inputs = replace(
            world(treated=series, patches=[Patch("p1", TREATED, start)]),
            last_complete_day=date(2026, 12, 31),
        )
        return find(estimate_bundle(bundle, inputs), POSITIVE_SHARE, Method.ITS, 7).fingerprint

    earliest = date(2025, 11, 10)  # 28 days outside the week before 16 December 2025
    assert print_of(earliest) != print_of(None)
    assert print_of(earliest - timedelta(days=1)) == print_of(None)
