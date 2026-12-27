"""Who reviewed against how they felt (design D8, spec §9.3): a shift-share split of a change in the
positive share between a baseline window and a window, across playtime-at-review buckets.

total = composition + within + interaction, exactly:
- composition, sum of (w1 - w0) s0: different groups reviewing, each feeling as before;
- within, sum of w0 (s1 - s0): the same mix of groups, feeling differently;
- interaction, sum of (w1 - w0)(s1 - s0).
w is a bucket's share of the reviews and s its positive share, in points. A bucket empty on one
side takes the other side's share, so its arrival or departure counts as composition only.
Each part comes with its sampling error (reviews drawn at random: multinomial buckets, binomial
positives). Real weeks differ by more than that; `ordinary` says by how much.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from patchpulse.causal.series import FloatArray

# fact_review.playtime_bucket's values, plus reviews whose playtime Steam didn't send.
BUCKETS = ("lt_2h", "2h_10h", "10h_50h", "50h_200h", "200h_plus", "unknown")
BucketCounts = Mapping[str, tuple[int, int]]  # bucket -> (positive reviews, reviews)
PARTS = ("total", "composition", "within", "interaction")


@dataclass(frozen=True)
class Decomposition:
    total: float
    composition: float
    within: float
    interaction: float
    errors: dict[str, float]  # each part's sampling standard error, in points
    baseline_n: int
    window_n: int


def _shares(counts: BucketCounts, buckets: list[str]) -> tuple[FloatArray, FloatArray]:
    """(positive share, reviews) per bucket; the share of an empty bucket is NaN."""
    positives = np.array([counts.get(b, (0, 0))[0] for b in buckets], dtype=np.float64)
    totals = np.array([counts.get(b, (0, 0))[1] for b in buckets], dtype=np.float64)
    shares = np.divide(positives, totals, out=np.full(len(buckets), np.nan), where=totals > 0)
    return shares, totals


def _variance(
    mix: FloatArray, share: FloatArray, n: float, by_mix: FloatArray, by_share: FloatArray
) -> float:
    """The delta-method variance one period brings to a part, from the part's derivatives by the
    period's mix (multinomial over its `n` reviews) and by its shares (binomial per bucket)."""
    spread = float(mix @ by_mix**2 - (mix @ by_mix) ** 2) / n
    seen = mix > 0
    noise = by_share[seen] ** 2 * share[seen] * (1 - share[seen]) / (mix[seen] * n)
    return max(0.0, spread) + float(noise.sum())


def decompose(baseline: BucketCounts, window: BucketCounts) -> Decomposition:
    buckets = list(BUCKETS) + sorted((set(baseline) | set(window)) - set(BUCKETS))
    raw0, n0 = _shares(baseline, buckets)
    raw1, n1 = _shares(window, buckets)
    if n0.sum() == 0:
        raise ValueError("no reviews in the baseline window")
    if n1.sum() == 0:
        raise ValueError("no reviews in the window")
    w0, w1 = n0 / n0.sum(), n1 / n1.sum()
    s0 = np.nan_to_num(np.where(n0 > 0, raw0, raw1))
    s1 = np.where(n1 > 0, np.nan_to_num(raw1), s0)
    moved, felt = w1 - w0, s1 - s0
    # Each part's derivatives by the window's mix, the baseline's mix, and their shares.
    zero = np.zeros(len(buckets))
    slopes = {
        "total": (s1, -s0, w1, -w0),
        "composition": (s0, -s0, zero, moved),
        "within": (zero, felt, w0, -w0),
        "interaction": (felt, -felt, moved, -moved),
    }
    errors = {}
    for part, (by_w1, by_w0, by_s1, by_s0) in slopes.items():
        # A bucket empty on one side has the other side's share, so its noise too.
        on_1 = np.where(n1 > 0, by_s1, 0.0) + np.where(n0 > 0, 0.0, by_s0)
        on_0 = np.where(n0 > 0, by_s0, 0.0) + np.where(n1 > 0, 0.0, by_s1)
        variance = _variance(w1, s1, float(n1.sum()), by_w1, on_1)
        variance += _variance(w0, s0, float(n0.sum()), by_w0, on_0)
        errors[part] = 100 * float(np.sqrt(variance))
    composition = 100 * float(moved @ s0)
    within = 100 * float(w0 @ felt)
    interaction = 100 * float(moved @ felt)
    return Decomposition(
        total=composition + within + interaction,
        composition=composition,
        within=within,
        interaction=interaction,
        errors=errors,
        baseline_n=int(n0.sum()),
        window_n=int(n1.sum()),
    )
