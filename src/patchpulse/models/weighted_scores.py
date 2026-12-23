"""How well labels match Claude's on the test set, weighted back to ordinary reviews.

The test set holds more reviews of the rare aspects than ordinary reviews do (`data/gold/v2/`, rules
in `labeling/gold_v2.py`), so every score weighs each review by what it stands for. NumPy only:
the jobs image scores a retrained model with it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.metrics import stratified_bootstrap_ci, weighted_f1

SCORE_SEED = 20261226
SCORE_SAMPLES = 2000


@dataclass(frozen=True)
class AspectScores:
    """Per aspect, in the taxonomy's order, and their mean."""

    support: NDArray[np.int64]  # test reviews Claude gave the aspect
    share: NDArray[np.float64]  # of ordinary reviews
    f1: NDArray[np.float64]
    low: NDArray[np.float64]  # the 95% interval, resampled within each group
    high: NDArray[np.float64]
    macro_f1: float
    macro_low: float
    macro_high: float


def score_aspects(
    truth: NDArray[np.bool_],
    given: NDArray[np.bool_],
    *,
    weights: NDArray[np.float64],
    groups: NDArray[np.str_],
) -> AspectScores:
    """`groups` are what the test set's reviews were drawn by: each is resampled on its own."""

    def interval(columns: slice) -> tuple[float, float]:
        def score(rows: NDArray[np.intp]) -> float:
            picked = truth[rows, columns], given[rows, columns]
            return float(weighted_f1(*picked, weights[rows]).mean())

        return stratified_bootstrap_ci(score, groups, samples=SCORE_SAMPLES, seed=SCORE_SEED)

    ends = np.array([interval(slice(n, n + 1)) for n in range(len(ASPECTS))])
    macro_low, macro_high = interval(slice(None))
    f1 = weighted_f1(truth, given, weights)
    return AspectScores(
        support=truth.sum(axis=0),
        share=weights @ truth / weights.sum(),
        f1=f1,
        low=ends[:, 0],
        high=ends[:, 1],
        macro_f1=float(f1.mean()),
        macro_low=macro_low,
        macro_high=macro_high,
    )


def recorded_scores(scores: AspectScores) -> dict[str, float]:
    """What a model's model.json carries (`artifact.record_metrics`): the site shows the macro-F1,
    and each aspect's F1 marks the aspects detected less reliably."""
    return {
        "test_macro_f1": scores.macro_f1,
        "test_macro_f1_low": scores.macro_low,
        "test_macro_f1_high": scores.macro_high,
        **{f"test_f1_{code}": float(f1) for code, f1 in zip(ASPECTS, scores.f1, strict=True)},
    }
