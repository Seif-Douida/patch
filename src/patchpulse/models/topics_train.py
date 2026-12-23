"""Trains the aspect model: S0 on the teacher's labels (`trainset train`, and pp-retrain in Azure).

The cuts (from which probability an aspect is given) need reviews the model wasn't trained on, and
enough of the rare aspects. So the random training reviews are split in five: each fifth is scored
by a model trained on everything else, and the cuts are tuned on those scores. The reviews picked
for a rare aspect's words always train and never tune, because they aren't ordinary reviews. The
model that ships is then trained on all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.artifact import ModelArtifact
from patchpulse.models.metrics import prf
from patchpulse.models.s0 import S0Params, save_s0, train_s0
from patchpulse.models.split import Split
from patchpulse.models.thresholds import tune_thresholds

FOLDS = 5
FOLD_SEED = 20261228


@dataclass(frozen=True)
class TrainingResult:
    artifact: ModelArtifact
    tuned_on: int
    f1: NDArray[np.float64]  # per aspect against the teacher, on the reviews that tuned the cuts


def _score_fold(
    data: Split, fold: NDArray[np.intp], k: int, params: S0Params
) -> NDArray[np.float64]:
    train = np.flatnonzero(fold != k)
    model = train_s0([data.texts[i] for i in train], data.labels[train], params=params)
    return model.predict_proba([data.texts[i] for i in np.flatnonzero(fold == k)])


def cross_fit(
    data: Split,
    *,
    scored: NDArray[np.bool_],
    params: S0Params,
    seed: int,
    folds: int = FOLDS,
    jobs: int = 1,
) -> NDArray[np.float64]:
    """The `scored` reviews' probabilities, each from a model that never saw that review."""
    rows = np.flatnonzero(scored)
    if rows.size < folds:
        raise ValueError(f"{rows.size} reviews can't be split into {folds} folds")
    fold = np.full(len(data.texts), -1, dtype=np.intp)
    fold[rows] = np.random.default_rng(seed).permutation(rows.size) % folds
    parts = Parallel(n_jobs=jobs)(delayed(_score_fold)(data, fold, k, params) for k in range(folds))
    probs = np.zeros((len(data.texts), len(ASPECTS)))
    for k, part in enumerate(parts):
        probs[fold == k] = part
    return probs[rows]


def train_aspect_model(
    data: Split,
    *,
    scored: NDArray[np.bool_],
    model_dir: Path,
    version: str,
    params: S0Params | None = None,
    jobs: int = 1,
) -> TrainingResult:
    params = params or S0Params()
    probs = cross_fit(data, scored=scored, params=params, seed=FOLD_SEED, jobs=jobs)
    truth = data.labels[scored]
    cuts = tune_thresholds(truth, probs)
    model = train_s0(data.texts, data.labels, params=params)
    return TrainingResult(
        artifact=save_s0(model, model_dir, thresholds=cuts, version=version),
        tuned_on=len(truth),
        f1=prf(truth, probs >= cuts).f1,
    )
