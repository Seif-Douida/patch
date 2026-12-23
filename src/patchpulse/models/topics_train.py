"""Topics v2's model: S0 with the 15 topics, trained on Decision 2's labels.

The cuts (from which probability a topic is given) need reviews the model wasn't trained on, and
enough of the rare topics. So the random training reviews are split in five: each fifth is scored
by a model trained on everything else, and the cuts are tuned on those scores. The reviews picked
for a rare topic's words always train and never tune, because they aren't ordinary reviews. The
model that ships is then trained on all of them.

The folder it writes has no `model.json`: the site's code only takes the old topics until the
release that switches everything over, which adds that record.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray

from patchpulse.labeling.topics_v2 import TOPICS
from patchpulse.models.artifact import sha256_file
from patchpulse.models.metrics import prf
from patchpulse.models.s0 import S0_FILE, S0Model, S0Params, train_s0
from patchpulse.models.split import Split
from patchpulse.models.thresholds import tune_thresholds

CUTS_FILE = "cuts.json"
FOLDS = 5
FOLD_SEED = 20261228


@dataclass(frozen=True)
class TopicsModel:
    model: S0Model
    cuts: NDArray[np.float64]

    def labels(self, texts: Sequence[str]) -> NDArray[np.bool_]:
        return self.model.predict_proba(texts) >= self.cuts


@dataclass(frozen=True)
class TrainingResult:
    tuned_on: int
    f1: NDArray[np.float64]  # per topic against Decision 2, on the reviews that tuned the cuts


def _score_fold(
    data: Split, fold: NDArray[np.intp], k: int, params: S0Params
) -> NDArray[np.float64]:
    train = np.flatnonzero(fold != k)
    texts = [data.texts[i] for i in train]
    model = train_s0(texts, data.labels[train], params=params, aspects=TOPICS)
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
    probs = np.zeros((len(data.texts), len(TOPICS)))
    for k, part in enumerate(parts):
        probs[fold == k] = part
    return probs[rows]


def train_topics_model(
    data: Split,
    *,
    scored: NDArray[np.bool_],
    model_dir: Path,
    params: S0Params | None = None,
    jobs: int = 1,
) -> TrainingResult:
    params = params or S0Params()
    probs = cross_fit(data, scored=scored, params=params, seed=FOLD_SEED, jobs=jobs)
    truth = data.labels[scored]
    cuts = tune_thresholds(truth, probs)
    model = train_s0(data.texts, data.labels, params=params, aspects=TOPICS)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.pipeline, model_dir / S0_FILE, compress=3)
    record = {
        "cuts": dict(zip(TOPICS, cuts.tolist(), strict=True)),
        "sha256": sha256_file(model_dir / S0_FILE),
    }
    (model_dir / CUTS_FILE).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return TrainingResult(tuned_on=len(truth), f1=prf(truth, probs >= cuts).f1)


def load_topics_model(model_dir: Path) -> TopicsModel:
    """Only our own files: a joblib file can run code when opened, so its checksum comes first."""
    path = model_dir / CUTS_FILE
    if not path.exists():
        raise FileNotFoundError("run patchpulse-ml trainset train first")
    record = json.loads(path.read_text("utf-8"))
    if tuple(record["cuts"]) != TOPICS:
        raise ValueError("the saved model's topics aren't the current ones")
    if sha256_file(model_dir / S0_FILE) != record["sha256"]:
        raise ValueError("the saved model doesn't match its checksum")
    return TopicsModel(
        model=S0Model(pipeline=joblib.load(model_dir / S0_FILE)),
        cuts=np.array(list(record["cuts"].values()), dtype=np.float64),
    )
