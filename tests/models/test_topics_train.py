"""The aspect model's training: cuts tuned on reviews the model never saw, then one model on all."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from toy_reviews import SMALL_S0

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models import topics_train
from patchpulse.models.artifact import load_scorer
from patchpulse.models.s0 import S0Model
from patchpulse.models.split import Split
from patchpulse.models.topics_train import TrainingResult, cross_fit, train_aspect_model

WORDS = [f"word{letter}" for letter in "abcdefghijklmno"]


def split(n: int, *, seed: int = 1) -> Split:
    """Each aspect has its own word, so a small model learns them all."""
    rng = np.random.default_rng(seed)
    labels = rng.random((n, len(ASPECTS))) < 0.3
    texts = [
        f"review {i} " + " ".join(w for w, on in zip(WORDS, row, strict=True) if on)
        for i, row in enumerate(labels)
    ]
    return Split(ids=list(range(n)), texts=texts, labels=labels)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, TrainingResult]:
    folder = tmp_path_factory.mktemp("model")
    scored = np.arange(300) < 250
    result = train_aspect_model(
        split(300), scored=scored, model_dir=folder, version="20261223T120000Z", params=SMALL_S0
    )
    return folder, result


class Constant:
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[len(t)] * len(ASPECTS) for t in texts], dtype=float)


def test_no_review_is_scored_by_a_model_that_saw_it(monkeypatch: pytest.MonkeyPatch) -> None:
    data = split(50)
    scored = np.arange(50) < 40  # the other ten were picked for a rare aspect's words
    fits: list[set[str]] = []

    def record(texts: Sequence[str], labels: np.ndarray, **_: object) -> S0Model:
        assert len(texts) == len(labels)
        fits.append(set(texts))
        return S0Model(pipeline=Constant())

    monkeypatch.setattr(topics_train, "train_s0", record)

    probs = cross_fit(data, scored=scored, params=SMALL_S0, folds=5, seed=3)

    assert probs.shape == (40, len(ASPECTS))
    assert probs[:, 0].tolist() == [len(t) for t in data.texts[:40]]  # in the reviews' order
    held = [set(data.texts) - fit for fit in fits]
    assert [len(h) for h in held] == [8] * 5
    assert set().union(*held) == set(data.texts[:40])  # each once; the picked ones always train


def test_cross_fit_needs_a_review_per_fold() -> None:
    with pytest.raises(ValueError, match="folds"):
        cross_fit(split(10), scored=np.arange(10) < 3, params=SMALL_S0, folds=5, seed=1)


def test_the_saved_model_is_the_one_the_nightly_loads(trained: tuple[Path, TrainingResult]) -> None:
    folder, result = trained
    model = load_scorer(folder)
    new = split(100, seed=2)

    given = model.labels(model.predict_proba(new.texts))

    assert (given == new.labels).mean() > 0.95
    assert model.artifact == result.artifact
    assert model.artifact.version == "20261223T120000Z"
    assert result.tuned_on == 250
    assert result.f1.min() > 0.9  # out of fold
