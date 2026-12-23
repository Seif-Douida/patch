"""Topics v2's S0: cuts tuned on reviews the model never saw, then one model on everything."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pytest

from patchpulse.labeling.topics_v2 import TOPICS
from patchpulse.models import topics_train
from patchpulse.models.s0 import S0_FILE, S0Model, S0Params
from patchpulse.models.split import Split
from patchpulse.models.topics_train import (
    TrainingResult,
    cross_fit,
    load_topics_model,
    train_topics_model,
)

WORDS = [f"word{letter}" for letter in "abcdefghijklmno"]
SMALL = S0Params(hash_bits=12)


def split(n: int, *, seed: int = 1) -> Split:
    """Each topic has its own word, so a small model learns them all."""
    rng = np.random.default_rng(seed)
    labels = rng.random((n, len(TOPICS))) < 0.3
    texts = [
        f"review {i} " + " ".join(w for w, on in zip(WORDS, row, strict=True) if on)
        for i, row in enumerate(labels)
    ]
    return Split(ids=list(range(n)), texts=texts, labels=labels)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, TrainingResult]:
    folder = tmp_path_factory.mktemp("model")
    scored = np.arange(300) < 250
    return folder, train_topics_model(split(300), scored=scored, model_dir=folder, params=SMALL)


@pytest.fixture
def copy(trained: tuple[Path, TrainingResult], tmp_path: Path) -> Path:
    return Path(shutil.copytree(trained[0], tmp_path / "copy"))


class Constant:
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[len(t)] * len(TOPICS) for t in texts], dtype=float)


def test_no_review_is_scored_by_a_model_that_saw_it(monkeypatch: pytest.MonkeyPatch) -> None:
    data = split(50)
    scored = np.arange(50) < 40  # the other ten were picked for a rare topic's words
    fits: list[set[str]] = []

    def record(texts: Sequence[str], labels: np.ndarray, **_: object) -> S0Model:
        assert len(texts) == len(labels)
        fits.append(set(texts))
        return S0Model(pipeline=Constant())

    monkeypatch.setattr(topics_train, "train_s0", record)

    probs = cross_fit(data, scored=scored, params=SMALL, folds=5, seed=3)

    assert probs.shape == (40, len(TOPICS))
    assert probs[:, 0].tolist() == [len(t) for t in data.texts[:40]]  # in the reviews' order
    held = [set(data.texts) - fit for fit in fits]
    assert [len(h) for h in held] == [8] * 5
    assert set().union(*held) == set(data.texts[:40])  # each once; the picked ones always train


def test_cross_fit_needs_a_review_per_fold() -> None:
    with pytest.raises(ValueError, match="folds"):
        cross_fit(split(10), scored=np.arange(10) < 3, params=SMALL, folds=5, seed=1)


def test_the_saved_model_finds_the_topics_of_new_reviews(
    trained: tuple[Path, TrainingResult],
) -> None:
    folder, result = trained
    model = load_topics_model(folder)
    new = split(100, seed=2)
    given = model.labels(new.texts)
    assert (given == new.labels).mean() > 0.95
    assert model.cuts.shape == (len(TOPICS),)
    assert result.tuned_on == 250
    assert result.f1.min() > 0.9  # out of fold


def test_a_model_for_other_topics_is_refused(copy: Path) -> None:
    record = copy / topics_train.CUTS_FILE
    record.write_text(record.read_text("utf-8").replace("access_drm", "platform"), encoding="utf-8")

    with pytest.raises(ValueError, match="topics"):
        load_topics_model(copy)


def test_a_changed_model_file_is_refused_before_it_is_opened(copy: Path) -> None:
    joblib.dump("something else", copy / S0_FILE)

    with pytest.raises(ValueError, match="checksum"):
        load_topics_model(copy)
