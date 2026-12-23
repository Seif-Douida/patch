"""`patchpulse-ml reference build`: the drift reference from the training set's reviews."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models import monitor_cli
from patchpulse.models.split import Split
from patchpulse.monitoring.reference import read_reference

SECRET = "SECRET-REVIEW-TEXT-ref"
RANDOM, PICKED, HELD = range(1, 41), range(41, 51), range(101, 131)


class FakeScorer:
    """Says `performance` for every review."""

    artifact = SimpleNamespace(version="20261227T000000Z", cuts=lambda: [0.5] * len(ASPECTS))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        probs = np.full((len(texts), len(ASPECTS)), 0.1)
        probs[:, ASPECTS.index("performance")] = 0.9
        return probs

    def labels(self, probs: np.ndarray) -> np.ndarray:
        return probs >= 0.5


def test_the_reference_stands_for_ordinary_training_reviews(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = [*RANDOM, *PICKED, *HELD]
    reviews = pd.DataFrame(
        {
            "review_id": ids,
            "text": [f"{SECRET} {i}" for i in ids],
            # The picked reviews are in another language: they must not count.
            "language": ["german" if i in PICKED else "english" for i in ids],
        }
    )
    rows = pd.DataFrame(
        {
            "review_id": ids,
            "split": ["holdout" if i in HELD else "train" for i in ids],
            "source": ["words:mods" if i in PICKED else "random" for i in ids],
            "model": ["gemini-decision-2"] * len(ids),
        }
    )
    truth = np.zeros((len(ids), len(ASPECTS)), dtype=bool)
    truth[:, ASPECTS.index("performance")] = [i not in HELD or i % 2 == 0 for i in ids]
    labelled = rows, Split(ids, [f"{SECRET} {i}" for i in ids], truth)
    monkeypatch.setattr(monitor_cli, "load_snapshot", lambda _: SimpleNamespace(reviews=reviews))
    monkeypatch.setattr(monitor_cli, "labelled_reviews", lambda settings, texts: labelled)
    monkeypatch.setattr(monitor_cli, "load_scorer", lambda champion: FakeScorer())
    out = tmp_path / "reference.json"

    settings = SimpleNamespace(data_dir=tmp_path)
    assert monitor_cli._reference_build(settings, champion=tmp_path, out=out) == 0  # type: ignore[arg-type]

    reference = read_reference(out)
    assert (reference.n, reference.sample_ids) == (len(RANDOM), list(RANDOM))
    assert reference.language_shares["english"] == pytest.approx(1.0)
    assert reference.teacher_model == "gemini-decision-2"
    # Half the held-out reviews are about performance, and the model says all are.
    assert reference.teacher_agreement_macro_f1 == pytest.approx(2 / 3)
    printed = capsys.readouterr().out
    assert "40 ordinary training reviews" in printed
    assert SECRET not in printed
