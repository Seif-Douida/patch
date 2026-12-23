"""The classification suite (Phase 6 plan Task 9, design D11): the champion student on the test
set, raw texts through `predict_proba` as the nightly scoring stage does, weighted macro-F1 overall
and per language."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from patchpulse.evals.classification_suite import export_gold_test, score_classification
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.snapshot import Snapshot


class FakeScorer:
    """Reads the aspects off the text ("<language>:<aspects>"); `blind` predicts nothing for
    texts in that language."""

    def __init__(self, blind: str | None = None) -> None:
        self.blind = blind

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        rows = []
        for text in texts:
            language, aspects = text.split(":", 1)
            seen = set() if language == self.blind else set(aspects.split("|"))
            rows.append([float(code in seen) for code in ASPECTS])
        return np.asarray(rows, dtype=np.float64)

    def labels(self, probs: NDArray[np.float64]) -> NDArray[np.bool_]:
        return probs >= 0.5


def gold(french_weight: float = 1.0) -> pd.DataFrame:
    rows: list[tuple[int, str, str, str]] = []
    for language in ("english", "french"):
        for n, code in enumerate(ASPECTS):
            rows.append((len(rows) + 1, f"{language}:{code}", language, code))
            if n == 0:
                rows.append((len(rows) + 1, f"{language}:none", language, "none"))
    frame = pd.DataFrame(rows, columns=["review_id", "text", "language", "aspects"])
    return frame.assign(weight=np.where(frame["language"] == "french", french_weight, 1.0))


def test_classification_scores_a_fake_scorer() -> None:
    perfect = score_classification(FakeScorer(), gold())
    blind = score_classification(FakeScorer(blind="french"), gold())

    assert (perfect.macro_f1, perfect.english, perfect.french) == (1.0, 1.0, 1.0)
    assert perfect.n == 2 * (len(ASPECTS) + 1)
    assert blind.english == 1.0
    assert blind.french == 0.0
    # Every aspect: 1 found in English, 1 missed in French: F1 = 2 / 3.
    assert blind.macro_f1 == pytest.approx(2 / 3)


def test_a_review_counts_as_often_as_it_weighs() -> None:
    blind = score_classification(FakeScorer(blind="french"), gold(french_weight=0.5))

    # Every aspect: 1 found, half a review missed: F1 = 2 / 2.5.
    assert blind.macro_f1 == pytest.approx(0.8)


def write_test_set(folder: Path, labels: dict[int, str]) -> None:
    pd.DataFrame(
        {"review_id": [2, 1], "appid": [10, 10], "language": ["french", "english"],
         "group": ["neither", "mods"], "weight": [1.5, 0.2]}
    ).to_csv(folder / "sample.csv", index=False)  # fmt: skip
    pd.DataFrame({"review_id": list(labels), "aspects": list(labels.values())}).to_csv(
        folder / "labels_claude.csv", index=False
    )


def snapshot() -> Snapshot:
    reviews = pd.DataFrame({"review_id": [1, 2, 3], "text": ["[b]Raw[/b] one", "deux", "three"]})
    frame = pd.DataFrame({"appid": [1]})
    return Snapshot(reviews=reviews, games=frame, patches=frame)


def test_the_export_holds_the_test_sets_reviews(tmp_path: Path) -> None:
    write_test_set(tmp_path, {1: "content|mods", 2: "none"})

    test = export_gold_test(tmp_path, snapshot())

    assert test.to_dict("list") == {
        "review_id": [1, 2],
        "text": ["[b]Raw[/b] one", "deux"],  # raw, as the scorer reads it
        "language": ["english", "french"],
        "aspects": ["content|mods", "none"],
        "weight": [0.2, 1.5],
    }


def test_a_review_without_a_label_stops_the_export(tmp_path: Path) -> None:
    write_test_set(tmp_path, {1: "content"})

    with pytest.raises(ValueError, match=r"1 test reviews .*\[2\]"):
        export_gold_test(tmp_path, snapshot())
