"""The classification suite (Phase 6 design D11): the champion student on the test set, in CI.

The test set is `data/gold/v2/`: Claude's audited labels, and the weights that make its reviews
stand for ordinary ones. Their raw text goes through the scorer's `predict_proba` and `labels`, as
in the nightly scoring stage, and macro-F1 is weighted as in the model's own report
(`models/weighted_scores.py`), overall and per language, so the champion scores here what its
model.json records. The text travels only inside the encrypted eval bundle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from patchpulse.labeling.gold import CLAUDE_LABELS_FILE, SAMPLE_FILE
from patchpulse.labeling.taxonomy import ASPECTS, parse_aspects
from patchpulse.models.artifact import load_scorer
from patchpulse.models.metrics import weighted_f1
from patchpulse.models.snapshot import Snapshot

GOLD_COLUMNS = ("review_id", "text", "language", "aspects", "weight")
LANGUAGES = ("english", "french")


class AspectScorer(Protocol):
    """What the suite needs of a student: `models.artifact.Scorer` without its record."""

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]: ...

    def labels(self, probs: NDArray[np.float64]) -> NDArray[np.bool_]: ...


def export_gold_test(test_dir: Path, snapshot: Snapshot) -> pd.DataFrame:
    """The test set's reviews by id: raw text, language, labels (`a|b` or `none`) and weight."""
    sample = pd.read_csv(test_dir / SAMPLE_FILE)[["review_id", "language", "weight"]]
    labels = pd.read_csv(test_dir / CLAUDE_LABELS_FILE)[["review_id", "aspects"]]
    texts = snapshot.reviews[["review_id", "text"]]
    test = (
        sample.merge(labels, on="review_id", how="left")
        .merge(texts, on="review_id", how="left")
        .sort_values("review_id", ignore_index=True)
    )
    incomplete = test[test[["aspects", "text"]].isna().any(axis=1)]
    if len(incomplete):
        raise ValueError(
            f"{len(incomplete)} test reviews have no label or text, e.g. "
            f"{incomplete['review_id'].head(3).tolist()}"
        )
    return test[list(GOLD_COLUMNS)]


@dataclass(frozen=True)
class ClassificationScores:
    macro_f1: float
    english: float | None
    french: float | None
    n: int


def score_classification(scorer: AspectScorer, gold: pd.DataFrame) -> ClassificationScores:
    truth = np.array(
        [[code in parse_aspects(cell) for code in ASPECTS] for cell in gold["aspects"]], dtype=bool
    )
    predicted = np.asarray(scorer.labels(scorer.predict_proba([str(t) for t in gold["text"]])))
    weights = gold["weight"].to_numpy(dtype=np.float64)
    languages = np.asarray(gold["language"].astype(str))

    def macro_f1(rows: NDArray[np.bool_]) -> float:
        return float(weighted_f1(truth[rows], predicted[rows], weights[rows]).mean())

    by_language = {
        language: macro_f1(rows) if (rows := languages == language).any() else None
        for language in LANGUAGES
    }
    return ClassificationScores(
        macro_f1=macro_f1(np.ones(len(gold), dtype=bool)),
        english=by_language["english"],
        french=by_language["french"],
        n=len(gold),
    )


def run_classification(model_dir: Path, gold: pd.DataFrame) -> ClassificationScores:
    """The student in `model_dir` on the test set."""
    return score_classification(load_scorer(model_dir), gold)
