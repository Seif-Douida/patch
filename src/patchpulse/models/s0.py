"""S0, the CPU baseline student (plan Task 11, design D5).

TF-IDF on three blocks of features, then one logistic regression per aspect with balanced class
weights:

- word 1-2-grams;
- character 3-5-grams within word boundaries (`char_wb`);
- 1- and 2-character pieces of Chinese, Japanese and Korean text (`cjk_pieces`, ADR-026).

The first two suit languages written with spaces, and read Chinese and Japanese poorly: an
unspaced sentence is one "word", and 3-5-grams never isolate the 2-character words those languages
are mostly made of. The third block does, and is empty for every other script. Texts are cleaned
with the shared `clean_texts` before both training and scoring, so the two always see the same
input.

The n-grams are hashed into 2^hash_bits buckets (`HashingVectorizer`), so the saved model holds no
vocabulary: no word or phrase from a review is in it, only numbers per bucket (ADR-021). On gold
dev that cost nothing against a 500k-term vocabulary (0.647 vs 0.627 macro-F1, within noise).

scikit-learn, joblib and NumPy only (the `scoring` group), so the jobs image can score with it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.artifact import ModelArtifact, write_artifact
from patchpulse.models.text import clean_texts

S0_FILE = "s0.joblib"
# Runs of Han (and extension A), hiragana, katakana and hangul syllables, as ADR-026 tested.
_CJK_RUN = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]+")


@dataclass(frozen=True)
class S0Params:
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (3, 5)
    hash_bits: int = 18  # 2^18 buckets per analyzer: 2^20 scored no better on dev, 2.3x larger
    c: float = 4.0  # inverse regularisation strength of each logistic regression
    max_iter: int = 1_000
    cjk: bool = True  # the third block, of `cjk_pieces` (ADR-026)


@dataclass(frozen=True)
class S0Model:
    pipeline: Any  # scikit-learn has no type information
    params: S0Params = field(default_factory=S0Params)

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        if not texts:
            return np.zeros((0, len(ASPECTS)))
        return np.asarray(self.pipeline.predict_proba(clean_texts(texts)), dtype=np.float64)


def cjk_pieces(text: str) -> list[str]:
    """Every character, then every adjacent pair, of each run of CJK characters; nothing else.

    Saved models refer to this function by its import path, `patchpulse.models.s0.cjk_pieces`:
    renaming or moving it makes every model trained with it fail to load.
    """
    pieces: list[str] = []
    for run in _CJK_RUN.findall(text):
        pieces.extend(run)
        pieces.extend(run[i : i + 2] for i in range(len(run) - 1))
    return pieces


def _hashed(
    analyzer: str | Callable[[str], list[str]], ngrams: tuple[int, int], bits: int
) -> Pipeline:
    """Counts of hashed n-grams, then TF-IDF weights: no vocabulary is kept."""
    return Pipeline(
        [
            (
                "hash",
                HashingVectorizer(
                    analyzer=analyzer,
                    ngram_range=ngrams,
                    n_features=2**bits,
                    alternate_sign=False,
                    norm=None,
                    dtype=np.float32,
                ),
            ),
            ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ]
    )


def _pipeline(params: S0Params) -> Pipeline:
    blocks = [
        ("words", _hashed("word", params.word_ngrams, params.hash_bits)),
        ("chars", _hashed("char_wb", params.char_ngrams, params.hash_bits)),
    ]
    if params.cjk:
        # A callable analyzer makes its own pieces: ngram_range stays at the default, (1, 1).
        blocks.append(("cjk", _hashed(cjk_pieces, (1, 1), params.hash_bits)))
    features = FeatureUnion(blocks)
    head = OneVsRestClassifier(
        LogisticRegression(
            C=params.c, class_weight="balanced", solver="liblinear", max_iter=params.max_iter
        )
    )
    return Pipeline([("features", features), ("head", head)])


def train_s0(
    texts: Sequence[str],
    labels: ArrayLike,
    *,
    params: S0Params | None = None,
    aspects: Sequence[str] = ASPECTS,
) -> S0Model:
    """Fit on raw review texts and a (reviews, aspects) boolean label matrix."""
    params = params or S0Params()
    y = np.asarray(labels, dtype=bool)
    if y.ndim != 2 or y.shape[1] != len(aspects):
        raise ValueError(f"labels need one column for each of the {len(aspects)} aspects")
    if y.shape[0] != len(texts):
        raise ValueError("one label row per text")
    pipeline = _pipeline(params).fit(clean_texts(texts), y.astype(np.int8))
    return S0Model(pipeline=pipeline, params=params)


def save_s0(
    model: S0Model, model_dir: Path, *, thresholds: ArrayLike, version: str
) -> ModelArtifact:
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.pipeline, model_dir / S0_FILE, compress=3)
    return write_artifact(
        model_dir, family="s0", version=version, thresholds=thresholds, files=[S0_FILE]
    )


class S0Scorer:
    """S0 with its tuned thresholds: the `Scorer` the scoring stage uses."""

    def __init__(self, model: S0Model, artifact: ModelArtifact) -> None:
        self.model = model
        self.artifact = artifact
        self._cuts = artifact.cuts()

    @classmethod
    def load(cls, model_dir: Path, artifact: ModelArtifact) -> S0Scorer:
        """Only after `read_artifact` has checked every checksum (see `load_scorer`)."""
        return cls(S0Model(pipeline=joblib.load(model_dir / S0_FILE)), artifact)

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float64]:
        return self.model.predict_proba(texts)

    def labels(self, probs: NDArray[np.float64]) -> NDArray[np.bool_]:
        return np.asarray(probs, dtype=np.float64) >= self._cuts
