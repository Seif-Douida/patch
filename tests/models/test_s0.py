"""S0, the CPU baseline student (plan Task 11, design D5): TF-IDF and one-vs-rest logistic
regression, trained on invented reviews here."""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pytest
from toy_reviews import SMALL_S0, WORDS, toy_reviews

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models.artifact import load_scorer
from patchpulse.models.s0 import S0_FILE, S0Params, cjk_pieces, save_s0, train_s0

# Invented Chinese reviews, one aspect each: "the server dropped again" and
# "badly optimised, stutters".
CHINESE = {"online_servers": "服务器又掉线了", "performance": "优化太差很卡顿"}


def _blocks(model_pipeline: object) -> dict[str, object]:
    return dict(model_pipeline.named_steps["features"].transformer_list)  # type: ignore[attr-defined]


def _with_chinese(texts: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The toy set and 20 copies of each Chinese review, so the CJK block learns weights."""
    extra = [phrase for phrase in CHINESE.values() for _ in range(20)]
    rows = np.zeros((len(extra), len(ASPECTS)), dtype=bool)
    for k, code in enumerate(CHINESE):
        rows[k * 20 : (k + 1) * 20, ASPECTS.index(code)] = True
    return texts + extra, np.vstack([labels, rows])


def test_cjk_pieces_are_the_characters_and_adjacent_pairs_of_each_run() -> None:
    assert cjk_pieces("服务器") == ["服", "务", "器", "服务", "务器"]


def test_cjk_pieces_cover_kana_and_hangul() -> None:
    assert cjk_pieces("ラグい") == ["ラ", "グ", "い", "ラグ", "グい"]
    assert cjk_pieces("서버") == ["서", "버", "서버"]


def test_cjk_pieces_ignore_other_scripts() -> None:
    assert cjk_pieces("fps drops, Очень 60 \U0001f525") == []


def test_cjk_pieces_never_pair_across_a_break() -> None:
    # A space, Latin letters and a full-width comma each end a run.
    assert cjk_pieces("掉线 卡lag顿\uff0c好") == ["掉", "线", "掉线", "卡", "顿", "好"]


def test_s0_builds_a_cjk_block_unless_switched_off() -> None:
    texts, labels = toy_reviews(200, seed=4)

    assert list(_blocks(train_s0(texts, labels, params=SMALL_S0).pipeline)) == [
        "words",
        "chars",
        "cjk",
    ]
    assert list(
        _blocks(train_s0(texts, labels, params=S0Params(hash_bits=12, cjk=False)).pipeline)
    ) == [
        "words",
        "chars",
    ]


def test_the_cjk_block_sees_only_cjk_text() -> None:
    texts, labels = toy_reviews(200, seed=5)
    cjk = _blocks(train_s0(texts, labels, params=SMALL_S0).pipeline)["cjk"]

    rows = cjk.transform(["服务器", "server down"])  # type: ignore[attr-defined]

    assert rows[0].nnz == 5  # three characters and two pairs
    assert rows[1].nnz == 0


def test_a_saved_s0_with_cjk_pieces_reloads_and_scores_the_same(tmp_path: Path) -> None:
    """A saved model names `cjk_pieces` by its import path: renaming or moving it breaks them."""
    texts, labels = _with_chinese(*toy_reviews(200, seed=6))
    model = train_s0(texts, labels, params=SMALL_S0)
    save_s0(model, tmp_path, thresholds=np.full(len(ASPECTS), 0.5), version="t")
    sample = [*CHINESE.values(), "服务器卡顿", "server down"]

    reloaded = load_scorer(tmp_path)

    np.testing.assert_array_equal(reloaded.predict_proba(sample), model.predict_proba(sample))
    hasher = _blocks(joblib.load(tmp_path / S0_FILE))["cjk"].named_steps["hash"]  # type: ignore[attr-defined]
    assert hasher.analyzer is cjk_pieces


def test_s0_learns_a_toy_multilabel_set() -> None:
    texts, labels = toy_reviews(400, seed=1)
    unseen, truth = toy_reviews(100, seed=2)

    model = train_s0(texts, labels, params=S0Params())
    probs = model.predict_proba(unseen)

    assert probs.shape == (100, len(ASPECTS))
    assert ((probs >= 0.5) == truth).mean() > 0.97


def test_labels_must_cover_the_taxonomy() -> None:
    texts, labels = toy_reviews(40, seed=1)

    with pytest.raises(ValueError, match="15 aspects"):
        train_s0(texts, labels[:, :9])


@pytest.mark.parametrize(
    "params", [SMALL_S0, S0Params(hash_bits=12, cjk=False)], ids=["three-blocks", "champion-shape"]
)
def test_scorer_accepts_odd_reviews(tmp_path: Path, params: S0Params) -> None:
    """Both today's S0 and the shipped two-block champion's shape (word and char blocks only)."""
    texts, labels = toy_reviews(200, seed=3)
    save_s0(
        train_s0(texts, labels, params=params),
        tmp_path,
        thresholds=np.full(len(ASPECTS), 0.5),
        version="t",
    )
    scorer = load_scorer(tmp_path)
    odd = [
        "",
        "   ",
        "\U0001f525\U0001f525\U0001f525\U0001f44d",  # emoji only, written as escapes
        "[h1][b][/b][/h1][list][*][/list][url=https://example.com][/url]",
        "非常好玩的游戏，服务器经常掉线",  # noqa: RUF001 (a Chinese comma, on purpose)
        "Очень тормозит, fps drops " * 400,  # ~10,400 characters, cut to 2,000
        "x" * 8_000,
    ]

    probs = scorer.predict_proba(odd)

    assert probs.shape == (len(odd), len(ASPECTS))
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()
    assert scorer.labels(probs).dtype == bool


def test_a_saved_s0_holds_no_words_from_its_reviews(tmp_path: Path) -> None:
    """ADR-021: S0 hashes its n-grams, so the model file keeps no vocabulary of review phrases."""
    texts, labels = toy_reviews(400, seed=7)
    save_s0(
        train_s0(texts, labels, params=SMALL_S0),
        tmp_path,
        thresholds=np.full(len(ASPECTS), 0.5),
        version="t",
    )

    unpacked = pickle.dumps(joblib.load(tmp_path / S0_FILE))

    words = {word for phrases in WORDS.values() for phrase in phrases for word in phrase.split()}
    found = sorted(word for word in words if len(word) > 3 and word.encode() in unpacked)
    assert found == []
