"""The test set's scores: each review counts for the ordinary reviews it stands for."""

from __future__ import annotations

import numpy as np
import pytest

from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models import weighted_scores
from patchpulse.models.weighted_scores import recorded_scores, score_aspects

MODS = ASPECTS.index("mods")


@pytest.fixture(autouse=True)
def few_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weighted_scores, "SCORE_SAMPLES", 50)


def _matrix(on: list[bool]) -> np.ndarray:
    out = np.zeros((len(on), len(ASPECTS)), dtype=bool)
    out[:, MODS] = on
    return out


def test_a_heavy_miss_costs_more_than_a_light_one() -> None:
    truth = _matrix([True, True, False, False])
    given = _matrix([True, False, False, False])
    groups = np.array(["mods", "neither", "neither", "neither"])

    light = score_aspects(truth, given, weights=np.array([9.0, 1, 5, 5]), groups=groups)
    heavy = score_aspects(truth, given, weights=np.array([1.0, 9, 5, 5]), groups=groups)

    assert light.f1[MODS] == pytest.approx(2 * 9 / (9 + 10))
    assert heavy.f1[MODS] == pytest.approx(2 * 1 / (1 + 10))
    assert light.share[MODS] == pytest.approx(10 / 20)
    assert light.support[MODS] == 2
    assert light.macro_f1 == pytest.approx(light.f1.mean())
    assert light.low[MODS] <= light.f1[MODS] <= light.high[MODS]


def test_the_recorded_scores_are_what_the_site_reads() -> None:
    truth = np.tile(np.eye(len(ASPECTS), dtype=bool), (4, 1))
    n = len(truth)

    scores = recorded_scores(
        score_aspects(truth, truth, weights=np.ones(n), groups=np.array(["neither"] * n))
    )

    assert scores["test_macro_f1"] == 1.0
    assert set(scores) == {
        "test_macro_f1",
        "test_macro_f1_low",
        "test_macro_f1_high",
        *(f"test_f1_{code}" for code in ASPECTS),
    }
