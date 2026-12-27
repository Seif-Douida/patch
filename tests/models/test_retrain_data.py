"""Phase 7 Task 9: the retrain's data, from the committed label files and SQL (design D5)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from monitoring_fixtures import SENTINEL_TEXT, add_rows, review_row
from sqlalchemy import Engine

from patchpulse.labeling import silver_v2
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.models import trainset_cli
from patchpulse.models.retrain_data import (
    RANDOM,
    RECENT_WEEKS,
    TRAINING_LABELS,
    RetrainData,
    load_retrain_data,
)
from patchpulse.monitoring.store import StoredTeacherLabel, write_teacher_labels
from patchpulse.pipeline.spotcheck import is_holdout

TODAY = date(2026, 12, 2)
CREATED = datetime(2026, 11, 20, 10, 0)
TEACHER = "gemini-decision-2"


def test_the_names_are_the_training_commands_own() -> None:
    # Repeated in retrain_data because those modules need pandas, which the jobs image leaves out.
    assert (RANDOM, TRAINING_LABELS) == (silver_v2.RANDOM, trainset_cli.LABELS)


def write_training(path: Path, rows: Sequence[tuple[int, str, str, str]]) -> None:
    lines = [f"{i},{aspects},{split},{source},{TEACHER},h1" for i, aspects, split, source in rows]
    path.write_text(
        "\n".join(["review_id,aspects,split,source,model,prompt_hash", *lines]) + "\n", "utf-8"
    )


def write_test_set(path: Path, rows: Sequence[tuple[int, str, str, float]]) -> None:
    path.mkdir()
    sample = [f"{i},gold,{group},{weight}" for i, _, group, weight in rows]
    labels = [f"{i},{aspects},claude,v5.4" for i, aspects, _, _ in rows]
    (path / "sample.csv").write_text(
        "\n".join(["review_id,source,group,weight", *sample]) + "\n", "utf-8"
    )
    (path / "labels_claude.csv").write_text(
        "\n".join(["review_id,aspects,annotator,guidelines_version", *labels]) + "\n", "utf-8"
    )


def load(
    engine: Engine,
    tmp_path: Path,
    *,
    training: Sequence[tuple[int, str, str, str]] = (),
    test: Sequence[tuple[int, str, str, float]] = (),
) -> RetrainData:
    write_training(tmp_path / "labels.csv", training)
    write_test_set(tmp_path / "gold", test)
    with engine.connect() as connection:
        return load_retrain_data(
            connection,
            today=TODAY,
            training_labels=tmp_path / "labels.csv",
            test_dir=tmp_path / "gold",
        )


def seed(engine: Engine, ids: Sequence[int], spot: Sequence[int] = (), **label: Any) -> None:
    """Reviews in SQL, and spot-check labels (content) for the `spot` ones."""
    add_rows(engine, [review_row(i, CREATED, text=f"{SENTINEL_TEXT} {i}") for i in ids])
    models = label.get("models") or [TEACHER] * len(spot)
    labels = [
        StoredTeacherLabel(i, CREATED, model, "h2", "spotcheck", frozenset({"content"}))
        for i, model in zip(spot, models, strict=True)
    ]
    with engine.begin() as connection:
        write_teacher_labels(connection, labels, run_id=7)


@pytest.mark.integration
def test_training_joins_the_committed_labels_and_the_spotchecks(
    migrated_engine: Engine, tmp_path: Path
) -> None:
    spot = list(range(1000, 1100))
    seed(migrated_engine, [1, 2, 3, 4, *spot], spot)

    data = load(
        migrated_engine,
        tmp_path,
        training=[
            (1, "performance", "train", "random"),
            (2, "none", "train", "words:mods"),
            (3, "content", "holdout", "random"),
        ],
        test=[(4, "enjoyment", "none", 2.5)],
    )

    spot_train = [i for i in spot if not is_holdout(i)]
    assert data.train.ids == [1, 2, *spot_train]
    assert data.train.labels[0, ASPECTS.index("performance")]
    assert not data.train.labels[1].any()
    assert data.train.texts[0].startswith("SENTINEL-REVIEW")
    # Only reviews drawn at random tune the cuts and stand for ordinary reviews.
    assert data.ordinary.tolist() == [True, False, *[True] * len(spot_train)]
    assert data.teachers == {TEACHER: 2 + len(spot_train)}
    assert data.holdout.ids == [3]
    assert data.holdout_labellers == [TEACHER]
    assert data.holdout.labels[0, ASPECTS.index("content")]


@pytest.mark.integration
def test_the_test_set_comes_with_its_weights(migrated_engine: Engine, tmp_path: Path) -> None:
    seed(migrated_engine, [10, 11, 12])

    data = load(
        migrated_engine,
        tmp_path,
        test=[
            (12, "performance", "lag", 0.25),
            (10, "none", "none", 3.0),
            (99, "mods", "none", 3.0),  # no longer in SQL
        ],
    )

    assert data.test.ids == [10, 12]
    np.testing.assert_allclose(data.test_weights, [3.0, 0.25])
    assert data.test_groups.tolist() == ["none", "lag"]
    assert data.test.labels[1, ASPECTS.index("performance")]
    assert data.languages["test"] == ["english"] * 2  # SQL's


@pytest.mark.integration
def test_a_spotcheck_label_never_trains_on_a_reserved_review(
    migrated_engine: Engine, tmp_path: Path
) -> None:
    # An edited review can be drawn as new, while its older version is in the test set.
    test, held, fresh = [i for i in range(3000, 3100) if not is_holdout(i)][:3]
    seed(migrated_engine, [test, held, fresh], [test, held, fresh])

    data = load(
        migrated_engine,
        tmp_path,
        training=[(held, "none", "holdout", "random")],
        test=[(test, "none", "none", 1.0)],
    )

    assert data.train.ids == [fresh]


@pytest.mark.integration
def test_the_recent_set_is_the_last_eight_weeks_holdout(
    migrated_engine: Engine, tmp_path: Path
) -> None:
    holdout = [i for i in range(2000, 2400) if is_holdout(i)][:6]
    seed(migrated_engine, holdout, holdout, models=[*[TEACHER] * 4, "another", "another"])
    old = TODAY - timedelta(weeks=RECENT_WEEKS, days=1)
    with migrated_engine.begin() as connection:
        connection.exec_driver_sql(
            f"UPDATE raw.teacher_label SET created_at = '{old:%Y-%m-%d} 03:00:00' "
            f"WHERE recommendation_id = {holdout[0]}"
        )

    data = load(migrated_engine, tmp_path)

    assert data.recent.ids == holdout[1:]
    assert data.languages["recent"] == ["english"] * 5
    assert data.recent_labellers == [TEACHER] * 3 + ["another"] * 2  # ADR-025: whose label each is


@pytest.mark.integration
def test_a_review_missing_from_sql_is_counted_not_fatal(
    migrated_engine: Engine, tmp_path: Path
) -> None:
    seed(migrated_engine, [1])

    data = load(
        migrated_engine,
        tmp_path,
        training=[
            (1, "performance", "train", "random"),
            (99, "content", "train", "random"),
        ],
    )

    assert data.train.ids == [1]
    assert data.ordinary.tolist() == [True]
    assert data.missing == 1
