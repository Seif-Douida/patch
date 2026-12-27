"""The retrain's data (Phase 7 design D5, plan Task 9), from git and SQL only.

- **Train:** the training set's labels (`data/silver/v2/labels.csv`: ids and labels, no text) plus
  the teacher spot-check's outside the recent holdout (`raw.teacher_label`). `ordinary` marks the
  reviews drawn at random, which tune the cuts; the ones picked for a rare aspect's words only
  train.
- **Holdout:** the training set's held-out reviews, labeled by the same teacher and never trained
  on: what guards a promotion against a step back.
- **Test:** Claude's labels (`data/gold/v2/`) with the weights that stand for ordinary reviews;
  reported only.
- **Recent:** the spot-check's holdout fifth (`is_holdout`) labeled in the last 8 weeks: what a
  promotion is decided on.

A spot-check label never trains when its review is in the test set or the holdout. Each review's
text is its latest version in `raw.steam_review`, cleaned by the scorer as usual; a review no
longer there is dropped and counted. Runs in the jobs image: no pandas.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Connection, bindparam, text

from patchpulse.labeling.taxonomy import ASPECTS, parse_aspects
from patchpulse.models.split import Split
from patchpulse.monitoring.store import read_teacher_labels
from patchpulse.pipeline.spotcheck import is_holdout

TRAINING_LABELS = Path("data") / "silver" / "v2" / "labels.csv"  # `patchpulse-ml trainset export`
TEST_DIR = Path("data") / "gold" / "v2"  # `patchpulse-ml testset`
RANDOM = "random"  # the training file's `source` for a review drawn at random (silver_v2.RANDOM)
RECENT_WEEKS = 8
_ID_BATCH = 1_000

_LATEST = """
SELECT r.recommendation_id, r.language, r.review_text
FROM raw.steam_review AS r
WHERE r.recommendation_id IN :ids
  AND NOT EXISTS (
      SELECT 1 FROM raw.steam_review AS newer
      WHERE newer.recommendation_id = r.recommendation_id
        AND newer.timestamp_updated > r.timestamp_updated)
"""


@dataclass(frozen=True)
class RetrainData:
    train: Split
    ordinary: NDArray[np.bool_]  # which training reviews were drawn at random
    holdout: Split
    test: Split
    test_weights: NDArray[np.float64]
    test_groups: NDArray[np.str_]
    recent: Split
    languages: dict[str, list[str]]  # split name -> each review's language, in the split's order
    missing: int  # labeled reviews no longer in SQL, dropped
    teachers: dict[str, int]  # training labels per teacher model
    recent_labellers: list[str]  # each recent row's teacher model, in `recent`'s order
    holdout_labellers: list[str]  # the same for the held-out training reviews


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _texts(connection: Connection, ids: Sequence[int]) -> dict[int, tuple[str, str]]:
    """Review id -> (language, text) of its latest version."""
    statement = text(_LATEST).bindparams(bindparam("ids", expanding=True))
    found: dict[int, tuple[str, str]] = {}
    unique = sorted(set(ids))
    for start in range(0, len(unique), _ID_BATCH):
        chunk = unique[start : start + _ID_BATCH]
        for rid, language, body in connection.execute(statement, {"ids": chunk}).all():
            found[int(rid)] = (str(language), str(body))
    return found


def _split(
    labeled: Sequence[tuple[int, frozenset[str]]], texts: Mapping[int, tuple[str, str]]
) -> tuple[Split, list[str]]:
    kept = [(rid, aspects) for rid, aspects in labeled if rid in texts]
    labels = np.array([[code in aspects for code in ASPECTS] for _, aspects in kept], dtype=bool)
    split = Split(
        ids=[rid for rid, _ in kept],
        texts=[texts[rid][1] for rid, _ in kept],
        labels=labels.reshape(len(kept), len(ASPECTS)),
    )
    return split, [texts[rid][0] for rid, _ in kept]


def load_retrain_data(
    connection: Connection,
    *,
    today: date,
    training_labels: Path = TRAINING_LABELS,
    test_dir: Path = TEST_DIR,
) -> RetrainData:
    rows = _read_csv(training_labels)
    labeled = {int(r["review_id"]): parse_aspects(r["aspects"]) for r in rows}
    holdout = sorted(int(r["review_id"]) for r in rows if r["split"] == "holdout")
    train = {i: aspects for i, aspects in labeled.items() if i not in set(holdout)}
    labelled_by = {int(r["review_id"]): r["model"] for r in rows}
    ordinary = {int(r["review_id"]) for r in rows if r["source"] == RANDOM}
    teachers = Counter(r["model"] for r in rows if r["split"] == "train")

    sample = {int(r["review_id"]): r for r in _read_csv(test_dir / "sample.csv")}
    claude = {
        int(r["review_id"]): parse_aspects(r["aspects"])
        for r in _read_csv(test_dir / "labels_claude.csv")
    }

    # An edited review can be drawn as new, whichever set its older version is in.
    reserved = {*holdout, *sample}
    for label in read_teacher_labels(connection, source="spotcheck"):
        rid = label.recommendation_id
        if rid not in reserved and not is_holdout(rid):
            train[rid] = label.aspects
            ordinary.add(rid)
            teachers[label.model] += 1
    since = datetime.combine(today - timedelta(weeks=RECENT_WEEKS), time())
    recent = {
        label.recommendation_id: label
        for label in read_teacher_labels(connection, source="spotcheck", since=since)
        if is_holdout(label.recommendation_id)
    }

    named = {
        "train": sorted(train.items()),
        "holdout": [(i, labeled[i]) for i in holdout],
        "test": [(i, claude[i]) for i in sorted(sample)],
        "recent": [(i, label.aspects) for i, label in sorted(recent.items())],
    }
    wanted = {rid for labels in named.values() for rid, _ in labels}
    texts = _texts(connection, sorted(wanted))
    splits = {name: _split(labels, texts) for name, labels in named.items()}
    test = splits["test"][0]
    return RetrainData(
        train=splits["train"][0],
        ordinary=np.array([i in ordinary for i in splits["train"][0].ids], dtype=bool),
        holdout=splits["holdout"][0],
        test=test,
        test_weights=np.array([float(sample[i]["weight"]) for i in test.ids]),
        test_groups=np.array([sample[i]["group"] for i in test.ids], dtype=str),
        recent=splits["recent"][0],
        languages={name: langs for name, (_, langs) in splits.items()},
        missing=len(wanted - set(texts)),
        teachers=dict(sorted(teachers.items())),
        recent_labellers=[recent[i].model for i in splits["recent"][0].ids],
        holdout_labellers=[labelled_by[i] for i in splits["holdout"][0].ids],
    )
