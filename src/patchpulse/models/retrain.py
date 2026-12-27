"""`patchpulse-pipeline retrain`: pp-retrain's run (Phase 7 design D5).

1. The data: the training set's and the spot-check's labels, the held-out training reviews, the test
   set, the recent holdout (`retrain_data`), with each review's text from SQL.
2. A new S0, trained as the champion was (`topics_train`): its cuts tuned on the ordinary training
   reviews, each scored by a model that hadn't seen it. That is six trainings, one after another.
3. Both models scored on the same reviews: the recent holdout, the held-out training reviews and the
   test set (reported only; the challenger's scores go into its model.json, where the site reads
   them). The challenger's reviews a second are timed on one thread.
4. The promotion rule (`promotion.decide_promotion`, `config/retrain.yaml`).
5. One MLflow run in `retraining`: ids hashes and counts, versions, the metrics, tags `decision`
   and `execution`; the table, the challenger's drift reference and the result as reports.
   Then the challenger is registered with the `challenger` alias. retrain.yml opens the promotion
   pull request; nothing here touches the champion.

No review text leaves: params are ids hashes and counts, the reports are numbers, and S0 hashes
its n-grams (ADR-021).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path

import mlflow
import numpy as np
from sqlalchemy import Engine
from threadpoolctl import threadpool_limits

from patchpulse.labeling.taxonomy import TAXONOMY_VERSION
from patchpulse.labeling.teachers import load_model_config
from patchpulse.models.artifact import (
    MODEL_FILE,
    Scorer,
    load_scorer,
    new_version,
    read_artifact,
    record_metrics,
    sha256_file,
)
from patchpulse.models.champion import register_challenger
from patchpulse.models.metrics import assessable_macro_f1
from patchpulse.models.promotion import (
    Decision,
    PairedSet,
    PromotionRule,
    RetrainResult,
    decide_promotion,
    recorded_check,
    reference_check,
    render_table,
    result_json,
    with_check,
)
from patchpulse.models.retrain_data import RetrainData, load_retrain_data
from patchpulse.models.s0 import S0Params
from patchpulse.models.split import Split
from patchpulse.models.text import CLEANING_VERSION
from patchpulse.models.topics_train import FOLD_SEED, FOLDS, train_aspect_model
from patchpulse.models.tracking import log_ids_hash, log_report, tracking_run
from patchpulse.models.weighted_scores import AspectScores, recorded_scores, score_aspects
from patchpulse.monitoring.reference import build_reference, write_reference
from patchpulse.monitoring.store import MetricRow, write_metrics
from patchpulse.pipeline.spotcheck import current_labeller

RETRAIN_EXPERIMENT = "retraining"
REPORTS_DIR = Path("reports") / "retrain"
SPEED_REVIEWS = 2000  # timed on one thread, after a short warm-up
EXECUTION_ENV = "CONTAINER_APP_JOB_EXECUTION_NAME"  # set by Container Apps in each execution

log = logging.getLogger(__name__)


class RetrainError(RuntimeError):
    """The data can't make a challenger worth comparing."""


def reviews_per_second(scorer: Scorer, texts: Sequence[str]) -> float:
    sample = list(texts[:SPEED_REVIEWS])
    with threadpool_limits(limits=1):
        scorer.predict_proba(sample[:50])  # warm-up
        started = time.perf_counter()
        scorer.predict_proba(sample)
        elapsed = time.perf_counter() - started
    return len(sample) / max(elapsed, 1e-9)


def _labels(scorer: Scorer, split: Split) -> np.ndarray:
    return scorer.labels(scorer.predict_proba(split.texts))


def _test_scores(scorer: Scorer, data: RetrainData) -> AspectScores | None:
    """How a model does on the test set, as `trainset report` measures the first one; None without
    test reviews."""
    if not data.test.ids:
        return None
    return score_aspects(
        data.test.labels,
        _labels(scorer, data.test),
        weights=data.test_weights,
        groups=data.test_groups,
    )


def labeller_agreement(
    y_true: np.ndarray, predicted: np.ndarray, labellers: Sequence[str], labeller: str
) -> float:
    """Assessable macro-F1 on `labeller`'s rows only (ADR-025); NaN when it has none."""
    rows = np.asarray([name == labeller for name in labellers], dtype=bool)
    if not rows.any():
        return float("nan")
    return assessable_macro_f1(y_true[rows], predicted[rows])


def _check(data: RetrainData) -> None:
    if data.ordinary.sum() < FOLDS:
        raise RetrainError(f"{data.ordinary.sum()} ordinary training reviews; need {FOLDS}")
    if not data.holdout.ids:
        raise RetrainError("no held-out training reviews found")


def run_retrain(
    engine: Engine,
    *,
    champion_dir: Path,
    out_dir: Path,
    today: date,
    rule: PromotionRule,
    clock: Callable[[], datetime],
) -> RetrainResult:
    champion = load_scorer(champion_dir)  # checked first: a bad champion costs no training
    champion_artifact = read_artifact(champion_dir)
    with engine.connect() as connection:
        data = load_retrain_data(connection, today=today)
    _check(data)
    log.info(
        "retrain: %d training labels, %d held out, %d test, %d recent; %d no longer in SQL",
        len(data.train.ids),
        len(data.holdout.ids),
        len(data.test.ids),
        len(data.recent.ids),
        data.missing,
    )

    params = S0Params()
    version = new_version(clock())
    model_dir = out_dir / f"s0-{version}"
    started = time.perf_counter()
    trained = train_aspect_model(
        data.train, scored=data.ordinary, model_dir=model_dir, version=version, params=params
    )
    train_seconds = time.perf_counter() - started
    challenger = load_scorer(model_dir)  # through its checksums, as the jobs image will load it

    held_labels = _labels(challenger, data.holdout)
    held_champion = assessable_macro_f1(data.holdout.labels, _labels(champion, data.holdout))
    held_challenger = assessable_macro_f1(data.holdout.labels, held_labels)
    speed = reviews_per_second(challenger, data.train.texts)
    recent = PairedSet(
        y_true=data.recent.labels,
        champion=_labels(champion, data.recent),
        challenger=_labels(challenger, data.recent),
        languages=data.languages["recent"],
    )
    # The reference's agreement is measured on every review the current labeller labelled that the
    # challenger never trained on: one labeller compared with itself (ADR-025), on thousands of
    # reviews. The recent ones alone are a few dozen, and an alert line drawn from 44 of them raised
    # a false alarm (issue #60, Dec 2026). With none of the labeller's rows a challenger has no
    # reference and is not promoted.
    labeller = current_labeller(load_model_config())
    held_out_by = [*data.recent_labellers, *data.holdout_labellers]
    agreement = labeller_agreement(
        np.vstack([recent.y_true, data.holdout.labels]),
        np.vstack([recent.challenger, held_labels]),
        held_out_by,
        labeller,
    )
    decision = decide_promotion(
        recent,
        holdout_champion=held_champion,
        holdout_challenger=held_challenger,
        reviews_per_second=speed,
        rule=rule,
    )
    decision = with_check(decision, recorded_check(len(data.test.ids)))
    decision = with_check(
        decision, reference_check(agreement, labeller, held_out_by.count(labeller))
    )
    test_champion, test_challenger = _test_scores(champion, data), _test_scores(challenger, data)
    if test_challenger is not None:
        # Into its model.json before it is registered: its pin covers them.
        record_metrics(model_dir, recorded_scores(test_challenger))
    counts = {
        "train": len(data.train.ids),
        "holdout": len(data.holdout.ids),
        "test": len(data.test.ids),
        "recent": len(data.recent.ids),
        "missing": data.missing,
    }
    table = render_table(
        decision,
        champion_version=champion_artifact.version,
        challenger_version=version,
        test_champion=_macro(test_champion),
        test_challenger=_macro(test_challenger),
        counts=counts,
    )

    # The reference stands for ordinary reviews: the picked ones would pass for a drift.
    ordinary = np.flatnonzero(data.ordinary)
    texts = [data.train.texts[i] for i in ordinary]
    probs = challenger.predict_proba(texts)
    reference = build_reference(
        model_version=version,
        languages=[data.languages["train"][i] for i in ordinary],
        lengths=[len(text) for text in texts],
        labels=challenger.labels(probs),
        probs=probs,
        thresholds=np.asarray(challenger.artifact.cuts()),
        ids=[data.train.ids[i] for i in ordinary],
        # The weekly agreement is the spot-check teacher's on new reviews; this one is the same
        # teacher's on held-out ones. 0 when there is none: reference_check then fails.
        holdout_agreement=0.0 if np.isnan(agreement) else agreement,
        teacher_model=labeller,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table_path = REPORTS_DIR / f"{version}.md"
    table_path.write_text(table, encoding="utf-8", newline="\n")
    reference_path = REPORTS_DIR / f"{version}-reference.json"
    write_reference(reference, reference_path)

    metrics: dict[str, float] = {
        "champion.recent_macro_f1": _finite(decision.checks[0].champion),
        "challenger.recent_macro_f1": _finite(decision.checks[0].challenger),
        "champion.holdout_macro_f1": held_champion,
        "challenger.holdout_macro_f1": held_challenger,
        "champion.test_macro_f1": _macro(test_champion),
        "challenger.test_macro_f1": _macro(test_challenger),
        "challenger.reviews_per_second": speed,
        "challenger.train_seconds": train_seconds,
        "challenger.teacher_agreement_macro_f1": reference.teacher_agreement_macro_f1,
        **{f"check.{c.name}": float(c.passed) for c in decision.checks},
    }
    record = {
        "family": "s0",
        "challenger_version": version,
        "champion_version": champion_artifact.version,
        "champion_family": champion_artifact.family,
        "taxonomy_version": TAXONOMY_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "folds": FOLDS,
        "fold_seed": FOLD_SEED,
        "tuned_on": trained.tuned_on,
        "missing": data.missing,
        "today": today.isoformat(),
        **{f"teacher.{name}": n for name, n in data.teachers.items()},
        **{f"rule.{name}": value for name, value in rule.model_dump().items()},
        **{f"file_sha256.{name}": digest for name, digest in trained.artifact.files.items()},
        "word_ngrams": params.word_ngrams,
        "char_ngrams": params.char_ngrams,
        "hash_bits": params.hash_bits,
        "c": params.c,
        "cjk": params.cjk,
    }
    tags = {
        "decision": "promote" if decision.promote else "keep",
        "execution": os.environ.get(EXECUTION_ENV, "local"),
    }
    with tracking_run(
        RETRAIN_EXPERIMENT, params=record, tags=tags, run_name=f"s0-{version}"
    ) as run:
        for name in ("train", "holdout", "test", "recent"):
            log_ids_hash(name, getattr(data, name).ids)
        mlflow.log_metrics({k: v for k, v in metrics.items() if not np.isnan(v)})
        log_report(table_path)
        log_report(reference_path)
        run_id = str(run.info.run_id)

    registered = register_challenger(mlflow.MlflowClient(), model_dir)
    result = RetrainResult(
        version=version,
        decision=decision,
        mlflow_run_id=run_id,
        registered_version=registered,
        model_json_sha256=sha256_file(model_dir / MODEL_FILE),
        table=table,
    )
    result_path = REPORTS_DIR / f"{version}-result.json"
    result_path.write_text(result_json(result), encoding="utf-8", newline="\n")
    log_report(result_path, run_id=run_id)
    client = mlflow.MlflowClient()
    client.set_tag(run_id, "registered_version", str(registered))
    client.set_tag(run_id, "model_json_sha256", result.model_json_sha256)
    _record_decision(engine, decision, today=today, recent=len(data.recent.ids))
    return result


def _record_decision(engine: Engine, decision: Decision, *, today: date, recent: int) -> None:
    """The Monitoring page's last decision (Phase 7 Task 15), with the recent holdout's gain."""
    first = decision.checks[0]
    gain = (
        None
        if first.champion is None or first.challenger is None
        else first.challenger - first.champion
    )
    word = "promote" if decision.promote else "keep"
    row = MetricRow("retrain", f"decision.{word}", "run", today, today, gain, None, None, recent)
    with engine.begin() as connection:
        write_metrics(connection, [row], run_id=None)


def _macro(scores: AspectScores | None) -> float:
    return float("nan") if scores is None else scores.macro_f1


def _finite(value: float | None) -> float:
    return float("nan") if value is None else float(value)
