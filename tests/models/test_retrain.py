"""Phase 7 Task 10: `patchpulse-pipeline retrain` (design D5), against SQL Server and a local
MLflow store with a registry."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pytest
from monitoring_fixtures import SENTINEL_TEXT, add_rows, review_row
from numpy.typing import NDArray
from sqlalchemy import Engine
from toy_reviews import SMALL_S0, toy_reviews

from patchpulse.config import Settings
from patchpulse.db.engine import make_engine
from patchpulse.db.migrate import upgrade_to_head
from patchpulse.labeling.taxonomy import ASPECTS, format_aspects
from patchpulse.models import retrain as retrain_module
from patchpulse.models.artifact import MODEL_FILE, read_artifact, sha256_file
from patchpulse.models.champion import REGISTERED_MODEL
from patchpulse.models.promotion import RetrainResult, load_rule
from patchpulse.models.retrain import RETRAIN_EXPERIMENT, labeller_agreement, run_retrain
from patchpulse.models.s0 import save_s0, train_s0
from patchpulse.monitoring.reference import Reference
from patchpulse.monitoring.store import StoredTeacherLabel, read_metrics, write_teacher_labels
from patchpulse.pipeline.cli import main
from patchpulse.pipeline.spotcheck import is_holdout

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
RULE = load_rule(ROOT / "config" / "retrain.yaml")
TRAINED_AT = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
VERSION = "20261201T030000Z"
CREATED = datetime(2026, 11, 2, 10, 0)
TRAIN, PICKED = range(1, 501), range(501, 601)
HELD, TEST = range(2001, 2151), range(3001, 3101)
SPOT = range(5001, 6001)
EXECUTION = "pp-retrain-x7k2p"
TEACHER = "gemini-decision-2"  # config/models.yaml's spot-check labeller


def aspects_of(row: NDArray[np.bool_]) -> frozenset[str]:
    return frozenset(code for code, on in zip(ASPECTS, row, strict=True) if on)


@dataclass(frozen=True)
class World:
    settings: Settings
    engine: Engine
    champion_dir: Path
    ordinary_n: int  # training reviews drawn at random


@pytest.fixture
def world(
    new_database: Callable[[], Settings], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[World]:
    """A database with labeled reviews, the committed label files, a champion, an MLflow store."""
    settings = new_database()
    engine = make_engine(settings)
    upgrade_to_head(engine)
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "config", tmp_path / "config")  # as the jobs image's /app/config
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("CONTAINER_APP_JOB_EXECUTION_NAME", EXECUTION)
    monkeypatch.setattr(retrain_module, "S0Params", lambda: SMALL_S0)  # six trainings a run

    ids = [*TRAIN, *PICKED, *HELD, *TEST, *SPOT]
    texts, labels = toy_reviews(len(ids), seed=3)
    by_id = dict(zip(ids, zip(texts, labels, strict=True), strict=True))
    add_rows(engine, [review_row(i, CREATED, text=f"{SENTINEL_TEXT} {by_id[i][0]}") for i in ids])

    def cells(numbers: Iterable[int], rest: str) -> str:
        return "".join(f"{i},{format_aspects(aspects_of(by_id[i][1]))},{rest}\n" for i in numbers)

    silver, gold = tmp_path / "data" / "silver" / "v2", tmp_path / "data" / "gold" / "v2"
    silver.mkdir(parents=True)
    gold.mkdir(parents=True)
    (silver / "labels.csv").write_text(
        "review_id,aspects,split,source,model,prompt_hash\n"
        + cells(TRAIN, f"train,random,{TEACHER},h1")
        + cells(PICKED, f"train,words:mods,{TEACHER},h1")
        + cells(HELD, f"holdout,random,{TEACHER},h1"),
        encoding="utf-8",
    )
    (gold / "sample.csv").write_text(
        "review_id,source,group,weight\n"
        + "".join(f"{i},gold,{'lag' if i % 5 == 0 else 'none'},{1 + i % 2}\n" for i in TEST),
        encoding="utf-8",
    )
    (gold / "labels_claude.csv").write_text(
        "review_id,aspects,annotator,guidelines_version\n" + cells(TEST, "claude,v5.4"),
        encoding="utf-8",
    )
    with engine.begin() as connection:
        write_teacher_labels(
            connection,
            [
                StoredTeacherLabel(i, CREATED, TEACHER, "h2", "spotcheck", aspects_of(by_id[i][1]))
                for i in SPOT
            ],
            run_id=1,
        )

    champion_texts, champion_labels = toy_reviews(120, seed=21)
    champion_dir = tmp_path / "champion"
    save_s0(
        train_s0(champion_texts, champion_labels, params=SMALL_S0),
        champion_dir,
        thresholds=np.full(len(ASPECTS), 0.5),
        version="20261013T000000Z",
    )
    ordinary_n = len(TRAIN) + sum(not is_holdout(i) for i in SPOT)
    yield World(settings, engine, champion_dir, ordinary_n)
    engine.dispose()


def retrain(world: World) -> RetrainResult:
    return run_retrain(
        world.engine,
        champion_dir=world.champion_dir,
        out_dir=Path("build/models"),
        today=datetime.now(UTC).date(),
        rule=RULE,
        clock=lambda: TRAINED_AT,
    )


def test_retrain_logs_registers_and_tags_the_decision(world: World) -> None:
    result = retrain(world)

    client = mlflow.MlflowClient()
    run = client.get_run(result.mlflow_run_id)
    assert client.get_experiment(run.info.experiment_id).name == RETRAIN_EXPERIMENT
    assert run.data.tags["decision"] == ("promote" if result.decision.promote else "keep")
    assert run.data.tags["execution"] == EXECUTION
    assert run.data.params["train_n"] == str(world.ordinary_n + len(PICKED))
    assert run.data.params["tuned_on"] == str(world.ordinary_n)
    assert run.data.params["challenger_version"] == VERSION
    assert run.data.params["champion_version"] == "20261013T000000Z"
    for model in ("champion", "challenger"):
        for metric in ("recent_macro_f1", "holdout_macro_f1", "test_macro_f1"):
            assert f"{model}.{metric}" in run.data.metrics
    assert run.data.metrics["challenger.reviews_per_second"] >= RULE.min_reviews_per_second

    alias = client.get_model_version_by_alias(REGISTERED_MODEL, "challenger")
    assert int(alias.version) == result.registered_version
    model_dir = Path("build/models") / f"s0-{VERSION}"
    assert result.model_json_sha256 == sha256_file(model_dir / MODEL_FILE)
    assert result.version == VERSION

    logged = {item.path for item in client.list_artifacts(result.mlflow_run_id)}
    assert {f"{VERSION}.md", f"{VERSION}-reference.json", f"{VERSION}-result.json"} <= logged
    reference = Reference.model_validate_json(
        Path("reports/retrain", f"{VERSION}-reference.json").read_text(encoding="utf-8")
    )
    assert reference.model_version == VERSION
    assert reference.n == world.ordinary_n  # the picked reviews would pass for a drift
    assert result.table == Path("reports/retrain", f"{VERSION}.md").read_text(encoding="utf-8")
    # The Monitoring page's last decision (Task 15): in SQL, with the recent holdout's gain.
    with world.engine.connect() as connection:
        (decision,) = read_metrics(connection, family="retrain")
    word = "promote" if result.decision.promote else "keep"
    assert decision.metric == f"decision.{word}"
    assert decision.scope == "run"
    recent = result.decision.checks[0]
    assert recent.champion is not None
    assert recent.challenger is not None
    assert decision.value == pytest.approx(recent.challenger - recent.champion)


def test_the_registered_challenger_carries_its_test_scores(world: World, tmp_path: Path) -> None:
    """The site reads them from the champion's model.json: the score it shows, and each aspect's
    F1, which keeps the aspects detected less reliably out of the top complaint."""
    result = retrain(world)

    client = mlflow.MlflowClient()
    alias = client.get_model_version_by_alias(REGISTERED_MODEL, "challenger")
    registered = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{REGISTERED_MODEL}/{alias.version}", dst_path=str(tmp_path / "r")
        )
    )
    metrics = read_artifact(registered).metrics
    logged = client.get_run(result.mlflow_run_id).data.metrics
    assert metrics["test_macro_f1"] == pytest.approx(logged["challenger.test_macro_f1"])
    assert metrics["test_macro_f1_low"] <= metrics["test_macro_f1"] <= metrics["test_macro_f1_high"]
    assert {f"test_f1_{code}" for code in ASPECTS} <= set(metrics)
    assert result.model_json_sha256 == sha256_file(registered / MODEL_FILE)
    assert {c.name: c.passed for c in result.decision.checks}["test_scores_recorded"] is True


def test_no_test_reviews_means_no_promotion(world: World) -> None:
    Path("data/gold/v2/sample.csv").write_text("review_id,source,group,weight\n", encoding="utf-8")

    result = retrain(world)

    assert {c.name: c.passed for c in result.decision.checks}["test_scores_recorded"] is False
    assert result.decision.promote is False
    assert read_artifact(Path("build/models") / f"s0-{VERSION}").metrics == {}


def test_retrain_params_and_artifacts_hold_no_text(world: World, tmp_path: Path) -> None:
    result = retrain(world)

    client = mlflow.MlflowClient()
    run = client.get_run(result.mlflow_run_id)
    seen = [*run.data.params.values(), *run.data.tags.values(), *run.data.metrics]
    downloaded = Path(client.download_artifacts(result.mlflow_run_id, "", str(tmp_path / "out")))
    for path in downloaded.rglob("*"):
        if path.is_file():
            seen.append(path.read_text(encoding="utf-8"))
    seen.append((Path("build/models") / f"s0-{VERSION}" / MODEL_FILE).read_text(encoding="utf-8"))

    assert len(seen) > 20
    assert not [value for value in seen if "SENTINEL-REVIEW" in value]
    assert (
        json.loads(Path("reports/retrain", f"{VERSION}-result.json").read_text())["version"]
        == VERSION
    )


def use_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings, **extra: str) -> None:
    for name in list(os.environ):
        if name.startswith("PP_") and name != "PP_TEST_SA_PASSWORD":
            monkeypatch.delenv(name)
    monkeypatch.setenv("PP_DB_HOST", settings.db_host)
    monkeypatch.setenv("PP_DB_NAME", settings.db_name)
    monkeypatch.setenv("PP_DB_USER", settings.db_user)
    monkeypatch.setenv("PP_DB_PASSWORD", settings.db_password.get_secret_value())
    monkeypatch.setenv("PP_DB_TRUST_CERT", "true")
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def test_the_command_exits_0_with_either_decision(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_settings(monkeypatch, world.settings, PP_MODEL_DIR=str(world.champion_dir))
    shutil.copytree(ROOT / "config", Path("config"), dirs_exist_ok=True)

    assert main(["retrain"]) == 0

    out = capsys.readouterr().out
    assert "decision:" in out
    assert "SENTINEL-REVIEW" not in out


def test_the_command_exits_1_when_the_champion_is_missing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, world.settings, PP_MODEL_DIR=str(world.champion_dir / "gone"))
    shutil.copytree(ROOT / "config", Path("config"), dirs_exist_ok=True)

    assert main(["retrain"]) == 1


def read_challenger_reference() -> Reference:
    path = Path("reports/retrain", f"{VERSION}-reference.json")
    return Reference.model_validate_json(path.read_text(encoding="utf-8"))


def test_the_challengers_reference_is_measured_on_the_labellers_rows(world: World) -> None:
    result = retrain(world)

    reference = read_challenger_reference()
    check = result.decision.checks[-1]
    assert reference.teacher_model == TEACHER
    assert (check.name, check.passed) == ("reference_agreement", True)
    assert check.challenger == pytest.approx(reference.teacher_agreement_macro_f1)
    # Every review held out of the training, not the recent weeks' few alone (issue #60).
    recent = sum(is_holdout(i) for i in SPOT)
    assert check.detail == f"on {len(HELD) + recent} held-out labels from {TEACHER}"


def test_no_label_of_the_current_labeller_means_no_promotion(world: World) -> None:
    """ADR-025 (plan decision 6): after a change of labeller its weekly line has no anchor until it
    has labelled some held-out reviews (a 0 would switch the agreement alert off)."""
    with world.engine.begin() as connection:
        connection.exec_driver_sql("UPDATE raw.teacher_label SET model = 'another'")
    labels = Path("data/silver/v2/labels.csv")
    labels.write_text(labels.read_text("utf-8").replace(TEACHER, "another"), "utf-8")

    result = retrain(world)

    assert read_challenger_reference().teacher_agreement_macro_f1 == 0.0
    # The promotion comparison still uses every recent-holdout row, whoever labelled it.
    assert result.decision.checks[0].champion is not None
    check = result.decision.checks[-1]
    assert (check.name, check.passed) == ("reference_agreement", False)
    assert check.detail == f"no held-out labels from {TEACHER}"
    assert result.decision.promote is False


def test_labeller_agreement_uses_only_that_labellers_rows() -> None:
    truth = np.zeros((4, len(ASPECTS)), dtype=bool)
    truth[:, 0] = True
    predicted = truth.copy()
    predicted[2:, 0] = False  # the challenger misses the last two
    labellers = ["a", "a", "b", "b"]

    assert labeller_agreement(truth, predicted, labellers, "a") == pytest.approx(1.0)
    assert labeller_agreement(truth, predicted, labellers, "b") == pytest.approx(0.0)
    assert np.isnan(labeller_agreement(truth, predicted, labellers, "another"))
