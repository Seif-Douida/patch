"""The champion and the review encoder baked into the jobs image at deploy (Phase 2 plan Task 16,
design D8; Phase 3 plan Task 13).

deploy.yml downloads the versions `models/champion.yaml` and `config/retrieval.yaml` pin, refusing
either on a checksum mismatch, and builds them into the jobs image; the image pins code and models
together, so a rollback restores all of them. Each download needs only the tracking URI, which
reaches its step through its environment.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from image_groups import hidden_modules, image_groups, run_with_only

ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD = "Download the champion model"
ENCODER = "Download the review encoder"


def deploy() -> dict[Any, Any]:
    workflow: dict[Any, Any] = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    )
    return workflow


def build_steps() -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = deploy()["jobs"]["build"]["steps"]
    return steps


def index_of(steps: list[dict[str, Any]], *, name: str = "", uses: str = "") -> int:
    (index,) = [
        i
        for i, step in enumerate(steps)
        if (name and step.get("name") == name) or (uses and step.get("uses", "").startswith(uses))
    ]
    return index


def test_deploy_downloads_the_champion_before_building_the_jobs_image() -> None:
    workflow = deploy()
    assert workflow["jobs"]["build"]["environment"] == "production"
    # PyYAML reads the `on:` key as True.
    assert "models/champion.yaml" in workflow[True]["push"]["paths"]
    steps = build_steps()
    download = steps[index_of(steps, name=DOWNLOAD)]
    assert download["if"] == "matrix.image == 'patchpulse-jobs'"
    assert "patchpulse-ml champion download --to build/champion" in download["run"]
    assert (
        index_of(steps, uses="astral-sh/setup-uv")
        < index_of(steps, name=DOWNLOAD)
        < index_of(steps, uses="docker/build-push-action")
    )


def test_a_push_that_changes_what_an_image_holds_deploys_it() -> None:
    # Dec 2026: the reference, the judge's rubrics and the retrain's label files were in the jobs
    # image but not in the workflow's paths, so a change to them alone waited for another one.
    paths = deploy()[True]["push"]["paths"]
    for name in ("Dockerfile", "Dockerfile.jobs"):
        assert name in paths
        text = (ROOT / name).read_text(encoding="utf-8")
        for line in re.findall(r"^COPY (?!--from)(.+)$", text, re.M):
            for source in line.split()[:-1]:
                if source == "README.md" or source.startswith("build/"):
                    continue  # the package's description; what this workflow downloads itself
                assert source in paths or f"{source}/**" in paths, f"{name}: {source}"


def test_the_donor_download_runs_with_only_its_groups() -> None:
    # 26 Dec: the pipeline's command had come to import packages this workflow didn't install.
    text = (ROOT / ".github" / "workflows" / "donor-history.yml").read_text(encoding="utf-8")
    runs = re.findall(r"uv run --no-default-groups ((?:--group \w+ )+)", " ".join(text.split()))
    assert len(runs) == 3
    for run in runs:
        result = run_with_only(
            set(re.findall(r"--group (\w+)", run)),
            "from patchpulse.pipeline.cli import main\n"
            "sys.exit(main(['donor-history', '--help']))\n",
        )
        assert result.returncode == 0, result.stderr[-1500:]


def test_champion_credentials_reach_the_step_only_through_env() -> None:
    # DagsHub serves a public repo's registered models without a token (checked 2026-10-13), so
    # no DagsHub token reaches a job that installs a hundred packages from PyPI.
    steps = build_steps()
    download = steps[index_of(steps, name=DOWNLOAD)]
    assert download["env"] == {"MLFLOW_TRACKING_URI": "${{ vars.MLFLOW_TRACKING_URI }}"}
    assert "${{" not in download["run"]
    text = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert "MLFLOW_TRACKING_PASSWORD" not in text
    assert "MLFLOW_TRACKING_USERNAME" not in text


def test_jobs_image_copies_the_model_and_sets_pp_model_dir() -> None:
    dockerfile = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8")
    syncs = re.findall(r"uv sync [^\n]*", dockerfile)
    assert len(syncs) == 2
    assert all("--group pipeline --group scoring" in sync for sync in syncs), syncs
    runtime = dockerfile.split("\nFROM ", 2)[2]  # the final stage
    assert re.search(r"^COPY build/champion /app/model$", runtime, re.M)
    assert re.search(r"PP_MODEL_DIR=/app/model\b", runtime)
    # The image refuses to build with a model its own packages can't load.
    assert runtime.index("COPY build/champion") < runtime.index("load_scorer")
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    # The rest of build/ (checkpoints, encoders, every trained model) stays out of the context.
    assert ignored.index("build/*") < ignored.index("!build/champion")


@pytest.mark.parametrize(
    ("step", "command"),
    [
        (DOWNLOAD, ["champion", "download", "--help"]),
        (ENCODER, ["retrieval", "encoder", "download", "--help"]),
    ],
)
def test_downloads_run_with_only_the_steps_groups(step: str, command: list[str]) -> None:
    # 16 Oct: `patchpulse-ml` loaded the retrieval commands at startup, which import qdrant_client
    # (the `retrieval` group), so the download step, which installs fewer groups, failed. The
    # command must start with only what the step installs: other groups' packages are hidden.
    download = build_steps()[index_of(build_steps(), name=step)]
    installed = set(re.findall(r"--group (\w+)", download["run"]))
    assert "qdrant_client" in hidden_modules(installed)

    result = run_with_only(
        installed,
        f"from patchpulse.models.cli import main\nsys.exit(main({command!r}))\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert "--to" in result.stdout


def jobs_image_groups() -> set[str]:
    return image_groups("Dockerfile.jobs")


def test_the_index_stage_imports_with_only_the_jobs_image_groups() -> None:
    # 20 Oct: retrieval/sync.py imported pandas and retrieval/pin.py MLflow, neither in the jobs
    # image, so the nightly index stage would have failed on import. Its modules must load with
    # only the groups Dockerfile.jobs syncs. (MLflow is in the image since Phase 7, for pp-retrain:
    # the `retrain` group.)
    installed = jobs_image_groups()
    assert {"pandas", "pyarrow"} <= hidden_modules(installed)

    result = run_with_only(
        installed,
        "import patchpulse.pipeline.cli, patchpulse.pipeline.indexing\n"
        "from patchpulse.pipeline.indexing import run_index\n"
        "print('imported')\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"


def test_the_effects_stage_imports_with_only_the_jobs_image_groups() -> None:
    # Phase 4: the effects stage reads its series through causal/series.py, never the benchmark's
    # causal/cli.py, which imports pandas (not in the jobs image).
    installed = jobs_image_groups()
    assert "causal" in installed

    result = run_with_only(
        installed, "from patchpulse.pipeline.effects import run_effects\nprint('imported')\n"
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"


def test_deploy_downloads_the_pinned_encoder() -> None:
    workflow = deploy()
    assert "config/**" in workflow[True]["push"]["paths"]  # config/retrieval.yaml, the pin
    steps = build_steps()
    download = steps[index_of(steps, name=ENCODER)]
    # Both images: the jobs image embeds new reviews with it, the API (Phase 5) the queries.
    assert "if" not in download
    assert "if" not in steps[index_of(steps, uses="astral-sh/setup-uv")]
    assert "patchpulse-ml retrieval encoder download --to build/encoder" in download["run"]
    # Token-less, like the champion: DagsHub serves the public repo's registered models.
    assert download["env"] == {"MLFLOW_TRACKING_URI": "${{ vars.MLFLOW_TRACKING_URI }}"}
    assert "${{" not in download["run"]
    assert (
        index_of(steps, uses="astral-sh/setup-uv")
        < index_of(steps, name=ENCODER)
        < index_of(steps, uses="docker/build-push-action")
    )


def test_jobs_image_syncs_the_retrieval_group_and_checks_the_encoder() -> None:
    dockerfile = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8")
    syncs = re.findall(r"uv sync [^\n]*", dockerfile)
    assert all("--group retrieval" in sync for sync in syncs), syncs
    runtime = dockerfile.split("\nFROM ", 2)[2]  # the final stage
    assert re.search(r"^COPY build/encoder /app/encoder$", runtime, re.M)
    assert re.search(r"PP_ENCODER_DIR=/app/encoder\b", runtime)
    # The image refuses to build with an encoder its own packages can't load and run.
    assert runtime.index("COPY build/encoder ") < runtime.index("embed_queries")
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert ignored.index("build/*") < ignored.index("!build/encoder")


def test_the_reports_stage_imports_with_only_the_jobs_image_groups() -> None:
    # Phase 5: the reports stage runs the agent's graph (the `agent` group: LangGraph).
    installed = jobs_image_groups()
    assert "agent" in installed

    result = run_with_only(
        installed,
        "from patchpulse.pipeline.reports import run_reports\n"
        "import patchpulse.agent.graph\n"
        "from langfuse import Langfuse, propagate_attributes\n"
        "print('imported')\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"


def test_jobs_image_checks_the_agent_imports_at_build() -> None:
    runtime = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8").split("\nFROM ", 2)[2]
    assert "import patchpulse.agent.graph, patchpulse.pipeline.reports, langfuse" in runtime


def test_the_monitoring_stages_import_with_only_the_jobs_image_groups() -> None:
    # Phase 7 (design D1): the spot-check, the drift check and the online evals run in the night.
    result = run_with_only(
        jobs_image_groups(),
        "import patchpulse.pipeline.spotcheck, patchpulse.pipeline.monitor\n"
        "import patchpulse.pipeline.online_eval, patchpulse.monitoring.vectors\n"
        "from patchpulse.pipeline.spotcheck import run_live_spotcheck\n"
        "from patchpulse.pipeline.monitor import run_live_monitor\n"
        "from patchpulse.pipeline.online_eval import run_live_online_evals\n"
        "from patchpulse.export.monitoring import live_monitoring\n"
        "import patchpulse.models.champion\n"
        "import sklearn.linear_model, sklearn.model_selection, sklearn.metrics\n"
        "print('imported')\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"


def test_the_nightly_judge_builds_with_only_the_jobs_image_groups(tmp_path: Path) -> None:
    # 13 Dec: online_judge() imports evals/decision_judge.py inside the function, and that module
    # pulled pandas in through labeling/bakeoff.py. Importing online_eval never runs that import,
    # so only the image build's check caught it (the deploy of 551e7b5 failed). Build the judge.
    result = run_with_only(
        jobs_image_groups(),
        "from datetime import UTC, datetime\n"
        "from pathlib import Path\n"
        "from pydantic import SecretStr\n"
        "from patchpulse.config import Settings\n"
        "from patchpulse.pipeline.online_eval import online_judge\n"
        "settings = Settings.model_construct(gemini_api_key=SecretStr('k-test'))\n"
        f"here = Path({str(tmp_path)!r})\n"
        "judge = online_judge(settings, None, state_path=here / 's.json', "
        "cache_path=here / 'c.sqlite', clock=lambda: datetime.now(UTC))\n"
        "print(type(judge).__name__, judge.model_id)\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "DecisionJudge gemini-decision-1"


def test_jobs_image_has_the_monitoring_files_and_checks_their_imports() -> None:
    runtime = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8").split("\nFROM ", 2)[2]
    assert "COPY evals/judge/rubric.md ./evals/judge/rubric.md" in runtime  # the online judge
    # ADR-025: the nightly judge is Decision 1, which reads its own rubric; the build loads it.
    assert "COPY evals/judge/rubric-decision.md ./evals/judge/rubric-decision.md" in runtime
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for rubric in ("rubric.md", "rubric-decision.md"):  # evals/ stays out of the context but these
        assert ignore.index("evals") < ignore.index(f"!evals/judge/{rubric}")
        assert (ROOT / "evals" / "judge" / rubric).is_file()
    assert "from patchpulse.evals.decision_judge import rubric_sections; rubric_sections()" in (
        runtime
    )
    assert "COPY models/reference.json ./models/reference.json" in runtime  # the drift reference
    assert "COPY models/champion.yaml ./models/champion.yaml" in runtime  # monitoring.json
    assert (
        "import patchpulse.pipeline.spotcheck, patchpulse.pipeline.monitor, "
        "patchpulse.pipeline.online_eval" in runtime
    )


def test_the_retrain_data_imports_with_only_the_jobs_image_groups() -> None:
    # Phase 7 (design D5): pp-retrain builds its splits in the jobs image, without pandas.
    result = run_with_only(
        jobs_image_groups(),
        "from patchpulse.models.retrain_data import load_retrain_data\nprint('imported')\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"


def test_jobs_image_has_the_label_files_the_retrain_reads() -> None:
    runtime = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8").split("\nFROM ", 2)[2]
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    gold = ("data/gold/v2/sample.csv", "data/gold/v2/labels_claude.csv")
    training = "data/silver/v2/labels.csv"
    for path in (*gold, training):
        assert f"!{path}" in ignore  # data/ stays out of the build context but for these
        assert (ROOT / path).is_file()
    assert f"COPY {' '.join(gold)} ./data/gold/v2/" in runtime
    assert f"COPY {training} ./{training}" in runtime


def test_the_jobs_image_has_the_retrain_group_and_the_label_files() -> None:
    # Phase 7 (design D5): pp-retrain trains, logs to MLflow and registers in the jobs image.
    text = (ROOT / "Dockerfile.jobs").read_text(encoding="utf-8")
    syncs = [line for line in text.splitlines() if "uv sync" in line]
    assert len(syncs) == 2
    assert all("--group retrain" in line for line in syncs)
    runtime = text.split("\nFROM ", 2)[2]
    assert "import patchpulse.models.retrain" in runtime
    assert "COPY data/silver/v2/labels.csv ./data/silver/v2/labels.csv" in runtime
    assert "COPY config ./config" in runtime  # config/retrain.yaml, the promotion rule
    # /app is root's and read-only to the app user, but for the two directories the retrain writes
    # (the model it registers, the reports it logs), made before the image drops to that user.
    writable = (
        "RUN mkdir -p /app/build/models /app/reports/retrain "
        "&& chown -R app:app /app/build /app/reports"
    )
    assert writable in runtime
    assert runtime.index(writable) < runtime.index("USER app")

    result = run_with_only(
        jobs_image_groups(),
        "from patchpulse.models.retrain import run_retrain\n"
        "from patchpulse.models.promotion import load_rule\n"
        "import mlflow, threadpoolctl\n"
        "print('imported')\n",
    )

    assert result.returncode == 0, result.stderr[-1500:]
    assert result.stdout.strip() == "imported"
