"""`patchpulse-ml causal benchmark`: the benchmark on the laptop's snapshot (Phase 4, Task 11)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from patchpulse.causal import cli as causal_cli
from patchpulse.causal.benchmark import Choice, Verdict, run_trials
from patchpulse.causal.cli import (
    BenchmarkPaths,
    run_benchmark,
    series_from_reviews,
    series_from_seed,
)
from patchpulse.causal.config import CausalConfig, read_causal_config, write_causal_config
from patchpulse.config import LabSettings
from patchpulse.models.tracking import TrackingError

FIRST = date(2026, 3, 2)
DAYS = 150
SECRET = "ZEBRA review text that must never leave data/local"


def toy_reviews(appid: int, per_day: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    rid = appid * 100_000
    for offset in range(DAYS):
        for _ in range(per_day):
            rid += 1
            rows.append(
                {
                    "review_id": rid,
                    "appid": appid,
                    "date": FIRST + timedelta(days=offset),
                    "voted_up": bool(rng.random() < 0.8),
                    "text": SECRET,
                }
            )
    return pd.DataFrame(rows)


def test_series_built_from_the_snapshot_match_the_counts() -> None:
    reviews = pd.DataFrame(
        {
            "appid": [1, 1, 1, 2],
            "date": [FIRST, FIRST, FIRST + timedelta(days=2), FIRST],
            "voted_up": [True, False, True, True],
        }
    )

    series = series_from_reviews(reviews, [1], last_day=FIRST + timedelta(days=3))

    one = series[1]
    assert (one.first_day, list(one.totals), list(one.positives)) == (
        FIRST,
        [2, 0, 1, 0],
        [1, 0, 1, 0],
    )
    assert one.observed.all()  # a tracked game's day without reviews is an observed 0
    assert set(series) == {1}


def test_seed_days_not_fetched_are_unobserved(tmp_path: Path) -> None:
    seed = tmp_path / "seed.csv"
    seed.write_text(
        "appid,day,positive,negative\n7,2026-03-02,10,2\n7,2026-03-04,8,1\n", encoding="utf-8"
    )

    (donor,) = series_from_seed(seed).values()

    assert list(donor.totals) == [12, 0, 9]
    assert list(donor.observed) == [True, False, True]


def test_the_config_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "causal.yaml"
    path.write_text(
        "default_method: its\neffects_version: e1\nreport_sha256: null\n", encoding="utf-8"
    )

    unset = read_causal_config(path)
    written = CausalConfig(
        "synth",
        "e1",
        "ab" * 32,
        validated=True,
        spike_causal_ok=True,
        close_causal_ok=True,
        awards_causal_ok=True,
    )
    write_causal_config(written, path)

    assert (unset.default_method, unset.benchmarked, unset.validated) == ("its", False, False)
    assert unset.spike_causal_ok is False  # blocked until the real run says otherwise
    assert unset.close_causal_ok is False
    assert unset.awards_causal_ok is False
    assert read_causal_config(path) == written
    assert read_causal_config(path).benchmarked


def toy_data(tmp_path: Path) -> BenchmarkPaths:
    data = tmp_path / "data"
    data.mkdir()
    reviews = pd.concat([toy_reviews(1, 60, 1), toy_reviews(2, 40, 2)], ignore_index=True)
    reviews.to_parquet(data / "reviews.parquet")
    pd.DataFrame({"appid": [1, 2], "name": ["A", "B"], "genres": ["Action", "Action"]}).to_parquet(
        data / "games.parquet"
    )
    pd.DataFrame(
        {
            "appid": [1],
            "date": [FIRST + timedelta(days=120)],
            "title": ["Patch 1.1"],
            "patch_type": ["patch"],
        }
    ).to_parquet(data / "patches.parquet")
    (data / "pull_state.json").write_text(json.dumps({"max_run_id": 20}), encoding="utf-8")
    rng = np.random.default_rng(5)
    lines = ["appid,day,positive,negative"]
    for appid in range(101, 107):
        for offset in range(DAYS):
            total = int(rng.poisson(60))
            positive = int(rng.binomial(total, 0.75))
            lines.append(f"{appid},{FIRST + timedelta(days=offset)},{positive},{total - positive}")
    seed = tmp_path / "donor_daily_counts.csv"
    seed.write_text("\n".join(lines) + "\n", encoding="utf-8")
    games = tmp_path / "games.yaml"
    entries = [
        f"  - {{appid: {a}, name: G{a}, genres: [Action], role: both, backfill_start: 2026-03-02}}"
        for a in (1, 2)
    ]
    entries += [
        f"  - {{appid: {a}, name: D{a}, genres: [Action], role: donor, backfill_start: 2026-03-02}}"
        for a in range(101, 107)
    ]
    games.write_text("games:\n" + "\n".join(entries) + "\n", encoding="utf-8")
    calendar = tmp_path / "calendar.csv"
    calendar.write_text(
        "sale_name,start_date,end_date,source_url\nSale,2026-04-20,2026-04-22,x\n", encoding="utf-8"
    )
    return BenchmarkPaths(
        data_dir=data,
        seed=seed,
        games=games,
        calendar=calendar,
        report=tmp_path / "reports" / "causal" / "benchmark.md",
        config=tmp_path / "config" / "causal.yaml",
    )


@pytest.mark.parametrize(
    ("given", "per_cell", "dry"),
    [
        ([], 200, False),
        (["--dry-run"], 20, True),
        (["--dry-run", "--per-cell", "200"], 200, True),  # it silently ran 20
    ],
)
def test_the_command_runs_the_trials_it_is_asked_for(
    given: list[str], per_cell: int, dry: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = argparse.ArgumentParser()
    causal_cli.register(parser.add_subparsers())
    asked: dict[str, object] = {}
    monkeypatch.setattr(causal_cli, "run_benchmark", lambda _, **kwargs: asked.update(kwargs) or 0)

    causal_cli.run(parser.parse_args(["causal", "benchmark", *given]), LabSettings())

    assert (asked["per_cell"], asked["dry_run"], asked["processes"]) == (per_cell, dry, 4)


@pytest.fixture
def few_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real trials, on a short list of effects: for the tests of what the run writes."""
    short = partial(run_trials, effects=(0.0, -5.0), volume_effects=(0.0,), shapes=("step",))
    monkeypatch.setattr(causal_cli, "run_trials", short)


def test_dry_run_writes_only_local_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = toy_data(tmp_path)

    def no_tracking(*args: object, **kwargs: object) -> object:
        raise AssertionError("a dry run must not log to MLflow")

    monkeypatch.setattr(causal_cli, "tracking_run", no_tracking)

    assert run_benchmark(paths, per_cell=2, seed=3, dry_run=True) == 0

    dry = paths.data_dir / "causal-benchmark-dry-run.md"
    assert dry.exists()
    assert not paths.report.exists()
    assert not paths.config.exists()
    report = dry.read_text(encoding="utf-8")
    assert "Default method:" in report


@pytest.mark.usefixtures("few_trials")
def test_report_has_no_review_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = toy_data(tmp_path)
    monkeypatch.setattr(causal_cli, "tracking_run", None)

    run_benchmark(paths, per_cell=1, seed=4, dry_run=True)

    assert "ZEBRA" not in (paths.data_dir / "causal-benchmark-dry-run.md").read_text("utf-8")


@pytest.fixture
def local_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real run checks MLflow before its trials: a local store, never the .env's DagsHub."""
    monkeypatch.chdir(tmp_path)  # the store's artifacts stay in tmp
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    return tmp_path


@pytest.mark.usefixtures("few_trials")
def test_the_real_run_records_an_unvalidated_default(
    local_mlflow: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ADR-007 rule 3: with no eligible method the default is interrupted time series, and the
    # site has to say its intervals weren't validated, so the config carries it.
    paths = toy_data(local_mlflow)
    unvalidated = Choice("its", False, "no method met the rule", {})
    monkeypatch.setattr(causal_cli, "choose_default", lambda trials: unvalidated)
    monkeypatch.setattr(causal_cli, "tracking_run", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("mlflow.log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr("mlflow.log_artifact", lambda *args, **kwargs: None)

    assert run_benchmark(paths, per_cell=1, seed=3, dry_run=False) == 0

    config = read_causal_config(paths.config)
    assert (config.default_method, config.benchmarked, config.validated) == ("its", True, False)


@pytest.mark.usefixtures("few_trials")
def test_the_real_run_records_every_verdict(
    local_mlflow: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Phase 5's V4 (Seif's option C): causal wording on spike windows follows the benchmark, and
    # so do an update soon after another and one after a Steam Awards week (ADR-007 amendments 2
    # and 3).
    paths = toy_data(local_mlflow)
    asked: list[str] = []

    def spike(trials: object, method: str) -> Verdict:
        asked.append(f"spike {method}")
        return Verdict(trials=24, false_alarms=0.0833, allowed=True)

    def other(trials: object, method: str) -> Verdict:
        asked.append(f"{trials} {method}")
        return Verdict(trials=24, false_alarms=0.1, allowed=trials == "after awards")

    monkeypatch.setattr(causal_cli, "close_windows", lambda *args: "soon after another")
    monkeypatch.setattr(causal_cli, "awards_windows", lambda *args: "after awards")
    monkeypatch.setattr(causal_cli, "before_awards_windows", lambda *args: "before awards")
    monkeypatch.setattr(causal_cli, "untouched_trials", lambda windows, *args, **kwargs: windows)
    shown: list[object] = []

    def render(*args: object, before_awards: object) -> str:
        shown.append(before_awards)
        return "report"

    monkeypatch.setattr(causal_cli, "render_benchmark_report", render)

    monkeypatch.setattr(
        causal_cli, "choose_default", lambda trials: Choice("synth", True, "eligible: synth", {})
    )
    monkeypatch.setattr(causal_cli, "spike_verdict", spike)
    monkeypatch.setattr(causal_cli, "verdict", other)
    monkeypatch.setattr(causal_cli, "tracking_run", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr("mlflow.log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr("mlflow.log_artifact", lambda *args, **kwargs: None)

    assert run_benchmark(paths, per_cell=1, seed=3, dry_run=False) == 0

    assert asked == ["spike synth", "soon after another synth", "after awards synth"]
    assert shown == ["before awards"]  # reported, no verdict of its own
    assert read_causal_config(paths.config).spike_causal_ok is True
    assert read_causal_config(paths.config).close_causal_ok is False
    assert read_causal_config(paths.config).awards_causal_ok is True


def test_a_game_only_shown_is_tried_but_never_compared_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As the nightly estimates do: role `tracked` games are shown, never comparison games.
    paths = toy_data(tmp_path)
    listed = paths.games.read_text(encoding="utf-8")
    second = "{appid: 2, name: G2, genres: [Action], role: both"
    assert second in listed
    paths.games.write_text(
        listed.replace(second, second.replace("both", "tracked")), encoding="utf-8"
    )
    seen: dict[str, set[int]] = {}

    def trials(
        windows: object,
        series: dict[int, object],
        donors: dict[int, object],
        *_: object,
        **__: object,
    ) -> list[object]:
        seen["tried"], seen["compared"] = set(series), set(donors)
        return []

    monkeypatch.setattr(causal_cli, "run_trials", trials)
    monkeypatch.setattr(causal_cli, "placebo_in_space", lambda *args, **kwargs: [])
    monkeypatch.setattr(causal_cli, "untouched_trials", lambda *args, **kwargs: [])

    run_benchmark(paths, per_cell=1, seed=3, dry_run=True)

    assert seen["tried"] == {1, 2}
    assert seen["compared"] == {1, *range(101, 107)}


@pytest.mark.usefixtures("few_trials")
def test_the_real_run_logs_to_mlflow(local_mlflow: Path) -> None:
    # The 31 Oct final run failed here: the report's labels went to MLflow as param names, and
    # MLflow refuses brackets in names. A local store runs MLflow's own name check.
    paths = toy_data(local_mlflow)

    assert run_benchmark(paths, per_cell=1, seed=3, dry_run=False) == 0

    (run,) = mlflow.search_runs(experiment_names=["causal"], output_format="list")
    params = run.data.params
    assert params["snapshot_max_run_id"] == "20"
    assert params["trials_per_cell"] == "1"
    assert params["default_method"] == read_causal_config(paths.config).default_method
    artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)]
    assert artifacts == ["benchmark.md"]


@pytest.mark.usefixtures("few_trials")
def test_the_config_hashes_the_report_as_git_stores_it(local_mlflow: Path) -> None:
    # Git stores LF (.gitattributes): a report written with Windows line ends would be committed
    # with a different hash than the config records.
    paths = toy_data(local_mlflow)

    assert run_benchmark(paths, per_cell=1, seed=3, dry_run=False) == 0

    report = paths.report.read_bytes()
    assert b"\r\n" not in report
    assert b"\r\n" not in paths.config.read_bytes()
    assert read_causal_config(paths.config).report_sha256 == hashlib.sha256(report).hexdigest()


def test_the_real_run_needs_mlflow_before_any_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The trials take 88 minutes: a missing tracking setting must cost seconds, not the run.
    paths = toy_data(tmp_path)
    for name in list(os.environ):
        if name.startswith(("PP_", "MLFLOW_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # no .env here

    def no_trials(*args: object, **kwargs: object) -> object:
        raise AssertionError("the trials ran before MLflow was checked")

    monkeypatch.setattr(causal_cli, "run_trials", no_trials)

    with pytest.raises(TrackingError):
        run_benchmark(paths, per_cell=1, seed=3, dry_run=False)
    assert not paths.report.exists()


@pytest.mark.usefixtures("few_trials")
def test_the_config_is_written_when_mlflow_logging_fails(
    local_mlflow: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MLflow mirrors the run; the nightly job reads the config. A logging failure after the
    # trials (31 Oct: a refused param name) must not leave a new report beside an old config.
    paths = toy_data(local_mlflow)

    def refused(*args: object, **kwargs: object) -> None:
        raise MlflowException("INVALID_PARAMETER_VALUE", INVALID_PARAMETER_VALUE)

    monkeypatch.setattr("mlflow.log_metrics", refused)

    assert run_benchmark(paths, per_cell=1, seed=3, dry_run=False) == 1

    config = read_causal_config(paths.config)
    assert config.report_sha256 == hashlib.sha256(paths.report.read_bytes()).hexdigest()
