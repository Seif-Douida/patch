"""What keeps a night within its 45 minutes: steps side by side, and dbt's slowest nodes by name."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from pydantic import SecretStr

from patchpulse.config import Settings
from patchpulse.pipeline import dbt
from patchpulse.pipeline.runner import _beside

SOON = 10.0  # seconds; only a failing test waits this long


def test_the_work_beside_runs_while_the_body_does() -> None:
    body_started, work_started = Event(), Event()
    met: list[bool] = []

    def work() -> None:
        work_started.set()
        met.append(body_started.wait(SOON))

    with _beside(work):
        body_started.set()
        met.append(work_started.wait(SOON))

    assert met == [True, True]


def test_a_body_that_fails_still_waits_for_the_work() -> None:
    body_failed = Event()
    done: list[str] = []

    def work() -> None:
        body_failed.wait(SOON)
        done.append("work")

    def body() -> None:
        body_failed.set()
        raise RuntimeError("dbt")

    with pytest.raises(RuntimeError, match="dbt"), _beside(work):
        body()

    assert done == ["work"]


def test_a_failure_beside_isnt_lost() -> None:
    def work() -> None:
        raise ValueError("beside")

    with pytest.raises(ValueError, match="beside"), _beside(work):
        pass


def test_a_build_names_its_slowest_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = [("a", 3.04), ("b", 470.26), ("c", 0.2), ("d", 12.0), ("e", 1.0), ("f", 2.0)]
    results = [
        {"unique_id": f"model.patchpulse.{name}", "status": "success", "execution_time": seconds}
        for name, seconds in nodes
    ]
    # A node dbt never started carries no time.
    results.append({"unique_id": "model.patchpulse.g", "status": "skipped"})

    def build(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        (tmp_path / "run_results.json").write_text(json.dumps({"results": results}))
        return subprocess.CompletedProcess(command, 0, "", "")

    settings = Settings.model_construct(
        db_host="sql.invalid", db_name="patchpulse", db_user="writer", db_password=SecretStr("test")
    )
    monkeypatch.setattr(dbt, "dbt_executable", lambda: "dbt")
    monkeypatch.setattr(subprocess, "run", build)

    result = dbt.run_dbt(["build"], settings=settings, target_path=tmp_path)

    assert result.counts == {"success": 6, "skipped": 1}
    assert list(result.slowest.items()) == [
        ("model.patchpulse.b", 470.3),
        ("model.patchpulse.d", 12.0),
        ("model.patchpulse.a", 3.0),
        ("model.patchpulse.f", 2.0),
        ("model.patchpulse.e", 1.0),
    ]
