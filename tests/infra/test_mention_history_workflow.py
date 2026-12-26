"""Counting the mentions of an update on games the project doesn't follow: started by the push that
brings the days to read, with nothing secret, and only counts leave a runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / ".github" / "workflows" / "mention-history.yml"
DAYS = "evals/mentions/days.csv"


def workflow() -> dict[Any, Any]:
    loaded = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_only_new_days_or_a_fix_of_the_download_on_its_branch_starts_it() -> None:
    assert workflow()[True] == {  # YAML reads the key `on` as true
        "push": {
            "branches": ["feat/mention-history"],
            "paths": [DAYS, ".github/workflows/mention-history.yml"],
        }
    }


def test_every_command_runs_with_the_packages_the_tests_run_with() -> None:
    commands = [
        step["run"]
        for job in workflow()["jobs"].values()
        for step in job["steps"]
        if "patchpulse-" in step.get("run", "")
    ]

    assert len(commands) == 3
    assert all(c.startswith("uv run --locked patchpulse-pipeline mention-h") for c in commands)
    assert all(f"--days {DAYS}" in c for c in commands)


def test_only_counts_are_uploaded_and_nothing_is_secret() -> None:
    text = PATH.read_text(encoding="utf-8")
    uploads = [
        step["with"]["path"]
        for job in workflow()["jobs"].values()
        for step in job["steps"]
        if "upload-artifact" in step.get("uses", "")
    ]

    assert uploads == ["mentions-${{ matrix.game.appid }}.csv", "evals/mentions/mentions.parquet"]
    assert "${{ secrets" not in text
    assert workflow()["permissions"] == {"contents": "read"}


def test_the_folder_holds_counts_only() -> None:
    folder = (ROOT / DAYS).parent
    days = pd.read_csv(ROOT / DAYS)

    assert {p.name for p in folder.iterdir()} <= {"days.csv", "mentions.parquet"}
    assert days.columns.tolist() == ["appid", "date", "reviews"]
    assert not days.duplicated(["appid", "date"]).any()
    assert all(p.stat().st_size < 500 * 1024 for p in folder.iterdir())  # pre-commit's limit
