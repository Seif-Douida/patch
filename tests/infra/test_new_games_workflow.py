"""The one-time download of the test on new games: started by the push that brings the games, after
the lock is checked, with nothing secret."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from patchpulse.evals.new_games import FOLDER

PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "new-games.yml"


def workflow() -> dict[Any, Any]:
    loaded = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_only_the_games_or_a_fix_of_the_download_on_its_branch_starts_it() -> None:
    assert workflow()[True] == {  # YAML reads the key `on` as true
        "push": {
            "branches": ["feat/new-games-test"],
            "paths": [f"{FOLDER.as_posix()}/games.yaml", ".github/workflows/new-games.yml"],
        }
    }


def test_the_lock_is_checked_before_any_count_is_asked_for() -> None:
    jobs = workflow()["jobs"]

    assert "new-games plan" in jobs["plan"]["steps"][-1]["run"]
    assert jobs["fetch"]["needs"] == "plan"
    assert jobs["merge"]["needs"] == "fetch"


def test_every_command_runs_with_the_packages_the_tests_run_with() -> None:
    # 26 Dec: the 32 downloads failed on a missing package, from a list of groups copied from a
    # workflow of October.
    commands = [
        step["run"]
        for job in workflow()["jobs"].values()
        for step in job["steps"]
        if "patchpulse-" in step.get("run", "")
    ]

    assert len(commands) == 3
    assert all(command.startswith("uv run --locked patchpulse-") for command in commands)


def test_it_holds_no_secret_and_changes_nothing() -> None:
    assert "${{ secrets" not in PATH.read_text(encoding="utf-8")
    assert workflow()["permissions"] == {"contents": "read"}
