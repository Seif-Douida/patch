"""A checkout with what the test on new games locks, to change without touching the real files."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from patchpulse.evals.new_games import lock, locked_paths

REPO = Path(__file__).resolve().parents[2]


def locked_checkout(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copies today's files into `folder`, goes there and locks them. The committed lock is of the
    day of the test: later rules are free to change."""
    monkeypatch.chdir(REPO)
    for path in locked_paths():
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / path, target)
    monkeypatch.chdir(folder)
    lock()
    return folder
