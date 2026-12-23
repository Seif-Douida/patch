"""October's silver labels in git: ids, labels and splits, never text (Phase 7 design D5)."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.labeling.silver import SILVER_COLUMNS, write_silver_csv
from patchpulse.models.cli import main


def test_the_export_holds_ids_labels_and_splits_only(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    write_silver_csv(
        [
            {"review_id": rid, "aspects": aspects, "split": split, "model": "gemma-31b"}
            | {"prompt_hash": "h1", "text": "never written"}
            for rid, aspects, split in ((6, "none", "holdout"), (5, "performance|content", "train"))
        ],
        path,
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert list(rows[0]) == list(SILVER_COLUMNS)
    assert rows[0] == {
        "review_id": "5",
        "aspects": "performance|content",
        "split": "train",
        "model": "gemma-31b",
        "prompt_hash": "h1",
    }
    assert "\r" not in path.read_text(encoding="utf-8")


def test_the_export_command_writes_the_committed_file_from_the_local_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in list(os.environ):
        if name.startswith(("PP_", "MLFLOW_")):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "data" / "local" / "silver"
    local.mkdir(parents=True)
    pd.DataFrame(
        {
            "review_id": [30, 10, 20],
            "split": ["train", "holdout", "train"],
            "aspects": ["content", "none", "performance|monetization"],
            "model": ["gemma-31b"] * 3,
            "prompt_hash": ["h1"] * 3,
        }
    ).to_parquet(local / "labels.parquet", index=False)

    assert main(["silver", "export-labels"]) == 0

    with (tmp_path / "data" / "silver" / "labels.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["review_id"] for r in rows] == ["10", "20", "30"]
    assert rows[1]["aspects"] == "performance|monetization"
    out = capsys.readouterr().out
    assert "3 labels" in out
    assert "2 train" in out
    assert "1 holdout" in out
