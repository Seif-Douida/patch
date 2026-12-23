"""`patchpulse-ml trainset`: every step from the draw to the registered champion, on a small lab."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
import pytest
from toy_reviews import SMALL_S0, toy_reviews

from patchpulse.labeling import silver_v2
from patchpulse.labeling.gold import CLAUDE_LABELS_FILE, SAMPLE_FILE
from patchpulse.labeling.gold_v2 import RARE
from patchpulse.labeling.silver_v2 import Sizes
from patchpulse.labeling.topics_v2 import TOPICS, prompt_d4
from patchpulse.models import testset_cli, topics_cli, trainset_cli
from patchpulse.models.artifact import read_artifact, record_metrics
from patchpulse.models.champion import PIN_FILE, read_pin
from patchpulse.models.cli import main
from patchpulse.models.s0 import save_s0, train_s0
from patchpulse.models.snapshot import Snapshot
from patchpulse.models.training import MODELS_DIR

REPO = Path(__file__).resolve().parents[2]
SECRET = "SECRET-TEXT"
GAMES = """games:
- {appid: 1, name: A, genres: [RPG], role: both, backfill_start: 2025-01-01}
- {appid: 2, name: B, genres: [RPG], role: both, backfill_start: 2025-01-01}
"""
SMALL = Sizes(per_game=50, holdout_per_game=10, words=dict.fromkeys(RARE, 10), search_per_game=2000)
WORDS = {0: "needs a psn account", 1: "servers down", 2: "love the mods", 3: "toxic"}
TEST_REVIEWS = {"gold": range(1, 101), "extra": range(101, 201), "scan": range(201, 401)}


def snapshot() -> Snapshot:
    rows = [
        {
            "review_id": i,
            "appid": 1 + i % 2,
            "language": "english",
            "voted_up": True,
            "date": date(2025, 1, 1) + timedelta(days=i % 300),
            "text": f"{SECRET} {i} " + WORDS.get(i // 2 % 40, "plenty to do"),
        }
        for i in range(1, 3001)
    ]
    games = pd.DataFrame({"appid": [1, 2], "name": ["A", "B"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Two games, a test set already drawn, and a Google that says "content" to everything."""
    for name in list(os.environ):
        if name.startswith(("PP_", "MLFLOW_", "KEY_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PP_GEMINI_API_KEY", "fake-main")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    models = (REPO / "config" / "models.yaml").read_text("utf-8")
    fast = models.replace("rpm: 200\n", "rpm: 200000\n").replace("tpm: 50000\n", "tpm: 90000000\n")
    (tmp_path / "config" / "models.yaml").write_text(fast, encoding="utf-8")  # no waiting
    (tmp_path / "config" / "games.yaml").write_text(GAMES, encoding="utf-8")
    drawn = tmp_path / "data" / "local" / testset_cli.LOCAL_DIR
    for folder, ids in (
        (tmp_path / "data" / "gold", TEST_REVIEWS["gold"]),
        (drawn / "gold", TEST_REVIEWS["gold"]),
        (drawn / "extra", TEST_REVIEWS["extra"]),
    ):
        folder.mkdir(parents=True)
        pd.DataFrame({"review_id": ids}).to_csv(folder / SAMPLE_FILE, index=False)
    scan = {"review_ids": list(TEST_REVIEWS["scan"]), "frame": {}}
    (drawn / testset_cli.SCAN_FILE).write_text(json.dumps(scan), encoding="utf-8")
    snap = snapshot()
    monkeypatch.setattr(trainset_cli, "load_snapshot", lambda _: snap)
    monkeypatch.setattr(topics_cli, "load_snapshot", lambda _: snap)
    monkeypatch.setattr(trainset_cli, "draw_training_set", _small(silver_v2.draw_training_set))
    sent: list[str] = []

    def google(self: httpx2.Client, request: httpx2.Request, **kwargs: object) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(json.dumps(body))
        answers = {
            key: {"type": "noul", "noul": 0.9 if key == "content" else 0.0}
            for key in body["questions"]
        }
        usage = {"total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100}
        return httpx2.Response(200, json={"answers": answers, "usage": usage}, request=request)

    monkeypatch.setattr(httpx2.Client, "send", google)
    return sent


def _small(draw: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
    return lambda *args, **kwargs: draw(*args, **{**kwargs, "sizes": SMALL})


def ids_file(tmp_path: Path) -> Path:
    return tmp_path / "data" / "local" / trainset_cli.LOCAL_DIR / trainset_cli.IDS_FILE


def test_draw_keeps_every_test_review_out(
    lab: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["trainset", "draw"]) == 0

    sample = pd.read_csv(ids_file(tmp_path))
    assert sample["source"].value_counts()["random"] == 100
    assert len(sample) == 140
    assert sample["review_id"].min() > 400  # gold, the test set and its whole scan
    out = capsys.readouterr().out
    assert "100 random" in out
    assert SECRET not in out
    assert lab == []

    assert main(["trainset", "draw"]) == 2  # half the answers could be for other reviews
    assert "already" in capsys.readouterr().err


def test_draw_waits_for_the_test_set(lab: list[str], tmp_path: Path) -> None:
    (tmp_path / "data/local" / testset_cli.LOCAL_DIR / testset_cli.SCAN_FILE).unlink()

    assert main(["trainset", "draw"]) == 2
    assert not ids_file(tmp_path).exists()


def test_draw_refuses_a_half_downloaded_game(
    lab: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    games = tmp_path / "config" / "games.yaml"
    more = GAMES + "- {appid: 3, name: C, genres: [RPG], role: tracked, backfill_start: 2025-01-01}"
    games.write_text(more, encoding="utf-8")

    assert main(["trainset", "draw"]) == 2
    assert "C" in capsys.readouterr().err


def test_ask_then_export(
    lab: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["trainset", "ask"]) == 2  # nothing drawn
    main(["trainset", "draw"])
    assert main(["trainset", "ask", "--check"]) == 0
    assert "0 of 140 answered" in capsys.readouterr().out
    assert main(["trainset", "export"]) == 2  # nothing answered
    assert lab == []

    assert main(["trainset", "ask", "--keep-going"]) == 0

    assert len(lab) == 140
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert main(["trainset", "export"]) == 0
    labels = pd.read_csv(tmp_path / trainset_cli.LABELS)
    assert list(labels.columns) == [
        "review_id",
        "aspects",
        "split",
        "source",
        "model",
        "prompt_hash",
    ]
    assert labels["review_id"].is_monotonic_increasing
    assert set(labels["aspects"]) == {"content"}
    assert labels["split"].value_counts().to_dict() == {"train": 120, "holdout": 20}
    assert set(labels["prompt_hash"]) == {prompt_d4().digest}
    assert SECRET not in (tmp_path / trainset_cli.LABELS).read_text("utf-8")


def finish_test_set(tmp_path: Path) -> None:
    """Every gold review is a test review: one in ten of them is about servers."""
    folder = tmp_path / "data" / "gold" / testset_cli.V2_DIR
    folder.mkdir()
    ids = list(TEST_REVIEWS["gold"])
    pd.DataFrame(
        {"review_id": ids, "language": "english", "source": "gold", "group": "neither", "weight": 1}
    ).to_csv(folder / SAMPLE_FILE, index=False)
    aspects = ["online_servers" if i % 10 == 0 else "content" for i in ids]
    labels = {"review_id": ids, "aspects": aspects, "annotator": "x", "guidelines_version": "x"}
    pd.DataFrame(labels).to_csv(folder / CLAUDE_LABELS_FILE, index=False)


def test_train_then_report(
    lab: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(trainset_cli, "PARAMS", SMALL_S0)
    monkeypatch.setattr(trainset_cli, "JOBS", 1)
    assert main(["trainset", "train"]) == 2
    assert "trainset export" in capsys.readouterr().err
    main(["trainset", "draw"])
    main(["trainset", "ask"])
    main(["trainset", "export"])
    path = tmp_path / trainset_cli.LABELS
    labels = pd.read_csv(path)  # "content" for all, as Google said: a model needs every topic
    labels["aspects"] = [TOPICS[i % len(TOPICS)] for i in labels.index]
    labels.to_csv(path, index=False)
    capsys.readouterr()

    assert main(["trainset", "train"]) == 0

    out = capsys.readouterr().out
    assert "120 reviews" in out
    assert "80 random" in out  # the held-out 20 and the 40 picked by words don't tune the cuts
    assert main(["trainset", "report"]) == 2
    assert "testset import" in capsys.readouterr().err

    finish_test_set(tmp_path)
    main(["testset", "ask"])
    assert main(["trainset", "report"]) == 0

    (model_dir,) = (tmp_path / MODELS_DIR).iterdir()
    metrics = read_artifact(model_dir).metrics
    assert set(metrics) > {"test_macro_f1", "test_macro_f1_low", "test_f1_online_servers"}
    report = (tmp_path / trainset_cli.REPORT).read_text("utf-8")
    assert report.count("\n| ") == len(TOPICS) + 1
    assert "| Online and servers | 10 | 10.0% |" in report
    assert "20 training reviews held out" in report
    assert "no person has checked them" in report
    assert SECRET not in report + out + capsys.readouterr().out


def test_register_pins_a_scored_model_only(
    lab: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    assert main(["trainset", "register"]) == 2
    assert "trainset train" in capsys.readouterr().err
    texts, labels = toy_reviews(200, seed=21)
    for version in ("20261222T000000Z", "20261223T000000Z"):
        save_s0(
            train_s0(texts, labels, params=SMALL_S0),
            MODELS_DIR / f"s0-{version}",
            thresholds=np.full(len(TOPICS), 0.5),
            version=version,
        )
    assert main(["trainset", "register"]) == 2
    assert "trainset report" in capsys.readouterr().err
    assert not PIN_FILE.exists()

    record_metrics(MODELS_DIR / "s0-20261223T000000Z", {"test_macro_f1": 0.6})
    assert main(["trainset", "register"]) == 0

    assert read_pin().model_version == "20261223T000000Z"  # the newest


def test_no_test_review_is_ever_trained_on(
    lab: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checked again at training, whatever happened to the files since the draw."""
    path = tmp_path / trainset_cli.LABELS
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {"review_id": [300, 500], "aspects": "content", "split": "train", "source": "random"}
    ).to_csv(path, index=False)

    assert main(["trainset", "train"]) == 2
    assert "test set" in capsys.readouterr().err
