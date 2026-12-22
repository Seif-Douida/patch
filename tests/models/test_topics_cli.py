"""`patchpulse-ml topics`: draw the pilot, ask the Decision models with every key, report."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx2
import pandas as pd
import pytest

from patchpulse.config import LabSettings, Settings
from patchpulse.labeling.gold import AUDIT_FILE, CLAUDE_LABELS_FILE, SAMPLE_FILE
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.labeling.topics_v2 import ASKED
from patchpulse.models import topics_cli
from patchpulse.models.cli import main
from patchpulse.models.snapshot import Snapshot

REPO = Path(__file__).resolve().parents[2]
KEYS = {
    "PP_GEMINI_API_KEY": "fake-main",
    "KEY_PROJECT1": "fake-one",
    "KEY_PROJECT2": "fake-two",
}
TEXT = "SECRET-TEXT"


def snapshot() -> Snapshot:
    rows = [
        {
            "review_id": i,
            "appid": i % 3,
            "language": "english",
            "voted_up": True,
            "text": f"{TEXT} {i} " + ("mods" if i % 5 == 0 else "devs" if i % 5 == 1 else "psn"),
        }
        for i in range(1, 1201)
    ]
    games = pd.DataFrame({"appid": [0, 1, 2], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[httpx2.Request]:
    """A lab with 60 gold reviews (20 dev, 40 test) and a fake Google; returns its requests."""
    for name in list(os.environ):
        if name.startswith(("PP_", "MLFLOW_", "KEY_")):
            monkeypatch.delenv(name)
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    models = (REPO / "config" / "models.yaml").read_text("utf-8")
    fast = models.replace("rpm: 200\n", "rpm: 200000\n").replace("tpm: 50000\n", "tpm: 90000000\n")
    (tmp_path / "config" / "models.yaml").write_text(fast, encoding="utf-8")  # no waiting
    gold = tmp_path / "data" / "gold"
    gold.mkdir(parents=True)
    ids = list(range(1, 61))
    split = ["dev"] * 20 + ["test"] * 40
    pd.DataFrame({"review_id": ids, "split": split}).to_csv(gold / SAMPLE_FILE, index=False)
    pd.DataFrame({"review_id": []}).to_csv(gold / AUDIT_FILE, index=False)
    pd.DataFrame({"review_id": ids, "aspects": ["content", "none"] * 30}).to_csv(
        gold / CLAUDE_LABELS_FILE, index=False
    )
    monkeypatch.setattr(topics_cli, "load_snapshot", lambda _: snapshot())
    sent: list[httpx2.Request] = []

    def google(self: httpx2.Client, request: httpx2.Request, **kwargs: object) -> httpx2.Response:
        sent.append(request)
        body = json.loads(request.content)
        answers = {
            key: {"type": "noul", "noul": 0.9 if key == "content" else 0.0}
            for key in body["questions"]
        }
        usage = {"total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100}
        return httpx2.Response(200, json={"answers": answers, "usage": usage}, request=request)

    monkeypatch.setattr(httpx2.Client, "send", google)
    return sent


def pilot_dir(tmp_path: Path) -> Path:
    return tmp_path / "data" / "local" / topics_cli.PILOT_DIR


def test_the_extra_keys_never_reach_azures_settings() -> None:
    assert {"key_project1", "key_project2"} <= set(LabSettings.model_fields)
    assert not [name for name in Settings.model_fields if name.startswith("key_")]


def test_draw_writes_the_batches_once(
    lab: list[httpx2.Request], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["topics", "draw"]) == 0

    sample = pd.read_csv(pilot_dir(tmp_path) / "sample.csv")
    assert len(sample) == 500
    assert sample["review_id"].min() > 60  # never a gold review
    lines = (pilot_dir(tmp_path) / "batch-1.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 100
    assert set(json.loads(lines[0])) == {"id", "game", "language", "thumbs", "text"}
    assert TEXT not in capsys.readouterr().out
    assert lab == []

    assert main(["topics", "draw"]) == 2  # labels would no longer match their reviews
    assert "already" in capsys.readouterr().err


def test_check_counts_the_requests_and_sends_none(
    lab: list[httpx2.Request], capsys: pytest.CaptureFixture[str]
) -> None:
    main(["topics", "draw"])

    assert main(["topics", "ask", "--check"]) == 0

    out = capsys.readouterr().out
    assert "3 keys" in out
    assert "gemini-decision-2, prompt d1, gold dev and test: 0 of 60 answered" in out
    assert "gemini-decision-1, prompt d1, gold test: 0 of 40 answered" in out
    assert "gemini-decision-2, prompt d2, pilot: 0 of 500 answered" in out
    assert lab == []
    assert not any(key in out for key in KEYS.values())


def test_ask_uses_every_key_and_resumes(
    lab: list[httpx2.Request],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["topics", "draw"])

    assert main(["topics", "ask"]) == 0

    assert len(lab) == 600
    assert {r.headers["x-goog-api-key"] for r in lab} == set(KEYS.values())
    captured = capsys.readouterr()
    assert not any(key in captured.out + captured.err for key in KEYS.values())
    assert TEXT not in captured.out + captured.err
    counts = [json.loads(p.read_text()) for p in (tmp_path / "data/local").glob("gemini_usage*")]
    assert len(counts) == 3  # one count per project: their quotas are separate
    assert sum(n for c in counts for n in c["requests"].values()) == 600

    assert main(["topics", "ask"]) == 0
    assert len(lab) == 600


def test_the_same_key_twice_is_one_project(
    lab: list[httpx2.Request], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("KEY_PROJECT1", KEYS["PP_GEMINI_API_KEY"])
    main(["topics", "draw"])

    assert main(["topics", "ask", "--check"]) == 0
    assert "2 keys" in capsys.readouterr().out


def test_smoke_tries_each_key_with_an_invented_review(
    lab: list[httpx2.Request], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["topics", "ask", "--smoke"]) == 0

    out = capsys.readouterr().out
    assert [f"key {n}: 100 tokens; yes: content 0.90" in out for n in (1, 2, 3)] == [True] * 3
    assert len(lab) == 3
    assert all("Stutters every few seconds" in str(r.content) for r in lab)
    assert not any(key in out for key in KEYS.values())


def test_report_needs_every_answer_and_label(
    lab: list[httpx2.Request], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["topics", "draw"])
    assert main(["topics", "report"]) == 2
    assert "topics ask" in capsys.readouterr().err

    main(["topics", "ask"])
    assert main(["topics", "report"]) == 2
    assert "labels-1.csv" in capsys.readouterr().err

    for k in range(1, 6):
        lines = (pilot_dir(tmp_path) / f"batch-{k}.jsonl").read_text("utf-8").splitlines()
        rows = [f"{json.loads(line)['id']},content,why" for line in lines]
        (pilot_dir(tmp_path) / f"labels-{k}.csv").write_text(
            "\n".join(["id,aspects,reason", *rows]), encoding="utf-8"
        )
    assert main(["topics", "report"]) == 0

    pilot = (tmp_path / topics_cli.PILOT_REPORT).read_text("utf-8")
    decision = (tmp_path / topics_cli.DECISION_REPORT).read_text("utf-8")
    assert "| content | 500 | 500 | 1.00 | pass |" in pilot
    assert "**Switch**" in decision
    assert TEXT not in pilot + decision
    assert len(ASKED) == 14
    assert len(ASPECTS) == 10
