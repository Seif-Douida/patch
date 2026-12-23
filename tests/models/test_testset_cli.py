"""`patchpulse-ml testset`: draw, ask, pick, import and report on a small invented lab."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx2
import pandas as pd
import pytest

from patchpulse.ingest.games import load_games
from patchpulse.labeling import gold_v2
from patchpulse.labeling.gold import AUDIT_FILE, CLAUDE_LABELS_FILE, SAMPLE_FILE
from patchpulse.labeling.gold_v2 import RARE, Sizes, word_group
from patchpulse.labeling.taxonomy import format_aspects
from patchpulse.labeling.topics_v2 import TOPICS
from patchpulse.models import testset_cli, topics_cli, weighted_scores
from patchpulse.models.cli import main
from patchpulse.models.snapshot import Snapshot, incomplete_games

REPO = Path(__file__).resolve().parents[2]
SECRET = "SECRET-TEXT"
GAMES = """games:
- {appid: 1, name: A, genres: [RPG], role: both, backfill_start: 2025-01-01}
- {appid: 2, name: B, genres: [RPG], role: both, backfill_start: 2025-01-01}
- {appid: 3, name: C, genres: [RPG], role: tracked, backfill_start: 2025-01-01}
- {appid: 9, name: Donor, genres: [RPG], role: donor, backfill_start: 2025-01-01}
"""
SMALL = Sizes(
    per_game=60,
    frame={"english": 3000, "french": 1500},
    words=dict.fromkeys(RARE, 20),
    scan=500,
    teacher_picks=40,
)
RARE_TEXT = {
    0: "needs a psn account",
    1: "servers down",
    2: "love the mods",
    3: "toxic",
    # The same topics without their words: only the teacher finds them.
    4: "hidden access_drm",
    5: "hidden online_servers",
    6: "hidden third topic",
    7: "hidden fourth topic",
}
BY_TEXT = {
    "psn": "access_drm",
    "servers down": "online_servers",
    "love the mods": "mods",
    "toxic": "community",
    "hidden access": "access_drm",
    "hidden online": "online_servers",
    "hidden third": "mods",
    "hidden fourth": "community",
}


def true_topics(text: str) -> frozenset[str]:
    return frozenset({code for part, code in BY_TEXT.items() if part in text} or {"content"})


def snapshot() -> Snapshot:
    rows = [
        {
            "review_id": i,
            "appid": 1 + i % 3,
            "language": "french" if i // 3 % 3 == 0 else "english",
            "voted_up": True,
            "date": date(2025, 1, 1) + timedelta(days=i % 300),
            "text": f"{SECRET} {i} " + RARE_TEXT.get(i // 9 % 40, "plenty to do"),
        }
        for i in range(1, 9001)
    ]
    games = pd.DataFrame({"appid": [1, 2, 3], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Two old games with 120 gold reviews, one new game, and a Google that labels perfectly."""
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
    snap = snapshot()
    gold = snap.reviews[snap.reviews["appid"].isin([1, 2])].sample(120, random_state=0)
    folder = tmp_path / "data" / "gold"
    folder.mkdir(parents=True)
    gold[["review_id", "appid", "language"]].assign(split="test").to_csv(
        folder / SAMPLE_FILE, index=False
    )
    gold[["review_id"]].head(10).to_csv(folder / AUDIT_FILE, index=False)
    monkeypatch.setattr(testset_cli, "load_snapshot", lambda _: snap)
    monkeypatch.setattr(topics_cli, "load_snapshot", lambda _: snap)
    monkeypatch.setattr(testset_cli, "draw_test_set", _small(gold_v2.draw_test_set))
    monkeypatch.setattr(gold_v2, "AUDIT_ORDINARY", {"english": 20, "french": 10})
    monkeypatch.setattr(weighted_scores, "SCORE_SAMPLES", 50)
    sent: list[str] = []

    def google(self: httpx2.Client, request: httpx2.Request, **kwargs: object) -> httpx2.Response:
        body = json.loads(request.content)
        text = json.dumps(body)
        sent.append(text)
        asked = text.rsplit(SECRET, 1)[1]
        answers = {
            key: {"type": "noul", "noul": 0.9 if key in true_topics(asked) else 0.0}
            for key in body["questions"]
        }
        usage = {"total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100}
        return httpx2.Response(200, json={"answers": answers, "usage": usage}, request=request)

    monkeypatch.setattr(httpx2.Client, "send", google)
    return sent


def _small(draw: Callable[..., gold_v2.DrawnTestSet]) -> Callable[..., gold_v2.DrawnTestSet]:
    return lambda *args, **kwargs: draw(*args, **{**kwargs, "sizes": SMALL})


def label(folder: Path, *, wrong: int = 0) -> None:
    """Claude's labels for every batch in a folder: the true topics, but for the first `wrong`."""
    for batch in sorted(folder.glob("batch-*.jsonl")):
        rows = [json.loads(line) for line in batch.read_text("utf-8").splitlines()]
        with (
            (folder / batch.name.replace("batch", "labels"))
            .with_suffix(".csv")
            .open("w", encoding="utf-8", newline="") as out
        ):
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["id", "aspects", "reason"])
            for n, row in enumerate(rows):
                topics = true_topics(row["text"]) if n >= wrong else frozenset({"performance"})
                writer.writerow([row["id"], format_aspects(topics, TOPICS), "a reason"])


def test_the_test_set_from_draw_to_report(
    lab: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    local, committed = tmp_path / "data/local/testset_v2", tmp_path / "data/gold/v2"

    assert main(["testset", "draw"]) == 0
    assert lab == []
    extra = pd.read_csv(local / "extra" / SAMPLE_FILE)
    assert extra["group"].value_counts().to_dict() == {"words": 80, "new_game": 60}
    assert len(pd.read_csv(local / "gold" / SAMPLE_FILE)) == 120
    assert main(["testset", "draw"]) == 2  # its labels would no longer match

    assert main(["testset", "pick"]) == 2
    assert "0 of 260 answered" in capsys.readouterr().err
    assert main(["testset", "ask"]) == 0
    assert len(lab) == 260 + 500

    assert main(["testset", "pick"]) == 0
    sample = pd.read_csv(committed / SAMPLE_FILE)
    texts = snapshot().reviews.set_index("review_id")["text"]
    scan = json.loads((local / "scan.json").read_text("utf-8"))["review_ids"]
    hidden = {i for i in scan if "hidden" in texts[i]}
    assert sample["source"].value_counts().to_dict() == {
        "gold": 120,
        "words": 80,
        "new_game": 60,
        "teacher": len(hidden),
    }
    picked = sample[sample["source"] == "teacher"]["review_id"]
    assert set(picked) == hidden  # fewer than 40 per topic, so all of them
    assert all(word_group(texts[i]) is None for i in picked)
    assert sample["weight"].mean() == pytest.approx(1, abs=1e-3)
    # Every rare topic is in 2 reviews of 40, half of them with its words; the weights recover it.
    for code in RARE:
        found = [code in true_topics(texts[i]) for i in sample["review_id"]]
        assert sample["weight"][found].sum() / len(sample) == pytest.approx(2 / 40, rel=0.25)
    audit = pd.read_csv(committed / AUDIT_FILE)["review_id"]
    assert len(audit) == 90
    assert not set(audit) & set(pd.read_csv(tmp_path / "data/gold" / AUDIT_FILE)["review_id"])
    assert main(["testset", "pick"]) == 2

    assert main(["testset", "import"]) == 2  # nothing labelled yet
    for part in ("gold", "extra", "picked"):
        label(local / part, wrong=2)
    assert main(["testset", "import"]) == 0
    labels = pd.read_csv(committed / CLAUDE_LABELS_FILE)
    assert len(labels) == len(sample)
    assert set(labels.columns) == {"review_id", "aspects", "annotator", "guidelines_version"}

    assert main(["testset", "report"]) == 0
    report = (tmp_path / testset_cli.REPORT).read_text("utf-8")
    assert "## No person has checked these labels" in report
    assert "how closely two AI models agree" in report
    seif = labels.set_index("review_id").loc[list(audit), ["aspects"]].reset_index()
    seif.assign(unsure=False, labeled_at="2026-12-23").to_csv(
        committed / "labels_seif.csv", index=False
    )
    assert main(["testset", "report"]) == 0
    report = (tmp_path / testset_cli.REPORT).read_text("utf-8")
    assert "**passed**" in report
    assert "Mean kappa 1.00" in report
    assert "No person has checked" not in report

    out = capsys.readouterr()
    for text in (out.out, out.err, report, (committed / SAMPLE_FILE).read_text("utf-8")):
        assert SECRET not in text


def test_the_test_reviews_are_asked_before_the_scan(
    lab: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    main(["testset", "draw"])
    assert main(["testset", "ask", "--check"]) == 0

    out = capsys.readouterr().out
    assert out.index("test reviews: 0 of 260") < out.index("scan: 0 of 500")
    assert lab == []


def test_no_draw_while_a_game_is_half_downloaded(
    lab: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    whole = snapshot()
    late = whole.reviews[(whole.reviews["appid"] != 3) | (whole.reviews["date"] > date(2025, 6, 1))]
    monkeypatch.setattr(
        testset_cli, "load_snapshot", lambda _: Snapshot(late, whole.games, whole.patches)
    )

    assert main(["testset", "draw"]) == 2
    assert "whole history of C" in capsys.readouterr().err


def test_a_game_with_no_reviews_is_incomplete_and_a_donor_never_is(
    lab: list[str], tmp_path: Path
) -> None:
    games = load_games(tmp_path / "config" / "games.yaml")
    whole = snapshot()
    none_of_b = whole.reviews[whole.reviews["appid"] != 2]

    assert incomplete_games(whole, games) == []
    assert incomplete_games(Snapshot(none_of_b, whole.games, whole.patches), games) == ["B"]
