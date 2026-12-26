"""`patchpulse-evals new-games`: the steps in order, once, and never on changed rules."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from new_games_fixtures import locked_checkout

from patchpulse.evals import cli, new_games_cli
from patchpulse.evals.new_games import FOLDER
from patchpulse.evals.verdict_dates import DateCase, Outcome
from patchpulse.ingest.games import load_games


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The locked files, 30 reviews a day for every game but the last, which gets 5, and a replay
    that names every update."""
    locked_checkout(tmp_path, monkeypatch)
    games = load_games(FOLDER / "games.yaml")
    rows = [
        (g.appid, g.backfill_start + timedelta(days=k), 4, 5 if g is games[-1] else 30)
        for g in games
        for k in range(3)
    ]
    daily = pd.DataFrame(rows, columns=["appid", "date", "positives", "reviews"])
    daily.to_parquet(FOLDER / "daily.parquet", index=False)

    def replayed(folder: Path, cases: Sequence[DateCase], *, workers: int) -> list[Outcome]:
        return [Outcome(c, "likely" if c.group == "update" else "none") for c in cases]

    monkeypatch.setattr(new_games_cli, "replay_all", replayed)
    return tmp_path


def run(*step: str) -> int:
    return cli.main(["new-games", *step])


def test_the_posts_give_the_updates_and_the_comparison_games_keep_theirs(checkout: Path) -> None:
    (FOLDER / "daily.parquet").unlink()
    games = load_games(FOLDER / "games.yaml")
    known = checkout / "evals" / "dates"
    known.mkdir()
    (known / "updates.csv").write_text("appid,date\n2050650,2025-01-02\n", encoding="utf-8")
    item = {
        "gid": "7", "appid": games[0].appid, "title": "Patch 1.2 is live", "url": "",
        "contents": "", "date": 1748779200, "feedname": "steam_community_announcements",
        "feedlabel": "", "tags": [],
    }  # fmt: skip
    posts = {str(g.appid): [item] if g is games[0] else [] for g in games}
    (checkout / "posts.json").write_text(json.dumps(posts), encoding="utf-8")

    assert run("posts", "posts.json") == 0

    assert (FOLDER / "updates.csv").read_text(encoding="utf-8").splitlines() == [
        "appid,date", f"{games[0].appid},2025-06-01", "2050650,2025-01-02"
    ]  # fmt: skip
    assert run("posts") == 2


def test_the_test_is_run_once(checkout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    quiet = load_games(FOLDER / "games.yaml")[-1]

    assert run("run") == 0
    levels = pd.read_parquet(FOLDER / "levels.parquet")
    assert quiet.appid not in set(levels.appid)
    assert "passed: Named an update when there was none: 0 of" in capsys.readouterr().out

    assert run("run") == 2
    assert "these games are spent" in capsys.readouterr().err


def test_a_changed_rule_stops_it(checkout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with (checkout / "src/patchpulse/agent/verdict.py").open("ab") as handle:
        handle.write(b"\n")

    assert run("run") == 2
    assert "verdict.py" in capsys.readouterr().err
    assert not (FOLDER / "levels.parquet").exists()


def test_the_report_waits_for_the_causes_then_counts_them(checkout: Path) -> None:
    run("run")
    assert run("report") == 0
    report = checkout / "reports" / "evals" / "new-games.md"
    assert "not read yet" in report.read_text(encoding="utf-8")

    listed = pd.read_csv(FOLDER / "cause-list.csv")
    answers = listed[["id"]].assign(answer="update", other="", link="https://example.com", note="")
    answers.to_csv(FOLDER / "cause-answers.csv", index=False)
    assert run("report") == 0
    text = report.read_text(encoding="utf-8")
    assert f"{len(listed)} of {len(listed)}" in text
    assert "The verdicts go live as built." in text
    assert "## Every update it named" in text


def test_nothing_is_drawn_or_locked_after_the_download(checkout: Path) -> None:
    assert run("draw") == 2
    assert run("lock") == 2


def test_the_plan_needs_the_lock(checkout: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (FOLDER / "lock.sha256").unlink()
    (FOLDER / "daily.parquet").unlink()

    assert run("plan") == 2
    assert "nothing is locked" in capsys.readouterr().err
