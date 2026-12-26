"""`patchpulse-evals verdict-dates`: the frozen dates, main's marks, the levels file and the exit
code."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from patchpulse.evals import cli
from patchpulse.evals.verdict_dates import DateCase, Outcome

REPO = Path(__file__).resolve().parents[2]
MANOR = 1363080
MARKS = """\
bundle: null
verdict_dates:
  wrong_established: {{quiet: 0, awards: 0, late: 0}}
  wrong_likely: {{quiet: {likely}, awards: 0, late: 0}}
  credited: 1
  established: 1
"""
OUTCOMES = [
    Outcome(DateCase("update", MANOR, date(2026, 5, 1)), "established"),
    Outcome(DateCase("quiet", MANOR, date(2026, 6, 1)), "likely"),
    Outcome(DateCase("late", MANOR, date(2026, 7, 1), hides=date(2026, 7, 5)), "none"),
]


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with the real freeze, one wrong "likely" and marks that allow it."""
    shutil.copytree(REPO / "evals", tmp_path / "evals")
    shutil.copytree(REPO / "config", tmp_path / "config")
    (tmp_path / "evals" / "thresholds.yaml").write_text(MARKS.format(likely=1), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def replayed(folder: Path, cases: object = None, *, workers: int) -> Sequence[Outcome]:
        return OUTCOMES

    monkeypatch.setattr(cli, "replay_all", replayed)
    return tmp_path


def run(*more: str) -> int:
    return cli.main(["verdict-dates", "--out", "out/levels.json", "--comment", "out/c.md", *more])


def main_folder(checkout: Path, *, likely: int) -> str:
    """What the workflow takes from main: its thresholds and its freeze."""
    folder = checkout / "main"
    folder.mkdir()
    (folder / "thresholds.yaml").write_text(MARKS.format(likely=likely), encoding="utf-8")
    shutil.copy(checkout / "evals" / "frozen.sha256", folder / "frozen.sha256")
    return str(folder)


def test_it_writes_every_level_and_the_comment(checkout: Path) -> None:
    assert run() == 0

    levels = json.loads((checkout / "out" / "levels.json").read_text(encoding="utf-8"))
    assert levels["levels"][2] == {
        "group": "late", "appid": MANOR, "start": "2026-07-01", "hides": "2026-07-05",
        "level": "none", "error": None,
    }  # fmt: skip
    comment = (checkout / "out" / "c.md").read_text(encoding="utf-8")
    assert comment.startswith("## Verdict check: passed")
    assert "Manor Lords, 1 June 2026" in comment


def test_a_pr_is_judged_by_mains_marks(checkout: Path) -> None:
    """Its own file allows the mistake; main's doesn't."""
    assert run("--main", main_folder(checkout, likely=0)) == 1

    comment = (checkout / "out" / "c.md").read_text(encoding="utf-8")
    assert comment.startswith("## Verdict check: failed")
    assert "This PR changes the marks (wrong_likely)" in comment
    assert "evals/dates/" not in comment


def test_the_first_pr_with_the_check_is_judged_by_its_own(checkout: Path) -> None:
    folder = Path(main_folder(checkout, likely=0))
    (folder / "thresholds.yaml").write_text("bundle: null\n", encoding="utf-8")
    (folder / "frozen.sha256").write_text("ab  evals/incidents/a.yaml\n", encoding="utf-8")

    assert run("--main", str(folder)) == 0
    assert "This PR changes" not in (checkout / "out" / "c.md").read_text(encoding="utf-8")


def test_a_pr_that_changes_the_dates_says_so(checkout: Path) -> None:
    folder = Path(main_folder(checkout, likely=1))
    frozen = (folder / "frozen.sha256").read_text(encoding="utf-8")
    dates = next(line for line in frozen.splitlines() if "evals/dates/cases.csv" in line)
    (folder / "frozen.sha256").write_text(
        frozen.replace(dates, f"{'0' * 64}  evals/dates/cases.csv"), encoding="utf-8"
    )

    assert run("--main", str(folder)) == 0
    assert "This PR changes the dates themselves" in (checkout / "out" / "c.md").read_text(
        encoding="utf-8"
    )


def test_dates_edited_after_the_freeze_are_refused(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = checkout / "evals" / "dates" / "cases.csv"
    cases.write_text(cases.read_text(encoding="utf-8")[:-40], encoding="utf-8", newline="\n")

    assert run() == 2
    assert "evals/dates/cases.csv" in capsys.readouterr().err
