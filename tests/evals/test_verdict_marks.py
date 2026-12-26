"""The verdict check's marks (ADR-031): fixed limits in evals/thresholds.yaml, and its comment."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from patchpulse.agent.verdict import Level
from patchpulse.evals.verdict_dates import DateCase, Group, Outcome
from patchpulse.evals.verdict_marks import Marks, check, read_marks, render_verdict_comment

REPO = Path(__file__).resolve().parents[2]
MARKS = Marks(
    wrong_established={"quiet": 0, "awards": 0, "late": 0},
    wrong_likely={"quiet": 2, "awards": 0, "late": 1},
    credited=3,
    established=1,
)
GAMES = {1: "Manor Lords"}


def outcomes(group: Group, *levels: Level | None) -> list[Outcome]:
    """One date a level, a day apart; None for one that raised."""
    first = {"update": 1, "quiet": 2, "awards": 3, "late": 4}[group]
    return [
        Outcome(
            DateCase(group, 1, date(2026, first, 1) + timedelta(days=k)),
            level,
            None if level else "ValueError: broken",
        )
        for k, level in enumerate(levels)
    ]


def at_the_limits() -> list[Outcome]:
    return [
        *outcomes("update", "established", "likely", "likely", "clear", "none"),
        *outcomes("quiet", "likely", "likely", "clear", "none", "no_data"),
        *outcomes("awards", "clear", "none"),
        *outcomes("late", "likely", "clear"),
    ]


def test_results_at_every_limit_pass() -> None:
    result = check(at_the_limits(), MARKS)

    assert result.passed
    assert all(row.ok for row in result.rows)


@pytest.mark.parametrize(
    ("mark", "group", "level"),
    [
        ("wrong_established.quiet", "quiet", "established"),
        ("wrong_established.awards", "awards", "established"),
        ("wrong_established.late", "late", "established"),
        ("wrong_likely.quiet", "quiet", "likely"),
        ("wrong_likely.awards", "awards", "likely"),
        ("wrong_likely.late", "late", "likely"),
        ("no_verdict", "quiet", None),
    ],
)
def test_one_more_mistake_than_allowed_fails(mark: str, group: Group, level: Level | None) -> None:
    result = check([*at_the_limits(), *outcomes(group, level)], MARKS)

    assert result.breaches == (mark,)


def test_rules_that_never_credit_an_update_fail_too() -> None:
    """Holding everything back makes no mistake and says nothing."""
    fewer = [o for o in at_the_limits() if o.level != "likely" or o.case.group != "update"]
    unsure = [o for o in at_the_limits() if o.level != "established"]

    assert check(fewer, MARKS).breaches == ("credited",)
    assert check(unsure, MARKS).breaches == ("credited", "established")


def test_the_comment_names_the_wrong_credits_and_the_failed_dates() -> None:
    result = check([*at_the_limits(), *outcomes("awards", "established", None)], MARKS)

    comment = render_verdict_comment(result, GAMES, commit="abc1234")

    assert comment.startswith("## Verdict check: failed (2 of 9 marks)")
    assert (
        "| Wrongly established, weeks around Steam Awards | 4 | 1 | at most 0 | FAIL |" in comment
    )
    assert "| Real updates credited | 5 | 3 | at least 3 | pass |" in comment
    assert "- Manor Lords, 1 March 2026 (weeks around Steam Awards): established" in comment
    assert "- Manor Lords, 2 March 2026 (weeks around Steam Awards): ValueError: broken" in comment
    assert "abc1234" in comment


def test_the_comment_says_when_the_pr_moves_its_own_goalposts() -> None:
    result = check(at_the_limits(), MARKS)

    plain = render_verdict_comment(result, GAMES, commit="abc1234")
    moved = render_verdict_comment(
        result, GAMES, commit="abc1234", changed_marks=("credited",), changed_dates=True
    )

    assert plain.startswith("## Verdict check: passed")
    assert "This PR changes" not in plain
    assert "This PR changes the marks (credited): main's apply until it merges." in moved
    assert "This PR changes the dates themselves (evals/dates/)" in moved


def test_a_long_list_of_mistakes_is_cut() -> None:
    many: list[Level | None] = ["likely"] * 60
    result = check([*at_the_limits(), *outcomes("late", *many)], MARKS)

    comment = render_verdict_comment(result, GAMES, commit="abc1234")

    assert comment.count("- Manor Lords") == 40
    assert "and 23 more" in comment


def test_the_repo_marks_are_the_adrs() -> None:
    marks = read_marks(REPO / "evals" / "thresholds.yaml")

    assert marks is not None
    assert set(marks.wrong_established.values()) == {0}


def test_marks_are_read_whole_or_refused(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    path.write_text("bundle: null\n", encoding="utf-8")
    assert read_marks(path) is None  # main before the check existed

    path.write_text(
        "verdict_dates:\n  wrong_established: {quiet: 0, awards: 0}\n"
        "  wrong_likely: {quiet: 1, awards: 0, late: 1}\n  credited: 1\n  established: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wrong_established"):
        read_marks(path)
