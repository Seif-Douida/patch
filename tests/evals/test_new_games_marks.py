"""The test on new games: its four marks on planted results, what follows from each, and the list
its causes are read from."""

from __future__ import annotations

from datetime import date, timedelta
from math import inf
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.evals.new_games import FOLDER
from patchpulse.evals.new_games_marks import (
    Cause,
    better_than_chance,
    cause,
    consequences,
    hidden_list,
    judge,
    levels_table,
    read_new_marks,
    render_report,
)
from patchpulse.evals.verdict_dates import DateCase, Outcome

REPO = Path(__file__).resolve().parents[2]
MARKS = read_new_marks(REPO / FOLDER / "marks.yaml")
NAMES = {1: "First Game", 2: "Second Game"}
GOOD = Cause(judged=20, right=16, untold=2)


def planted(
    *, updates: int, quiet: int, awards: int = 0, late: int = 0, real: int = 200
) -> pd.DataFrame:
    """Two games that share `real` updates, 2,000 quiet dates, 200 near awards weeks and 400 late
    ones; the arguments say how many of each are named, spread over both games and the months."""
    rows = []
    sizes = {"update": real, "quiet": 2_000, "awards": 200, "late": 400}
    for (group, size), named in zip(sizes.items(), (updates, quiet, awards, late), strict=True):
        chosen = {round(k * size / named) for k in range(named)} if named else set()
        for k in range(size):
            level = "likely" if k in chosen else "clear" if k % 5 == 0 else "none"
            start = date(2024, 3, 1) + timedelta(days=k * 900 // size)
            rows.append((group, 1 + k % 2, start.isoformat(), "", level, 80, 70, False, "sale", ""))
    columns = ["group", "appid", "start", "hides", "level", "before", "after", "old_rule",
               "doubts", "error"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def failed(levels: pd.DataFrame) -> list[str]:
    return [row.mark for row in judge(levels, MARKS) if not row.ok]


def test_the_marks_are_the_approved_ones() -> None:
    assert (MARKS.wrong_at_most, MARKS.ratio_at_least, MARKS.late_at_most) == (0.01, 5, 0.01)
    assert (MARKS.cause_at_least, MARKS.judged_at_least, MARKS.named_at_least) == (0.7, 10, 10)


def test_rules_like_todays_pass() -> None:
    assert failed(planted(updates=14, quiet=4)) == []


def test_each_mark_can_fail() -> None:
    assert failed(planted(updates=60, quiet=10, awards=20)) == ["wrong"]
    assert failed(planted(updates=14, quiet=20)) == ["ratio"]
    assert failed(planted(updates=14, quiet=4, late=5)) == ["late"]


def test_the_ratio_compares_a_game_with_itself() -> None:
    """All updates named are in a game that is named at any date: 40 in 100 against 400 in 1,000."""
    levels = planted(updates=0, quiet=0)
    ones = levels[levels.appid == 1]
    levels.loc[ones[ones.group == "update"].index[:40], "level"] = "likely"
    levels.loc[ones[ones.group == "quiet"].index[:400], "level"] = "likely"

    assert better_than_chance(levels).ratio == pytest.approx(1.0)


def test_no_pretend_update_named_is_a_ratio_without_end() -> None:
    found = better_than_chance(planted(updates=14, quiet=0))

    assert (found.ratio, found.low) == (inf, inf)


def test_a_date_that_broke_counts_against_the_rules() -> None:
    levels = planted(updates=14, quiet=0)
    broken = levels[levels.group == "quiet"].index[:30]
    levels.loc[broken, ["level", "error"]] = ["", "ValueError: nothing"]

    assert failed(levels) == ["wrong"]


@pytest.mark.parametrize(
    ("levels", "read", "expected"),
    [
        (planted(updates=14, quiet=4), GOOD, ("as_built",)),
        (planted(updates=14, quiet=4), None, ("cause_unread",)),
        (planted(updates=14, quiet=4), Cause(20, 9, 0), ("timing_only",)),
        (planted(updates=14, quiet=4), Cause(9, 9, 5), ("cause_unsettled",)),
        (planted(updates=30, quiet=30, awards=0), GOOD, ("no_names",)),  # mark 1
        (planted(updates=14, quiet=4, late=5), GOOD, ("no_names",)),
        (planted(updates=14, quiet=20), GOOD, ("more_than_chance",)),
        (planted(updates=14, quiet=20), Cause(20, 9, 0), ("more_than_chance", "timing_only")),
        (planted(updates=9, quiet=0), GOOD, ("not_shown",)),
        (planted(updates=9, quiet=30), GOOD, ("no_names",)),
        (planted(updates=10, quiet=20, real=400), GOOD, ("no_names",)),  # low end under 2
    ],
)
def test_what_follows_was_decided_before(
    levels: pd.DataFrame, read: Cause | None, expected: tuple[str, ...]
) -> None:
    assert consequences(judge(levels, MARKS), read, MARKS) == expected


# The list the causes are read from.


def test_the_readers_list_says_nothing_of_the_verdict() -> None:
    levels = planted(updates=12, quiet=4)
    listed = hidden_list(levels, NAMES)

    assert listed.reader.columns.tolist() == ["id", "game", "date", "before", "after"]
    assert len(listed.reader) == 24  # as many clear changes where no update was named
    assert listed.key.named.sum() == 12
    assert set(listed.key.level) == {"likely", "clear"}
    order = listed.key.sort_values("id").named.tolist()
    assert order not in (sorted(order), sorted(order, reverse=True))
    pd.testing.assert_frame_equal(hidden_list(levels, NAMES).reader, listed.reader)


def test_few_clear_changes_are_all_listed() -> None:
    levels = planted(updates=100, quiet=4)
    clear = ((levels.group == "update") & (levels.level == "clear")).sum()

    assert len(hidden_list(levels, NAMES).reader) == 100 + clear


def test_both_is_right_only_when_the_report_names_both() -> None:
    levels = planted(updates=12, quiet=4)
    key = hidden_list(levels, NAMES).key
    named = key[key.named].id.tolist()
    replies = [("update", "")] * 6 + [("both", "sale"), ("both", "free_days"), ("other", "sale"),
                                      ("cant_tell", "")] + [("update", "")] * 2  # fmt: skip
    answers = pd.DataFrame(
        [(i, *reply, "https://example.com", "") for i, reply in zip(named, replies, strict=True)]
        + [(i, "other", "", "", "") for i in key[~key.named].id],
        columns=["id", "answer", "other", "link", "note"],
    )

    assert cause(key, answers) == Cause(judged=11, right=9, untold=1)


def test_an_answer_that_is_missing_or_unknown_is_refused() -> None:
    key = hidden_list(planted(updates=12, quiet=4), NAMES).key
    answers = pd.DataFrame({"id": key.id, "answer": "update", "other": "", "link": "", "note": ""})

    with pytest.raises(ValueError, match="no answer"):
        cause(key, answers.iloc[1:])
    with pytest.raises(ValueError, match="maybe"):
        cause(key, answers.assign(answer="maybe"))


# The files.


def test_every_date_is_written_with_what_the_report_would_say(tmp_path: Path) -> None:
    done = Outcome(DateCase("late", 1, date(2025, 3, 1), hides=date(2025, 3, 5)), "none")
    broken = Outcome(DateCase("quiet", 2, date(2025, 4, 1)), None, "ValueError: no days")

    table = levels_table([done, broken])

    assert table.hides.tolist() == ["2025-03-05", ""]
    assert table.level.tolist() == ["none", ""]
    assert table.error.tolist() == ["", "ValueError: no days"]


def test_the_report_opens_with_the_marks_and_hides_no_failure() -> None:
    levels = planted(updates=14, quiet=20, late=5)
    text = render_report(levels, MARKS, NAMES, read=None, dropped=("Quiet Game",), changed=())

    assert text.index("Failed") < text.index("Second Game")
    assert "| Named days before the update that caused the change | 5 of 400 | at most 1% |" in text
    assert "Quiet Game" in text
    assert "| The update was really the cause, by the public record | not read yet |" in text


def test_a_changed_harness_is_named_in_the_report() -> None:
    levels = planted(updates=14, quiet=4)
    text = render_report(
        levels, MARKS, NAMES, read=GOOD, dropped=(), changed=("src/patchpulse/evals/new_games.py",)
    )

    assert "src/patchpulse/evals/new_games.py" in text
    assert "16 of 20" in text
