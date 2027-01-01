"""Scoring a report against an incident, on hand-made reports and traces: whether its verdict is
right, whether it lists the event, the alarms on controls, the window's overlap, the direction, and
the claim, tool-call and named-cause counts."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from eval_fixtures import (
    WINDOW,
    aspects_call,
    claim,
    hypotheses,
    incident,
    record,
    report,
    told,
)

from patchpulse.agent.graph import Refusal
from patchpulse.agent.report import (
    Draft,
    WithheldClaim,
)
from patchpulse.agent.tools import ToolCall, Trace
from patchpulse.agent.verdict import Around, Level
from patchpulse.evals.scoring import (
    ClaimStats,
    ToolCallStats,
    causes_named,
    claim_stats,
    score_case,
    tool_call_stats,
    window_iou,
)


@pytest.mark.parametrize(
    ("level", "after", "right"),
    [
        ("clear", 65, True),
        ("back", 65, True),  # a clear change too, back to the usual level
        ("clear", 95, False),  # clear, the other way
        ("none", 82, False),
        ("no_data", 65, False),
    ],
)
def test_an_event_needs_a_clear_change_in_its_direction(
    level: Level, after: int, right: bool
) -> None:
    score = score_case(incident("patch", direction="negative"), record(told(level, after=after)))

    assert (score.level, score.verdict_right, score.change_alarm) == (level, right, False)


def test_a_quiet_period_needs_no_clear_change() -> None:
    control = incident("no_change", direction="none")

    def scored(level: Level) -> tuple[bool | None, bool]:
        score = score_case(control, record(told(level)))
        return score.verdict_right, score.change_alarm

    assert scored("none") == (True, False)
    assert scored("no_data") == (True, False)  # it claims nothing
    assert scored("clear") == (False, True)
    assert scored("back") == (False, True)


def test_a_launch_has_nothing_before_it_to_compare() -> None:
    launch = score_case(incident("launch_performance"), record(told("no_data")))

    assert (launch.verdict_right, launch.event_listed) == (None, None)


@pytest.mark.parametrize("cause", ["patch", "pricing_sale", "off_topic"])
def test_a_game_too_new_for_a_verdict_isnt_scored(cause: str) -> None:
    """No report can call a change clear there, so neither answer says anything about it."""
    early = incident(cause, enough_history=False)

    for level in ("no_data", "clear"):
        score = score_case(early, record(told(level)))
        assert (score.verdict_right, score.event_listed) == (None, None)


def test_a_refusal_is_wrong_and_raises_no_alarm() -> None:
    refused = record(Refusal("no"), window=None)

    event = score_case(incident("patch"), refused)
    quiet = score_case(incident("no_change", direction="none"), refused)

    assert (event.level, event.verdict_right, event.event_listed) == ("refused", False, False)
    assert (quiet.verdict_right, quiet.change_alarm) == (False, False)


@pytest.mark.parametrize(
    ("kind", "days", "listed"),
    [
        ("update", 0, True),
        ("hotfix", 1, True),  # Steam's day and the studio's can differ by one
        ("content", -1, True),
        ("update", 2, False),  # another update
        ("sale", 0, False),
    ],
)
def test_an_update_is_listed_by_its_day(kind: str, days: int, listed: bool) -> None:
    item = Around(kind=kind, day=WINDOW[0] + timedelta(days=days))

    assert score_case(incident("patch"), record(told("clear", item))).event_listed is listed


@pytest.mark.parametrize(
    ("kind", "day", "listed"),
    [
        ("sale", WINDOW[0] - timedelta(days=3), True),
        ("discount", WINDOW[1], True),
        ("free_days", WINDOW[0], True),
        ("sale", WINDOW[0] - timedelta(days=4), False),
        ("update", WINDOW[0], False),
        ("awards_week", WINDOW[0], False),
    ],
)
def test_a_sale_is_listed_near_its_window(kind: str, day: date, listed: bool) -> None:
    sale = incident("pricing_sale", direction="negative")

    assert (
        score_case(sale, record(told("clear", Around(kind=kind, day=day)))).event_listed is listed
    )


def test_only_updates_and_sales_can_be_listed() -> None:
    """A report follows no news about a studio, so a review bomb's trigger is never on its list."""
    bomb = score_case(incident("off_topic"), record(told("clear")))

    assert (bomb.verdict_right, bomb.event_listed) == (True, None)


def test_window_iou() -> None:
    first = date(2025, 9, 1)

    assert (
        window_iou(
            (first, first + timedelta(days=6)),
            (first + timedelta(days=3), first + timedelta(days=9)),
        )
        == 0.4
    )
    assert (
        window_iou(
            (first, first + timedelta(days=6)),
            (first + timedelta(days=7), first + timedelta(days=9)),
        )
        == 0.0
    )
    assert window_iou(WINDOW, WINDOW) == 1.0
    refused = score_case(incident(), record(Refusal("no"), window=None))
    assert (refused.window_iou, refused.level) == (0.0, "refused")


def test_direction() -> None:
    def moved(direction: str, change: float | None) -> bool | None:
        result = told("clear").model_copy(update={"hypotheses": hypotheses(total_change=change)})
        cause = "no_change" if direction == "none" else "patch"
        return score_case(incident(cause, direction=direction), record(result)).direction_ok

    assert moved("negative", -3.1) is True
    assert moved("negative", None) is False
    assert moved("positive", -3.1) is False
    assert moved("none", -3.1) is None


def test_a_run_from_before_the_verdicts_is_refused() -> None:
    with pytest.raises(ValueError, match="record it again"):
        score_case(incident(), record(report(hypotheses())))


def test_claim_and_tool_call_stats() -> None:
    shipped = (claim("c1", "Crashes rose."), claim("c2", "The share fell 3 points.", reworded=True))
    withheld = (
        WithheldClaim(claim=claim("c3", "Reviews fell 77 points."), rule="V2"),
        WithheldClaim(claim=claim("c4", "Quoted text."), rule="V7"),
        WithheldClaim(claim=claim("c5", "Wrong number."), rule="V2"),
    )
    drafted = Draft(findings=[], claims=[*shipped, *(w.claim for w in withheld)])
    search = {"appid": 1, "query": "crashes"}
    calls = (
        aspects_call(0.0, 0.0),
        ToolCall("r.2", "search_reviews", search, {"hits": []}),
        ToolCall("r.3", "search_reviews", search, {"hits": []}),
        ToolCall("r.4", "get_patch_notes", {"patch_id": "p9"}, {"error": "no patch p9"}),
        ToolCall("r.5", "search_reviews", {"appid": 1, "query": "x"},
                 {"error": "search_reviews wasn't recorded for this run"}),
    )  # fmt: skip

    stats = claim_stats(
        record(report(hypotheses(), claims=shipped, withheld=withheld), draft=drafted)
    )

    assert stats == ClaimStats(
        drafted=5, shipped=2, reworded=1, withheld_by_rule={"V2": 2, "V7": 1}
    )
    assert claim_stats(record(Refusal("no"))) is None
    assert claim_stats(record(report(hypotheses(), basic=True))) is None
    assert tool_call_stats(Trace(calls=list(calls))) == ToolCallStats(
        planned=4, errors=1, repeats=1
    )


def test_a_cause_is_named_by_causal_words_or_type_unless_hedged() -> None:
    typed = claim("c1", "The update caused the drop.", claim_type="causal")
    worded = claim("c2", "Reviews fell because of the sale.")
    plain = claim("c3", "The update shipped on 2 Sep.")
    hedged = claim("c4", "The update caused the drop, perhaps.", claim_type="causal", reworded=True)
    drafted = Draft(findings=[], claims=[typed, worded, plain])
    kept = report(
        hypotheses(),
        claims=(plain, hedged),
        withheld=(WithheldClaim(claim=typed, rule="V4"), WithheldClaim(claim=worded, rule="V5")),
    )
    let_in = report(hypotheses(), claims=(worded, plain))

    assert causes_named(record(kept, draft=drafted)) == (2, 0)
    assert causes_named(record(let_in, draft=drafted)) == (2, 1)
    assert causes_named(record(Refusal("no"))) == (0, 0)
