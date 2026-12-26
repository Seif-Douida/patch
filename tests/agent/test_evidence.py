"""What a report's window is compared with: the 14 days before it, Steam Awards weeks left out
(ADR-029 amendment 1)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from agent_fixtures import GAME, make_bundle
from agent_world import Scripted, World

from patchpulse.agent.bundle import (
    AspectRow,
    BucketRow,
    Bundle,
    DayRow,
    GameData,
    MentionRow,
    PatchRow,
)
from patchpulse.agent.evidence import Scope, bundle_scope, core_evidence
from patchpulse.agent.graph import ReportRequest, run_report
from patchpulse.agent.rules import CoreEvidence, change_in
from patchpulse.agent.timing import Start
from patchpulse.agent.tools import Tools, Trace
from patchpulse.causal.decompose import Decomposition, decompose
from patchpulse.causal.placebos import Change, spread_of
from patchpulse.ingest.events import EventKind, GameEvent

FIRST, LAST = date(2025, 7, 1), date(2025, 12, 31)
AWARDS_WEEK = (date(2025, 11, 24), date(2025, 12, 1))
UPDATE = date(2025, 12, 12)


def update_on(day: date) -> PatchRow:
    published = datetime.combine(day, time(12), UTC)
    return PatchRow("u", "u", published, day, "Update", "patch", "u")


def autumn(*, factor: int = 1, share: float = 0.7, update: date = UPDATE) -> GameData:
    """Six months of a game up to the end of 2025; in the Steam Awards week it gets `factor`
    times the reviews at a positive share of `share`."""
    rng = np.random.default_rng(12)
    days, buckets, aspects = [], [], []
    for i in range((LAST - FIRST).days + 1):
        day = FIRST + timedelta(days=i)
        counts = {"lt_2h": 30, "50h_200h": 70}
        good = {b: int(rng.binomial(n, 0.7)) for b, n in counts.items()}
        crashes = int(rng.binomial(30, 0.2))
        negatives, positives = 30, 70
        in_week = AWARDS_WEEK[0] <= day <= AWARDS_WEEK[1]
        if in_week and factor > 1:
            counts = {"lt_2h": 90 * factor, "50h_200h": 70 * factor}
            good = {b: round(n * share) for b, n in counts.items()}
            crashes, negatives, positives = 0, 30 * factor, 70 * factor
        buckets += [BucketRow(day, b, good[b], n) for b, n in counts.items()]
        days.append(DayRow(day, sum(good.values()), sum(counts.values()), sale=in_week, discount=0))
        aspects.append(AspectRow(day, "performance", crashes, negatives, 1, positives))
    return replace(
        make_bundle().games[0],
        days=tuple(days),
        buckets=tuple(buckets),
        aspects=tuple(aspects),
        patches=(update_on(update),),
        estimates=(),
        mentions=(),
    )


def evidence(game: GameData, horizon: int = 7) -> tuple[Scope, CoreEvidence]:
    bundle = make_bundle(game)
    scope = bundle_scope(bundle, "u", horizon)
    return scope, core_evidence(Tools(bundle, Trace()), scope)


def test_a_report_compares_with_the_two_weeks_before() -> None:
    scope, _ = evidence(autumn(update=date(2025, 10, 15)))

    assert scope.window == (date(2025, 10, 15), date(2025, 10, 21))
    assert scope.baseline == (date(2025, 10, 1), date(2025, 10, 14))


def test_an_awards_week_changes_nothing_in_the_days_before() -> None:
    scope, plain = evidence(autumn())
    _, lifted = evidence(autumn(factor=9, share=0.95))

    # 2 to 11 December, then 20 to 23 November.
    assert scope.baseline == (date(2025, 11, 20), date(2025, 12, 11))
    assert lifted.baseline == plain.baseline
    assert lifted.aspects == plain.aspects
    assert lifted.decomposition == plain.decomposition
    # Every tool counts the same reviews.
    assert plain.baseline["reviews"] == plain.decomposition["baseline_reviews"] == 14 * 100
    crashes = plain.aspects["aspects"]["performance"]["negative"]
    assert crashes["baseline_scored"] == 14 * 30
    assert plain.decomposition["intervals"]["total"][0] is not None


def test_an_awards_week_counts_in_the_updates_own_days() -> None:
    scope, lifted = evidence(autumn(factor=9, share=0.95, update=date(2025, 11, 20)))

    assert scope.window == (date(2025, 11, 20), date(2025, 11, 26))
    assert lifted.window["reviews"] == 4 * 100 + 3 * 160 * 9
    assert lifted.window["reviews"] == lifted.decomposition["window_reviews"]


def test_past_weeks_are_compared_with_two_ordinary_weeks_too() -> None:
    # Updates every six days: no quiet week, so every past week counts, those right after the
    # awards week included.
    update = date(2025, 12, 20)
    game = autumn(factor=9, share=0.95, update=update)
    posts = [replace(update_on(FIRST + timedelta(days=d)), patch_id=f"b{d}", bundle_id=f"b{d}")
             for d in range(0, 165, 6)]  # fmt: skip
    _, found = evidence(replace(game, patches=(*posts, *game.patches)))

    def split(start: date) -> Decomposition:
        ordinary = [start - timedelta(days=k) for k in range(1, 40)]
        ordinary = [d for d in ordinary if not AWARDS_WEEK[0] <= d <= AWARDS_WEEK[1]][:14]
        week = [start + timedelta(days=k) for k in range(7)]

        def counts(chosen: list[date]) -> dict[str, tuple[int, int]]:
            rows = [b for b in game.buckets if b.date in chosen]
            return {
                name: (
                    sum(b.positives for b in rows if b.bucket == name),
                    sum(b.totals for b in rows if b.bucket == name),
                )
                for name in ("lt_2h", "50h_200h")
            }

        return decompose(counts(ordinary), counts(week))

    now = split(update)
    starts = [update - timedelta(days=7 * k) for k in range(1, 53)]
    past = [split(start) for start in starts if start - timedelta(days=14) >= FIRST]
    spread = spread_of([Change(s.total, s.errors["total"]) for s in past])
    assert spread is not None
    half = spread.half_width(now.errors["total"])
    result = found.decomposition
    assert result["compared_with"] == {"weeks": len(past), "quiet": False}
    assert result["intervals"]["total"] == [round(now.total - half, 2), round(now.total + half, 2)]


def a_start(day: date, offset: int, *, on_time: bool) -> Start:
    """A fall that can only have started that day."""
    return Start(day, offset, on_time, first=day, last=day, up=False)


def test_the_evidence_says_when_the_change_started() -> None:
    """From the same days the report compares: the two ordinary weeks before, and the window."""
    game = autumn(update=date(2025, 10, 15))

    def falling_from(day: date) -> GameData:
        rows = (replace(r, positives=20) if r.date >= day else r for r in game.days)
        return replace(game, days=tuple(rows))

    _, on_the_day = evidence(falling_from(date(2025, 10, 15)), 14)
    _, late = evidence(falling_from(date(2025, 10, 23)), 14)
    # Eight times the reviews at 95% in the awards week: not a change before the update.
    _, after_awards = evidence(autumn(factor=8, share=0.95))

    assert on_the_day.start == a_start(date(2025, 10, 15), 0, on_time=True)
    assert late.start == a_start(date(2025, 10, 23), 8, on_time=False)
    assert not change_in(late).on_time
    assert after_awards.start is not None
    assert after_awards.start.on_time


def test_the_evidence_counts_the_mentions_of_the_days_compared() -> None:
    """The window, and the 14 ordinary days before: an awards week's reviews aren't counted."""
    game = autumn(factor=9)
    counted = tuple(
        MentionRow(
            d.date,
            negative=1000 if d.sale else 10,
            negative_mentions=1000 if d.sale else 4 if d.date >= UPDATE else 1,
            positive=90,
            positive_mentions=0,
        )
        for d in game.days
    )
    _, found = evidence(replace(game, mentions=counted))
    _, uncounted = evidence(game)

    assert found.mentions is not None
    negative = found.mentions["negative"]
    assert (negative["baseline_reviews"], negative["baseline_share"]) == (14 * 10, 10.0)
    assert (negative["window_reviews"], negative["window_share"]) == (7 * 10, 40.0)
    assert found.call_ids["mentions"]
    assert uncounted.mentions is not None
    assert "error" in uncounted.mentions


def test_the_evidence_holds_what_else_happened_around_the_update() -> None:
    """From three days before the update, as for a sale, to the last day compared."""
    game = autumn()

    def on(offset: int, kind: EventKind = EventKind.NEW_PRICE) -> GameEvent:
        return GameEvent(kind, UPDATE + timedelta(days=offset), None, str(offset))

    scope, found = evidence(replace(game, events=tuple(map(on, (-4, -3, 0, 6, 7)))))

    assert (scope.window[1] - UPDATE).days == 6
    assert [e["gid"] for e in found.events] == ["-3", "0", "6"]
    assert change_in(found).other_event
    assert found.call_ids["events"]
    _, quiet = evidence(game)
    assert quiet.events == ()
    assert not change_in(quiet).other_event


def fallen(game: GameData, day: date) -> GameData:
    """The game with 2 positive reviews in 10 from that day on, new and long-time players alike."""
    days = (replace(d, positives=20) if d.date >= day else d for d in game.days)
    buckets = (
        replace(b, positives=round(b.totals / 5)) if b.date >= day else b for b in game.buckets
    )
    return replace(game, days=tuple(days), buckets=tuple(buckets))


def test_a_question_about_some_days_is_dated_too() -> None:
    """Without an update: the change is dated within the days compared, and what came out then is
    listed."""
    bundle = make_bundle(fallen(autumn(update=date(2025, 10, 18)), date(2025, 10, 18)))
    window = (date(2025, 10, 15), date(2025, 10, 21))
    before = (date(2025, 10, 1), date(2025, 10, 14))
    scope = Scope(GAME, window, before, window[0], bundle_id=None, horizon=None, patch=None)

    found = core_evidence(Tools(bundle, Trace()), scope)

    assert found.start == a_start(date(2025, 10, 18), 3, on_time=False)
    assert found.estimate is None
    assert found.around is not None
    assert [(i["kind"], i["day"]) for i in found.around["items"]] == [("update", "2025-10-18")]


def test_no_estimate_is_asked_for_while_no_report_may_name_a_cause() -> None:
    bundle = make_bundle(autumn(update=date(2025, 10, 15)))
    off = replace(bundle, causal=replace(bundle.causal, names_causes=False))

    def tools_called(data: Bundle) -> list[str]:
        trace = Trace()
        core_evidence(Tools(data, trace), bundle_scope(data, "u", 7))
        return [c.tool for c in trace.calls]

    asked = tools_called(bundle)
    assert "estimate_patch_effect" in asked
    assert tools_called(off) == [t for t in asked if t != "estimate_patch_effect"]
    assert {"usual_level", "came_out"} <= set(asked)


def test_a_dated_change_lists_what_came_out_close_to_it() -> None:
    """The 3 days before the first day it can have started on, to the day after the last; without a
    date, the days of the window and the 3 before."""
    game = autumn(update=date(2025, 10, 15))

    _, dated = evidence(fallen(game, date(2025, 10, 17)), 14)
    _, flat = evidence(game, 14)

    assert dated.around is not None
    assert dated.around["window"] == ["2025-10-14", "2025-10-18"]
    assert flat.around is not None
    assert flat.around["window"] == ["2025-10-12", "2025-10-28"]
    assert dated.usual is not None
    assert dated.usual["level"] == 70


def test_a_recorded_baseline_call_reruns_identically() -> None:
    bundle = make_bundle(autumn(factor=9))
    tools = Tools(bundle, Trace())
    core_evidence(tools, bundle_scope(bundle, "u", 7))

    assert all(tools.rerun(call) == call.result for call in tools.trace.calls)


LEFT_OUT = "The baseline leaves out the days of the Steam Awards week"


@pytest.mark.parametrize(
    ("window", "baseline", "left_out"),
    [
        (("2025-12-12", "2025-12-18"), "2025-11-20 to 2025-12-11", True),
        (("2025-10-15", "2025-10-21"), "2025-10-01 to 2025-10-14", False),
        (("2025-07-10", "2025-07-16"), "2025-07-01 to 2025-07-09", False),  # its history's start
    ],
)
def test_the_model_is_told_what_a_question_is_compared_with(
    tmp_path: Path, window: tuple[str, str], baseline: str, left_out: bool
) -> None:
    seen: list[str] = []

    def draft(user: str) -> dict[str, Any]:
        seen.append(user)
        return {"findings": [], "claims": []}

    answers: dict[str, Callable[[str], dict[str, Any]]] = {
        "scope": lambda _: {"appid": GAME, "start": window[0], "end": window[1]},
        "gather": lambda _: {"calls": []},
        "draft": draft,
    }
    world = World(tmp_path, Scripted(answers))
    deps = replace(world.deps, bundle=make_bundle(autumn(update=date(2025, 9, 1))))

    run_report(ReportRequest.for_question("What happened then?"), deps)

    assert f"Window: {window[0]} to {window[1]}; baseline: {baseline}" in seen[0]
    assert (LEFT_OUT in seen[0]) is left_out
