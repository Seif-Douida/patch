"""The core tools (plan Task 3, design D3): compact, JSON-able results read from the bundle, each
call recorded in the run's trace and re-executable for V2."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from agent_fixtures import (
    DATA_VERSION,
    GAME,
    LAST,
    NO_SYNTH_14,
    OTHER_GAME,
    PATCH_DAY,
    estimate,
    game_data,
    make_bundle,
)
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from patchpulse.agent.bundle import (
    AspectRow,
    BucketRow,
    DayRow,
    GameData,
    MentionRow,
    PatchRow,
)
from patchpulse.agent.llm_cache import ReplayCache
from patchpulse.agent.search import SNIPPET_CHARS, ReviewSearch
from patchpulse.agent.tools import Tools, Trace
from patchpulse.causal.decompose import Decomposition, decompose
from patchpulse.causal.store import NOT_RUN, StoredEstimate, serve
from patchpulse.ingest.events import EventKind, GameEvent
from patchpulse.labeling.taxonomy import ASPECTS, NO_REASON

D1, D2, D3 = date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 3)


def tiny_game(
    *,
    days: tuple[DayRow, ...] = (),
    aspects: tuple[AspectRow, ...] = (),
    buckets: tuple[BucketRow, ...] = (),
    mentions: tuple[MentionRow, ...] = (),
    events: tuple[GameEvent, ...] = (),
) -> GameData:
    return GameData(
        appid=GAME,
        name="Helldivers 2",
        genres="Action, Shooter",
        days=days,
        aspects=aspects,
        buckets=buckets,
        patches=(),
        estimates=(),
        mentions=mentions,
        events=events,
    )


def json_able(result: dict[str, object]) -> None:
    json.dumps(result, allow_nan=False)


def test_sentiment_timeseries_matches_hand_computed_wilson_intervals() -> None:
    game = tiny_game(
        days=(
            DayRow(D1, 8, 10, sale=True, discount=25),
            DayRow(D2, 0, 0, sale=False, discount=0),
            DayRow(D3, 5, 5, sale=False, discount=None),
        ),
        buckets=(
            BucketRow(D1, "lt_2h", 3, 4),
            BucketRow(D1, "10h_50h", 5, 6),
            BucketRow(D3, "lt_2h", 1, 1),
            BucketRow(D3, "unknown", 4, 4),
        ),
    )
    tools = Tools(make_bundle(game), Trace())

    daily = tools.sentiment_timeseries(GAME, D1, D3, "day")
    weekly = tools.sentiment_timeseries(GAME, D1, D3, "week")

    first, empty, last = daily["points"]
    # Wilson at 90% (z = 1.6449, the marts' macro): 8 of 10 gives 0.5408 to 0.9314 by hand.
    assert (first["start"], first["end"]) == ("2026-10-01", "2026-10-01")
    assert (first["reviews"], first["positives"], first["share"]) == (10, 8, 80.0)
    assert (first["lo90"], first["hi90"]) == (54.08, 93.14)
    assert (first["new_players"], first["new_players_share"]) == (4, 40.0)
    assert (first["sale_days"], first["discount_days"], first["max_discount"]) == (1, 1, 25)
    assert empty["reviews"] == 0
    assert (empty["share"], empty["lo90"], empty["hi90"], empty["new_players_share"]) == (
        None,
        None,
        None,
        None,
    )
    assert (empty["discount_days"], empty["max_discount"], empty["price_unknown_days"]) == (0, 0, 0)
    assert last["price_unknown_days"] == 1
    assert last["max_discount"] is None

    (week,) = weekly["points"]
    lo, hi = proportion_confint(13, 15, alpha=0.10, method="wilson")
    assert (week["start"], week["end"], week["reviews"], week["positives"]) == (
        "2026-10-01",
        "2026-10-03",
        15,
        13,
    )
    assert week["lo90"] == pytest.approx(100 * lo, abs=0.01)
    assert week["hi90"] == pytest.approx(100 * hi, abs=0.01)
    assert (week["sale_days"], week["discount_days"], week["price_unknown_days"]) == (1, 1, 1)
    assert weekly["total"] == {k: v for k, v in week.items()}
    json_able(daily)


def test_weeks_count_seven_days_from_the_start() -> None:
    tools = Tools(make_bundle(), Trace())

    first, last = PATCH_DAY - timedelta(days=14), PATCH_DAY + timedelta(days=6)
    result = tools.sentiment_timeseries(GAME, first, last, "week")

    spans = [(p["start"], p["end"]) for p in result["points"]]
    assert spans == [
        ("2026-08-27", "2026-09-02"),
        ("2026-09-03", "2026-09-09"),
        ("2026-09-10", "2026-09-16"),
    ]
    assert result["total"]["reviews"] == sum(p["reviews"] for p in result["points"])


def test_aspect_breakdown_two_proportion_intervals() -> None:
    def row(day: date, mentions: int, scored: int) -> AspectRow:
        return AspectRow(
            day, "performance", neg_mentions=mentions, neg_scored=scored, pos_mentions=0,
            pos_scored=0,
        )  # fmt: skip

    no_reason = AspectRow(
        D2, NO_REASON, neg_mentions=3, neg_scored=12, pos_mentions=0, pos_scored=0
    )
    game = tiny_game(aspects=(row(D1, 2, 25), row(D2, 4, 12), row(D3, 2, 8), no_reason))
    tools = Tools(make_bundle(game), Trace())

    result = tools.aspect_breakdown(GAME, (D2, D3), (D1, D1))

    negative = result["aspects"]["performance"]["negative"]
    assert (negative["window_mentions"], negative["window_scored"]) == (6, 20)
    assert (negative["baseline_mentions"], negative["baseline_scored"]) == (2, 25)
    assert (negative["window_share"], negative["baseline_share"], negative["change"]) == (
        30.0,
        8.0,
        22.0,
    )
    # Newcombe's interval from the two Wilson intervals, worked by hand: 2.81 to 41.13 points.
    assert (negative["lo90"], negative["hi90"]) == (2.81, 41.13)
    lo, hi = confint_proportions_2indep(6, 20, 2, 25, method="newcomb", compare="diff", alpha=0.1)
    assert negative["lo90"] == pytest.approx(100 * lo, abs=0.01)
    assert negative["hi90"] == pytest.approx(100 * hi, abs=0.01)
    positive = result["aspects"]["performance"]["positive"]
    assert (positive["window_share"], positive["change"], positive["lo90"]) == (None, None, None)
    assert list(result["aspects"]) == list(ASPECTS)  # every aspect, unmentioned ones at zero
    assert result["aspects"]["content"]["negative"]["window_scored"] == 0
    # The reviews that mention no aspect come beside the aspects, not among them.
    assert result["no_reason"]["negative"]["window_share"] == 25.0
    json_able(result)


def test_update_mentions_compares_the_share_that_mentions_an_update() -> None:
    days = tuple(DayRow(d, 40, 50, sale=False, discount=0) for d in (D1, D2, D3))
    counted = (
        MentionRow(D1, negative=10, negative_mentions=1, positive=40, positive_mentions=0),
        MentionRow(D2, negative=12, negative_mentions=4, positive=38, positive_mentions=2),
        MentionRow(D3, negative=8, negative_mentions=2, positive=0, positive_mentions=0),
    )
    tools = Tools(make_bundle(tiny_game(days=days, mentions=counted)), Trace())

    result = tools.update_mentions(GAME, (D2, D3), (D1, D1))

    assert result["negative"] == {
        "window_mentions": 6,
        "window_reviews": 20,
        "window_share": 30.0,
        "baseline_mentions": 1,
        "baseline_reviews": 10,
        "baseline_share": 10.0,
        "change": 20.0,
    }
    assert result["positive"]["change"] == 5.26  # 2 of 38 against none of 40
    nothing = tools.update_mentions(GAME, (D3, D3), (D1, D1))["positive"]
    assert (nothing["window_share"], nothing["change"]) == (None, None)
    json_able(result)


def test_update_mentions_needs_every_day_with_reviews_counted() -> None:
    days = tuple(DayRow(d, 40, n, sale=False, discount=0) for d, n in ((D1, 50), (D2, 50), (D3, 0)))
    first = MentionRow(D1, negative=10, negative_mentions=1, positive=40, positive_mentions=0)
    second = replace(first, date=D2)

    def asked(*counted: MentionRow) -> dict[str, Any]:
        tools = Tools(make_bundle(tiny_game(days=days, mentions=counted)), Trace())
        return tools.update_mentions(GAME, (D2, D3), (D1, D1))

    assert asked(first) == {"error": "1 of the days compared has no count of mentions yet"}
    assert asked() == {"error": "2 of the days compared have no count of mentions yet"}
    assert "error" not in asked(first, second)  # the third day has no reviews to count


def test_other_events_are_those_that_meet_the_days_asked() -> None:
    def event(kind: str, first: date, last: date | None) -> GameEvent:
        return GameEvent(EventKind(kind), first, last, f"{first:%m%d}")

    events = (
        event("free_days", date(2026, 9, 20), date(2026, 9, 30)),  # over the day before
        event("free_days", date(2026, 9, 25), D1),  # its last day is the first asked
        event("new_price", date(2026, 9, 30), None),  # a price starts once
        event("free_to_play", D3, None),
        event("free_days", D3, None),  # nobody said until when: its first day counts
        event("free_days", date(2026, 10, 4), date(2026, 10, 6)),
    )
    tools = Tools(make_bundle(tiny_game(events=events)), Trace())

    result = tools.other_events(GAME, (D1, D3))

    assert result["window"] == ["2026-10-01", "2026-10-03"]
    assert result["events"] == [
        {"kind": "free_days", "first": "2026-09-25", "last": "2026-10-01", "gid": "0925"},
        {"kind": "free_to_play", "first": "2026-10-03", "last": None, "gid": "1003"},
        {"kind": "free_days", "first": "2026-10-03", "last": None, "gid": "1003"},
    ]
    json_able(result)
    assert Tools(make_bundle(tiny_game()), Trace()).other_events(GAME, (D1, D3))["events"] == []


def quiet_days(last: date, count: int) -> tuple[DayRow, ...]:
    """That many days up to `last`, 80 of 100 reviews positive, never on sale."""
    first = last - timedelta(days=count - 1)
    return tuple(
        DayRow(first + timedelta(days=i), 80, 100, sale=False, discount=0) for i in range(count)
    )


def test_what_came_out_says_how_often_that_happens() -> None:
    events = (
        GameEvent(EventKind.FREE_DAYS, date(2026, 8, 1), date(2026, 8, 1), "0801"),
        GameEvent(EventKind.FREE_DAYS, D2, D2, "1002"),
    )
    # 200 days before 1 October: 198 periods of 3 days, 3 of which hold 1 August.
    tools = Tools(make_bundle(tiny_game(days=quiet_days(D3, 203), events=events)), Trace())

    result = tools.came_out(GAME, (D1, D3))

    assert result["window"] == ["2026-10-01", "2026-10-03"]
    assert [(i["kind"], i["day"], i["gid"]) for i in result["items"]] == [
        ("free_days", "2026-10-02", "1002")
    ]
    assert (result["often_pct"], result["often_days"]) == (round(100 * 3 / 198, 1), 200)
    json_able(result)
    assert tools.rerun(tools.trace.calls[-1]) == result

    young = Tools(make_bundle(tiny_game(days=quiet_days(D3, 60), events=events)), Trace())
    assert young.came_out(GAME, (D1, D3))["often_pct"] is None  # too little to say how often
    empty = tools.came_out(GAME, (date(2026, 9, 1), date(2026, 9, 3)))
    assert (empty["items"], empty["often_pct"]) == ([], None)


def test_the_usual_level_is_the_typical_month_before_that_day() -> None:
    fell = tuple(DayRow(d, 10, 100, sale=False, discount=0) for d in (D1, D2, D3))
    days = quiet_days(date(2026, 9, 30), 200) + fell
    tools = Tools(make_bundle(tiny_game(days=days)), Trace())

    result = tools.usual_level(GAME, D1)

    # Six months of 30 days, and 20 days of a seventh with reviews enough.
    assert result == {"appid": GAME, "before": "2026-10-01", "level": 80, "months": 7}
    json_able(result)
    assert Tools(make_bundle(tiny_game()), Trace()).usual_level(GAME, D1)["level"] is None


def test_estimate_patch_effect_serves_like_the_store() -> None:
    bundle = make_bundle()
    rows = game_data().estimates
    tools = Tools(bundle, Trace())

    served = tools.estimate_patch_effect("p2")  # a patch inside bundle p1
    explicit = tools.estimate_patch_effect("p1", method="its")
    asked_synth = tools.estimate_patch_effect("p1", method="synth")
    aspect = tools.estimate_patch_effect("p1", "aspect:performance")
    established = tools.estimate_patch_effect("p1", sample="established")

    def same(outcome: str, sample: str) -> list[StoredEstimate]:
        return [r for r in rows if (r.outcome, r.sample) == (outcome, sample)]

    calls = tools.trace.calls
    assert tools.estimate_rows(calls[0]) == serve(
        same("positive_share", "all"), "synth", fallback=True
    )
    assert tools.estimate_rows(calls[1]) == serve(
        same("positive_share", "all"), "its", fallback=False
    )
    assert (served["bundle_id"], served["bundle_start"], served["patch_ids"]) == (
        "p1",
        "2026-09-10",
        ["p1", "p2"],
    )
    assert served["default_method"] == "synth"
    seven, fourteen = served["horizons"]["7"], served["horizons"]["14"]
    assert (seven["method"], seven["effect"], seven["lo90"], seven["hi90"]) == (
        "synth",
        -12.25,
        -15.35,
        -9.75,
    )
    assert (seven["p_value"], seven["flags"], seven["donors"]) == (
        0.048,
        ["volume_spike"],
        [[1086940, 0.6], [892970, 0.4]],
    )
    assert seven["run_id"] == 51
    # synthetic control has no 14-day estimate: interrupted time series with synth's reason
    assert (fourteen["method"], fourteen["effect"]) == ("its", -10.0)
    assert fourteen["reason"].startswith("the comparison games are checked")
    assert [h["method"] for h in explicit["horizons"].values()] == ["its", "its"]
    # a method asked for by name is served as it is, without the fallback
    no_estimate = asked_synth["horizons"]["14"]
    assert (no_estimate["method"], no_estimate["effect"], no_estimate["reason"]) == (
        "synth",
        None,
        NO_SYNTH_14,
    )
    assert list(aspect["horizons"]) == ["7"]
    assert (aspect["horizons"]["7"]["method"], aspect["horizons"]["7"]["reason"]) == (
        "its",
        NOT_RUN,
    )
    assert established["horizons"]["7"]["effect"] == -6.5
    json_able(served)


def test_a_short_history_is_served_synthetic_control() -> None:
    # Interrupted time series, the default here, has no range without nine quiet weeks.
    short = estimate(7, "its", None, reason="too little quiet history (4 of 9 placebo dates)")
    game = replace(game_data(), estimates=(short, estimate(7, "synth", -12.25)))
    tools = Tools(make_bundle(game, default_method="its"), Trace())

    (served,) = tools.estimate_patch_effect("p1")["horizons"].values()

    assert (served["method"], served["effect"]) == ("synth", -12.25)
    assert served["reason"] == short.reason


def test_decompose_change_matches_the_library() -> None:
    bundle = make_bundle()
    window = (PATCH_DAY, PATCH_DAY + timedelta(days=6))
    baseline = (PATCH_DAY - timedelta(days=28), PATCH_DAY - timedelta(days=1))

    def counts(first: date, last: date) -> dict[str, tuple[int, int]]:
        summed: dict[str, tuple[int, int]] = {}
        for b in game_data().buckets:
            if first <= b.date <= last:
                p, n = summed.get(b.bucket, (0, 0))
                summed[b.bucket] = (p + b.positives, n + b.totals)
        return summed

    expected = decompose(counts(*baseline), counts(*window))

    result = Tools(bundle, Trace()).decompose_change(GAME, window, baseline)

    for part in ("total", "composition", "within", "interaction"):
        assert result[part] == round(getattr(expected, part), 2)
    assert (result["baseline_reviews"], result["window_reviews"]) == (
        expected.baseline_n,
        expected.window_n,
    )
    lt_2h = result["buckets"]["lt_2h"]
    window_counts, baseline_counts = counts(*window)["lt_2h"], counts(*baseline)["lt_2h"]
    assert lt_2h["window_reviews"] == window_counts[1]
    assert lt_2h["window_mix"] == round(100 * window_counts[1] / expected.window_n, 2)
    assert lt_2h["baseline_share"] == round(100 * baseline_counts[0] / baseline_counts[1], 2)
    assert "2h_10h" not in result["buckets"]  # no reviews in either window
    json_able(result)


def swinging_game(days: int, *, busy: tuple[int, ...] = (), swing: float = 0.04) -> GameData:
    """A game whose share and new players swing from week to week, `days` days up to LAST; the
    window tested is its last week. `busy`: updates, in days before that week."""
    rng = np.random.default_rng(6)
    first = LAST - timedelta(days=days - 1)
    rows, buckets = [], []
    for i in range(days):
        if i % 7 == 0:
            new, share = 0.3 + rng.normal(0, 0.05), 0.75 + rng.normal(0, swing)
            share = min(max(share, 0.02), 0.98)
        day = first + timedelta(days=i)
        counts = {"lt_2h": round(80 * new), "50h_200h": 80 - round(80 * new)}
        good = {b: int(rng.binomial(n, share)) for b, n in counts.items()}
        buckets += [BucketRow(day, b, good[b], n) for b, n in counts.items()]
        rows.append(DayRow(day, sum(good.values()), 80, sale=False, discount=0))
    start = LAST - timedelta(days=6)
    posts = [
        PatchRow(
            patch_id=f"b{d}",
            gid=f"b{d}",
            published_at=datetime.combine(start - timedelta(days=d), time(12), UTC),
            day=start - timedelta(days=d),
            title="Update",
            patch_type="patch",
            bundle_id=f"b{d}",
        )
        for d in busy
    ]
    return replace(
        game_data(), days=tuple(rows), buckets=tuple(buckets), patches=tuple(posts), estimates=()
    )


LAST_WEEK = (LAST - timedelta(days=6), LAST)
MONTH_BEFORE = (LAST - timedelta(days=34), LAST - timedelta(days=7))


def test_the_splits_ranges_come_from_the_games_own_weeks() -> None:
    game = swinging_game(300)  # 37 past weeks, none near a Steam Awards week

    result = Tools(make_bundle(game), Trace()).decompose_change(GAME, LAST_WEEK, MONTH_BEFORE)

    def split(weeks_back: int) -> Decomposition:
        def counts(window: tuple[date, date]) -> dict[str, tuple[int, int]]:
            first, last = (d - timedelta(days=7 * weeks_back) for d in window)
            summed: dict[str, tuple[int, int]] = {}
            for b in game.buckets:
                if first <= b.date <= last:
                    p, n = summed.get(b.bucket, (0, 0))
                    summed[b.bucket] = (p + b.positives, n + b.totals)
            return summed

        return decompose(counts(MONTH_BEFORE), counts(LAST_WEEK))

    now = split(0)
    past = [split(k) for k in range(1, 38)]
    swing = math.sqrt(np.mean([s.total**2 - s.errors["total"] ** 2 for s in past]))
    assert swing > now.errors["total"]  # its weeks swing by more than sampling does
    ratios = sorted(abs(s.total) / math.hypot(s.errors["total"], swing) for s in past)
    half = ratios[math.ceil(0.9 * 38) - 1] * math.hypot(now.errors["total"], swing)
    assert result["compared_with"] == {"weeks": 37, "quiet": True}
    assert result["intervals"]["total"] == [
        round(now.total - half, 2),
        round(now.total + half, 2),
    ]
    lo, hi = result["intervals"]["new_players_change"]
    assert lo < result["new_players_change"] < hi
    json_able(result)


def test_a_range_holds_only_changes_a_share_can_make() -> None:
    result = Tools(make_bundle(swinging_game(400, swing=0.4)), Trace()).decompose_change(
        GAME, LAST_WEEK, MONTH_BEFORE
    )

    rows = result["buckets"].values()
    good = sum(b["window_share"] * b["window_reviews"] for b in rows)
    share = good / result["window_reviews"]
    lo, hi = result["intervals"]["total"]
    assert hi - lo > 80  # its weeks swing that far
    # From a share of 0 or 100% in the weeks before, at most.
    assert share - 100 - 0.01 <= lo < result["total"] < hi <= share + 0.01


def test_updates_spoil_the_weeks_a_window_is_compared_with() -> None:
    # Updates 30 and 60 days before: 2 weekly dates each hold one or follow within a week.
    tools = Tools(make_bundle(swinging_game(400, busy=(30, 60))), Trace())
    restless = Tools(make_bundle(swinging_game(400, busy=tuple(range(1, 390, 6)))), Trace())

    some = tools.decompose_change(GAME, LAST_WEEK, MONTH_BEFORE)
    every = restless.decompose_change(GAME, LAST_WEEK, MONTH_BEFORE)

    assert some["compared_with"] == {"weeks": 48, "quiet": True}
    assert every["compared_with"] == {"weeks": 52, "quiet": False}


def test_a_game_with_a_short_past_gets_no_range() -> None:
    result = Tools(make_bundle(swinging_game(90)), Trace()).decompose_change(
        GAME, LAST_WEEK, MONTH_BEFORE
    )

    assert result["compared_with"] == {"weeks": 7, "quiet": False}
    assert set(result["intervals"]) == {
        "total",
        "composition",
        "within",
        "interaction",
        "new_players_change",
    }
    assert all(v == [None, None] for v in result["intervals"].values())
    assert result["total"] is not None


def test_every_call_is_recorded_and_reruns_identically() -> None:
    trace = Trace(run="r7")
    tools = Tools(make_bundle(), trace)
    window = (PATCH_DAY, PATCH_DAY + timedelta(days=6))
    baseline = (PATCH_DAY - timedelta(days=28), PATCH_DAY - timedelta(days=1))

    results = [
        tools.get_game_overview(GAME),
        tools.list_patches(GAME, PATCH_DAY - timedelta(days=7), PATCH_DAY + timedelta(days=7)),
        tools.sentiment_timeseries(GAME, *baseline, "week"),
        tools.aspect_breakdown(GAME, window, baseline),
        tools.estimate_patch_effect("p1"),
        tools.decompose_change(GAME, window, baseline),
    ]

    assert [c.call_id for c in trace.calls] == ["r7.1", "r7.2", "r7.3", "r7.4", "r7.5", "r7.6"]
    assert [c.tool for c in trace.calls] == [
        "get_game_overview",
        "list_patches",
        "sentiment_timeseries",
        "aspect_breakdown",
        "estimate_patch_effect",
        "decompose_change",
    ]
    assert [c.result for c in trace.calls] == results
    assert trace.calls[3].args == {
        "appid": GAME,
        "window": ["2026-09-10", "2026-09-16"],
        "baseline_window": ["2026-08-13", "2026-09-09"],
    }
    for call in trace.calls:
        json.dumps(call.args)
        assert tools.rerun(call) == call.result
    assert len(trace.calls) == 6  # reruns aren't recorded
    assert trace.find("r7.5") is trace.calls[4]
    assert trace.find("r6.5") is None
    overview = results[0]
    assert (overview["name"], overview["genres"], overview["first_day"], overview["last_day"]) == (
        "Helldivers 2",
        ["Action", "Shooter"],
        "2026-08-01",
        "2026-10-10",
    )
    assert [p["patch_id"] for p in results[1]["patches"]] == ["p1", "e1", "p2"]
    assert results[1]["patches"][1] == {
        "patch_id": "e1",
        "day": "2026-09-11",
        "title": "Autumn event",
        "type": "event",
        "bundle_id": None,
    }


def test_tools_reject_untracked_games_and_unknown_patches() -> None:
    trace = Trace()
    tools = Tools(make_bundle(), trace)
    untracked = 1086940
    window = (PATCH_DAY, PATCH_DAY)

    errors = [
        tools.get_game_overview(untracked),
        tools.list_patches(untracked, PATCH_DAY, PATCH_DAY),
        tools.sentiment_timeseries(untracked, PATCH_DAY, PATCH_DAY),
        tools.aspect_breakdown(untracked, window, window),
        tools.decompose_change(untracked, window, window),
        tools.estimate_patch_effect("999"),
        tools.estimate_patch_effect("e1"),
        tools.sentiment_timeseries(GAME, PATCH_DAY, PATCH_DAY - timedelta(days=1)),
        tools.sentiment_timeseries(GAME, PATCH_DAY, PATCH_DAY, "month"),
        tools.decompose_change(OTHER_GAME, window, window),
    ]

    assert all(set(e) == {"error"} for e in errors)
    assert errors[0]["error"] == "game 1086940 isn't tracked"
    assert errors[5]["error"] == "no patch 999 in the data"
    assert (
        errors[6]["error"] == "patch e1 (event) isn't a treatment candidate, so it has no estimate"
    )
    assert errors[7]["error"] == "the range ends before it starts"
    assert errors[8]["error"] == "granularity must be day or week, not 'month'"
    assert errors[9]["error"] == "no reviews in the baseline window"
    assert [c.result for c in trace.calls] == errors  # errors are recorded like results


# Phase 6 plan Task 2: the two tools that leave the bundle go through the recording hook.


class Stub:
    """A recording hook that answers from fixed values and remembers each call."""

    def __init__(self, value: object) -> None:
        self.value = value
        self.calls: list[tuple[str, dict[str, object], int]] = []

    def external(self, tool: str, args: Any, data_version: int, live: Any) -> object:
        self.calls.append((tool, dict(args), data_version))
        return self.value


def test_search_hits_come_through_the_external_calls() -> None:
    long_text = "The game crashes on load. " * 40
    stub = Stub([{"review_id": 101, "score": 0.9, "text": long_text}])
    trace = Trace()
    tools = Tools(make_bundle(), trace, external=stub)

    result = tools.search_reviews(GAME, "crashes", (PATCH_DAY, PATCH_DAY + timedelta(days=6)))

    tool, args, version = stub.calls[0]
    assert (tool, args["mode"], args["query"], version) == (
        "search_reviews",
        "hybrid",
        "crashes",
        DATA_VERSION,
    )
    assert len(result["hits"][0]["snippet"]) <= SNIPPET_CHARS < len(long_text)
    assert trace.retrieved[101] == long_text
    assert "mode" not in trace.calls[0].args  # the prompt shows the call as production makes it


def test_data_in_an_earlier_list_of_topics_is_not_filtered_or_counted_by_topic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between a change of topics and the night that rebuilds the site, the bundle and the index
    still have the old ones."""
    asked: list[object] = []

    def find(*_: object, **filters: object) -> list[object]:
        asked.append(filters["aspect"])
        return []

    monkeypatch.setattr("patchpulse.agent.tools.find_reviews", find)
    window = (D1, D1)

    def tools(*codes: str) -> Tools:
        rows = tuple(AspectRow(D1, code, 1, 10, 1, 10) for code in codes)
        bundle = replace(make_bundle(), games=(tiny_game(aspects=rows),))
        return Tools(bundle, Trace(), search=cast(ReviewSearch, object()))

    old, new = tools("performance", "gameplay_balance", NO_REASON), tools(*ASPECTS, NO_REASON)

    found = old.search_reviews(GAME, "crashes", window, aspect="performance")
    assert found["aspect_filter"] == "not applied: the index still has an earlier list of topics"
    assert "earlier list of topics" in old.aspect_breakdown(GAME, window, window)["error"]
    assert "aspect_filter" not in old.search_reviews(GAME, "crashes", window)
    assert "aspect_filter" not in new.search_reviews(GAME, "crashes", window, aspect="performance")
    assert "error" not in new.aspect_breakdown(GAME, window, window)
    assert asked == [None, None, "performance"]


def test_patch_notes_come_through_the_external_calls() -> None:
    stub = Stub({"found": True, "text": "Fixed crashes on load.", "truncated": False})

    result = Tools(make_bundle(), Trace(), external=stub).get_patch_notes("p1")

    assert stub.calls[0][:2] == ("get_patch_notes", {"patch_id": "p1"})
    assert (result["found"], result["notes"], result["truncated"]) == (
        True,
        "Fixed crashes on load.",
        False,
    )


def test_an_unrecorded_search_is_a_tool_error_the_run_survives(tmp_path: Path) -> None:
    cache = ReplayCache(tmp_path / "answers.sqlite", "replay")
    trace = Trace()

    result = Tools(make_bundle(), trace, external=cache).search_reviews(
        GAME, "crashes", (PATCH_DAY, PATCH_DAY + timedelta(days=6))
    )

    assert result == {"error": "search_reviews wasn't recorded for this run"}
    assert trace.calls[-1].result == result
    assert cache.misses == ["tool:search_reviews"]
