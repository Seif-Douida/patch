"""A report's scope and its core evidence (design D4): the same tool calls for every report.

The graph runs them as its core_evidence step; the report store runs them again to fingerprint a
report's evidence (design D10) without importing the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta

from patchpulse.agent.around import AFTER_DAYS, BEFORE_DAYS
from patchpulse.agent.bundle import Bundle, GameData, PatchRow
from patchpulse.agent.rules import CoreEvidence, dated_start
from patchpulse.agent.timing import Start, change_start
from patchpulse.agent.tools import Tools
from patchpulse.causal.awards import first_day_before, is_awards_day, ordinary_days
from patchpulse.causal.store import StoredEstimate

HORIZONS = (7, 14)
# The days before the window it's compared with, Steam Awards weeks left out (ADR-029 amendment 1).
# Two weeks, as the site's topic table: with four, a crash long over still bent the comparison.
BASELINE_DAYS = 14
NEAR_START_DAYS = 3  # a sale, a discount or an event this close to the start (Phase 4's flags)
DAILY_UP_TO_DAYS = 14  # a window up to two weeks is shown by day, a longer one by week


@dataclass(frozen=True)
class Asked:
    """The days a question named, and the positive share before and in them, in whole percent, when
    the report is about one update's days inside them (agent/focus.py)."""

    first: date
    last: date
    before: int
    after: int


@dataclass(frozen=True)
class Scope:
    appid: int
    window: tuple[date, date]
    baseline: tuple[date, date]
    start: date  # the bundle's first day, or the window's
    bundle_id: str | None
    horizon: int | None
    patch: PatchRow | None
    data_ends: date | None = None  # set when a question's window was cut at the last day of data
    asked: Asked | None = None  # set when a question's days were wider than the window


def days_in(window: tuple[date, date]) -> int:
    return (window[1] - window[0]).days + 1


def first_post(game: GameData, bundle_id: str) -> PatchRow | None:
    """The post an update's days are counted from, None when the game has no such update."""
    members = [p for p in game.patches if p.bundle_id == bundle_id]
    return min(members, key=lambda p: (p.day, p.patch_id)) if members else None


def bundle_scope(bundle: Bundle, bundle_id: str, horizon: int) -> Scope:
    """A patch bundle's report: the `horizon` days from its first patch's day, and the
    BASELINE_DAYS before."""
    for game in bundle.games:
        first = first_post(game, bundle_id)
        if first is not None:
            start = first.day
            return Scope(
                appid=game.appid,
                window=(start, start + timedelta(days=horizon - 1)),
                baseline=(first_day_before(start, BASELINE_DAYS), start - timedelta(days=1)),
                start=start,
                bundle_id=bundle_id,
                horizon=horizon,
                patch=first,
            )
    raise ValueError(f"no bundle {bundle_id} in the data")


def _covers(bundle: Bundle, row: StoredEstimate, window: tuple[date, date]) -> bool:
    """The estimate's days, from its bundle's first patch, are exactly the window's."""
    start = min(p.day for g in bundle.games for p in g.patches if p.bundle_id == row.bundle_id)
    return (start, start + timedelta(days=row.horizon - 1)) == window


def _start(bundle: Bundle, scope: Scope) -> Start | None:
    """When the change started, from the days the report compares."""
    (first, last_before), (first_after, last) = scope.baseline, scope.window
    game = next(g for g in bundle.games if g.appid == scope.appid)
    days = [
        d
        for d in game.days
        if (first <= d.date <= last_before and not is_awards_day(d.date))
        or first_after <= d.date <= last
    ]
    return change_start(days, scope.start)


def core_evidence(tools: Tools, scope: Scope, *, causal_tool: bool = True) -> CoreEvidence:
    """The core tool calls, recorded in the tools' trace, and what the rules read from them.
    estimate_patch_effect is left out while no report may name a cause (`names_causes`,
    config/causal.yaml) and with `causal_tool=False` (Phase 6's ablation A3): H1 has no estimate."""
    appid, window, baseline = scope.appid, scope.window, scope.baseline
    ids: dict[str, str] = {}

    def last(name: str) -> None:
        ids[name] = tools.trace.calls[-1].call_id

    tools.get_game_overview(appid)
    tools.list_patches(appid, baseline[0], window[1])
    by = "day" if days_in(window) <= DAILY_UP_TO_DAYS else "week"
    window_series = tools.sentiment_timeseries(appid, *window, by)
    last("window")
    baseline_series = tools.sentiment_timeseries(appid, *baseline, "week", leave_out_awards=True)
    last("baseline")
    near = (
        scope.start - timedelta(days=NEAR_START_DAYS),
        scope.start + timedelta(days=NEAR_START_DAYS),
    )
    near_series = tools.sentiment_timeseries(appid, *near, "week")
    last("near_start")
    aspects = tools.aspect_breakdown(appid, window, baseline)
    last("aspects")
    split = tools.decompose_change(appid, window, baseline)
    last("decomposition")
    mentions = tools.update_mentions(appid, window, baseline)
    last("mentions")
    row = None
    if scope.bundle_id is not None and causal_tool and tools.bundle.causal.names_causes:
        tools.estimate_patch_effect(scope.bundle_id)
        last("estimate")
        served = tools.estimate_rows(tools.trace.calls[-1])
        row = next((r for r in served if r.horizon == scope.horizon), None)
    others = tools.other_events(appid, (near[0], window[1]))
    last("events")
    usual = tools.usual_level(appid, window[0])
    last("usual")
    evidence = CoreEvidence(
        estimate=row,
        awards_days=days_in(window) - ordinary_days(*window),
        same_days=row is None or _covers(tools.bundle, row, window),
        start=_start(tools.bundle, scope),
        window=window_series["total"],
        baseline=baseline_series["total"],
        near_start=near_series["total"],
        aspects=aspects,
        decomposition=split,
        mentions=mentions,
        events=tuple(others["events"]),
        usual=usual,
        call_ids=ids,
    )
    days = (near[0], window[1])
    start = dated_start(evidence)
    if start is not None:
        after = min(start.last + timedelta(days=AFTER_DAYS), window[1])
        days = (start.first - timedelta(days=BEFORE_DAYS), after)
    around = tools.came_out(appid, days)
    last("around")
    return replace(evidence, around=around)
