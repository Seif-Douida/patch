"""The core tools (design D3, spec §10.2): read-only, deterministic for a bundle version, returning
compact JSON-able summaries.

Every call is recorded in the run's Trace as a ToolCall (its id, the tool, its JSON-able args and
its result) and `Tools.rerun` re-executes a recorded call on the same bundle, for V2. The two tools
that leave the bundle (review search and patch notes) reach Qdrant and Steam through `external`
when one is given: Phase 6's record/replay cache, which records or replays what they returned
(design D2). A call that
can't be answered (an untracked game, an unknown patch, a bad range) returns `{"error": ...}`,
recorded like any result. Shares, intervals and effects are in percent or percentage points,
rounded to 2 places; intervals are 90%. decompose_change's allow for how much the game's own past
weeks differ (ADR-029); the others count sampling only. A baseline window never counts the days of
a Steam Awards week, which lifts almost every game's share. Phase 4's `serve` is reused as it is.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from math import sqrt
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from patchpulse.agent.around import (
    AWARDS,
    DISCOUNT,
    MIN_HISTORY_DAYS,
    YEAR_DAYS,
    Happening,
    close_to,
    happenings,
    prices_known,
    share_as_close,
)
from patchpulse.agent.bundle import Bundle, GameData
from patchpulse.agent.level import usual_level
from patchpulse.agent.llm_cache import ToolNotRecordedError
from patchpulse.agent.patch_notes import fetch_patch_notes
from patchpulse.agent.search import (
    DEFAULT_HITS,
    ReviewSearch,
    SearchMode,
    find_reviews,
    index_has_earlier_topics,
    snippet,
)
from patchpulse.agent.tracing import Observer
from patchpulse.causal.awards import first_day_before, is_awards_day, ordinary_days
from patchpulse.causal.decompose import (
    BUCKETS,
    PARTS,
    BucketCounts,
    Decomposition,
    decompose,
)
from patchpulse.causal.its import POSITIVE_SHARE
from patchpulse.causal.ordinary import ordinary_weeks
from patchpulse.causal.placebos import Change
from patchpulse.causal.store import StoredEstimate, serve
from patchpulse.ingest.http import SteamError, SteamHttp
from patchpulse.labeling.taxonomy import ASPECTS, NO_REASON

Z90 = 1.6449  # the marts' Wilson macro
PLACES = 2
NEW_PLAYERS = "lt_2h"  # under 2 hours at review, as the mart's share_new_players
NEW_PLAYERS_CHANGE = "new_players_change"  # decompose_change's field for their share of reviews
Window = tuple[date, date]  # first and last days, both included
Result = dict[str, Any]


class ToolError(ValueError):
    """A call the tool can't answer; its message becomes the recorded result."""


class _Dated(Protocol):
    @property
    def date(self) -> date: ...


def _date_of(row: _Dated) -> date:
    return row.date


class ExternalCalls(Protocol):
    """Where the tools that leave the bundle get their answers (Phase 6's record/replay cache):
    `live()` makes the real call, and its result must be JSON-able. Raises ToolNotRecordedError
    when a replay has no recorded result."""

    def external(
        self, tool: str, args: Mapping[str, Any], data_version: int, live: Callable[[], Any]
    ) -> Any: ...


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class ModelCall:
    step: str
    model_id: str
    input_tokens: int
    output_tokens: int
    cached: bool


@dataclass
class Trace:
    """One run's tool and model calls, in order. `run` prefixes the call ids, so evidence cited
    from another run's trace isn't found here. `retrieved` keeps the full text search_reviews
    returned, by review id, for V3 and V7; it never leaves the run."""

    run: str = "run"
    calls: list[ToolCall] = field(default_factory=list)
    model_calls: list[ModelCall] = field(default_factory=list)
    retrieved: dict[int, str] = field(default_factory=dict)

    def find(self, call_id: str) -> ToolCall | None:
        return next((c for c in self.calls if c.call_id == call_id), None)


def _round(value: float | None, places: int = PLACES) -> float | None:
    return None if value is None else round(value, places)


def _pct(part: int, whole: int) -> float | None:
    return None if whole == 0 else round(100 * part / whole, PLACES)


def wilson(positives: int, n: int, z: float = Z90) -> tuple[float, float] | None:
    """Wilson's interval for a proportion, as fractions (the marts' macro)."""
    if n == 0:
        return None
    p = positives / n
    centre = p + z * z / (2 * n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale)


def newcombe(x1: int, n1: int, x0: int, n0: int) -> tuple[float, float] | None:
    """Newcombe's hybrid score interval for p1 - p0, as fractions (from the two Wilson
    intervals; well behaved at 0 and at small counts)."""
    w1, w0 = wilson(x1, n1), wilson(x0, n0)
    if w1 is None or w0 is None:
        return None
    p1, p0 = x1 / n1, x0 / n0
    (l1, u1), (l0, u0) = w1, w0
    diff = p1 - p0
    return diff - sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), diff + sqrt(
        (u1 - p1) ** 2 + (p0 - l0) ** 2
    )


def _iso(day: date) -> str:
    return day.isoformat()


def _window(value: list[str]) -> Window:
    first, last = date.fromisoformat(value[0]), date.fromisoformat(value[1])
    if first > last:
        raise ToolError("the range ends before it starts")
    return first, last


def _within(day: date, window: Window) -> bool:
    return window[0] <= day <= window[1]


def _rows_in[Row: _Dated](rows: Sequence[Row], window: Window) -> Sequence[Row]:
    """The window's rows of a game's table, which the bundle keeps in order of day."""
    return rows[
        bisect_left(rows, window[0], key=_date_of) : bisect_right(rows, window[1], key=_date_of)
    ]


class Tools:
    """The tools on one loaded bundle, recording into one trace. The model's two tools need their
    sources: `search` (Qdrant and the query encoder) and `steam` (the shared Steam client); without
    one, its tool answers that it isn't available in this run. `observer` hears of each call (the
    run's trace); V2's re-executions aren't calls."""

    def __init__(
        self,
        bundle: Bundle,
        trace: Trace,
        *,
        search: ReviewSearch | None = None,
        steam: SteamHttp | None = None,
        observer: Observer | None = None,
        external: ExternalCalls | None = None,
        search_mode: SearchMode = "hybrid",
    ) -> None:
        self.bundle = bundle
        self.trace = trace
        self._observer = observer or Observer()
        self._search = search
        self._steam = steam
        self._external = external
        self._search_mode: SearchMode = search_mode
        self._games = {g.appid: g for g in bundle.games}
        self._patches = {p.patch_id: (g, p) for g in bundle.games for p in g.patches}
        self._sums: dict[int, _BucketSums] = {}
        self._happenings: dict[int, tuple[Happening, ...]] = {}
        # After a change of topics, the bundle and the search index keep the earlier ones until a
        # night has rebuilt both.
        topics = {a.aspect for g in bundle.games for a in g.aspects}
        self._earlier_topics = not topics <= {*ASPECTS, NO_REASON}
        self._runners: dict[str, Callable[[dict[str, Any]], Result]] = {
            "get_game_overview": self._overview,
            "list_patches": self._list_patches,
            "sentiment_timeseries": self._timeseries,
            "aspect_breakdown": self._aspects,
            "estimate_patch_effect": self._estimate,
            "decompose_change": self._decompose,
            "update_mentions": self._mentions,
            "other_events": self._other_events,
            "came_out": self._came_out,
            "usual_level": self._usual_level,
            "search_reviews": self._search_reviews,
            "get_patch_notes": self._patch_notes,
        }

    # Recording and re-execution.

    def _execute(self, tool: str, args: dict[str, Any]) -> Result:
        try:
            return self._runners[tool](args)
        except ToolError as error:
            return {"error": str(error)}

    def _call(self, tool: str, args: dict[str, Any]) -> Result:
        self._observer.tool_started(tool, args)
        result = self._execute(tool, args)
        call = ToolCall(f"{self.trace.run}.{len(self.trace.calls) + 1}", tool, args, result)
        self.trace.calls.append(call)
        self._observer.tool_ended(call, self.trace.retrieved)
        return result

    def rerun(self, call: ToolCall) -> Result:
        """The recorded call executed again on this bundle, without recording it (V2)."""
        return self._execute(call.tool, call.args)

    def estimate_rows(self, call: ToolCall) -> list[StoredEstimate]:
        """The stored rows an estimate_patch_effect call served, unrounded (for the causal
        gate); none for another tool or an error."""
        if call.tool != "estimate_patch_effect":
            return []
        try:
            return self._served(call.args)[1]
        except ToolError:
            return []

    # The tools, as the agent calls them.

    def get_game_overview(self, appid: int) -> Result:
        return self._call("get_game_overview", {"appid": appid})

    def list_patches(self, appid: int, start: date, end: date) -> Result:
        return self._call("list_patches", {"appid": appid, "start": _iso(start), "end": _iso(end)})

    def sentiment_timeseries(
        self,
        appid: int,
        start: date,
        end: date,
        granularity: str = "day",
        *,
        leave_out_awards: bool = False,
    ) -> Result:
        """`leave_out_awards`: count no day of a Steam Awards week, as a baseline window does."""
        args = {"appid": appid, "start": _iso(start), "end": _iso(end), "granularity": granularity}
        if leave_out_awards:
            args["leave_out_awards"] = True
        return self._call("sentiment_timeseries", args)

    def aspect_breakdown(self, appid: int, window: Window, baseline_window: Window) -> Result:
        return self._call(
            "aspect_breakdown",
            {
                "appid": appid,
                "window": [_iso(d) for d in window],
                "baseline_window": [_iso(d) for d in baseline_window],
            },
        )

    def estimate_patch_effect(
        self,
        patch_id: str,
        outcome: str = POSITIVE_SHARE,
        method: str | None = None,
        *,
        sample: str = "all",
    ) -> Result:
        return self._call(
            "estimate_patch_effect",
            {"patch_id": patch_id, "outcome": outcome, "method": method, "sample": sample},
        )

    def decompose_change(self, appid: int, window: Window, baseline_window: Window) -> Result:
        return self._call(
            "decompose_change",
            {
                "appid": appid,
                "window": [_iso(d) for d in window],
                "baseline_window": [_iso(d) for d in baseline_window],
            },
        )

    def update_mentions(self, appid: int, window: Window, baseline_window: Window) -> Result:
        return self._call(
            "update_mentions",
            {
                "appid": appid,
                "window": [_iso(d) for d in window],
                "baseline_window": [_iso(d) for d in baseline_window],
            },
        )

    def other_events(self, appid: int, window: Window) -> Result:
        """Free days, going free to play and new prices that the game's own posts tell of."""
        return self._call("other_events", {"appid": appid, "window": [_iso(d) for d in window]})

    def came_out(self, appid: int, window: Window) -> Result:
        """Updates, new content, sales, free days, new prices and awards weeks of those days, and
        how often as many days of the year before hold one of the same kinds."""
        return self._call("came_out", {"appid": appid, "window": [_iso(d) for d in window]})

    def usual_level(self, appid: int, before: date) -> Result:
        """The positive share of the game's typical month before that day."""
        return self._call("usual_level", {"appid": appid, "before": _iso(before)})

    def search_reviews(
        self,
        appid: int,
        query: str,
        window: Window,
        *,
        voted_up: bool | None = None,
        aspect: str | None = None,
        language: str | None = None,
        min_playtime: float | None = None,
        k: int = DEFAULT_HITS,
    ) -> Result:
        return self._call(
            "search_reviews",
            {
                "appid": appid,
                "query": query,
                "window": [_iso(d) for d in window],
                "voted_up": voted_up,
                "aspect": aspect,
                "language": language,
                "min_playtime": min_playtime,
                "k": k,
            },
        )

    def get_patch_notes(self, patch_id: str) -> Result:
        return self._call("get_patch_notes", {"patch_id": patch_id})

    # The implementations, on JSON-able args.

    def _through(self, tool: str, args: Mapping[str, Any], live: Callable[[], Any]) -> Any:
        """A call that leaves the bundle, through the recording hook when there is one."""
        if self._external is None:
            return live()
        try:
            return self._external.external(tool, args, self.bundle.data_version, live)
        except ToolNotRecordedError as error:
            raise ToolError(f"{tool} wasn't recorded for this run") from error

    def _search_reviews(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        window = _window(args["window"])
        # The index gets a new list of topics over several nights, after the bundle has it.
        dropped = args["aspect"] is not None and (
            self._earlier_topics or index_has_earlier_topics(self._search)
        )

        def live() -> list[dict[str, Any]]:
            if self._search is None:
                raise ToolError("review search isn't available in this run")
            try:
                hits = find_reviews(
                    self._search,
                    appid=game.appid,
                    query=args["query"],
                    window=window,
                    as_of_run_id=self.bundle.data_version,
                    voted_up=args["voted_up"],
                    aspect=None if dropped else args["aspect"],
                    language=args["language"],
                    min_playtime=args["min_playtime"],
                    k=args["k"],
                    mode=self._search_mode,
                )
            except ValueError as error:  # a filter the index can't apply
                raise ToolError(str(error)) from error
            except Exception as error:  # the cluster unreachable or refusing: the run goes on
                # The error's type only: a message can carry the cluster's URL, a secret.
                raise ToolError(f"review search failed ({type(error).__name__})") from error
            return [{"review_id": h.review_id, "score": h.score, "text": h.text} for h in hits]

        # The mode is part of what a recording is of (A2), not of the call the prompt shows.
        hits = self._through("search_reviews", {**args, "mode": self._search_mode}, live)
        for hit in hits:
            self.trace.retrieved[int(hit["review_id"])] = str(hit["text"])
        return {
            "appid": game.appid,
            "query": args["query"],
            "window": args["window"],
            "hits": [
                {
                    "review_id": int(h["review_id"]),
                    "score": round(float(h["score"]), 4),
                    "snippet": snippet(str(h["text"])),
                }
                for h in hits
            ],
            **(
                {"aspect_filter": "not applied: the index still has an earlier list of topics"}
                if dropped
                else {}
            ),
        }

    def _patch_notes(self, args: dict[str, Any]) -> Result:
        found = self._patches.get(args["patch_id"])
        if found is None:
            raise ToolError(f"no patch {args['patch_id']} in the data")
        game, patch = found

        def live() -> dict[str, Any]:
            if self._steam is None:
                raise ToolError("patch notes aren't available in this run")
            try:
                notes = fetch_patch_notes(
                    self._steam, appid=game.appid, gid=patch.gid, published_at=patch.published_at
                )
            except SteamError as error:
                raise ToolError("Steam's news service didn't answer") from error
            return {"found": notes.found, "text": notes.text, "truncated": notes.truncated}

        notes = self._through("get_patch_notes", args, live)
        return {
            "patch_id": patch.patch_id,
            "title": patch.title,
            "day": _iso(patch.day),
            "found": notes["found"],
            "notes": notes["text"],
            "truncated": notes["truncated"],
        }

    def _game(self, appid: int) -> GameData:
        game = self._games.get(appid)
        if game is None:
            raise ToolError(f"game {appid} isn't tracked")
        return game

    def _overview(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        positives = sum(d.positives for d in game.days)
        totals = sum(d.totals for d in game.days)
        return {
            "appid": game.appid,
            "name": game.name,
            "genres": [g.strip() for g in game.genres.split(",") if g.strip()],
            "first_day": _iso(game.days[0].date) if game.days else None,
            "last_day": _iso(game.days[-1].date) if game.days else None,
            "reviews": totals,
            "positives": positives,
            "share": _pct(positives, totals),
            "posts": len(game.patches),
            "patches_with_estimates": sum(1 for p in game.patches if p.bundle_id is not None),
        }

    def _list_patches(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        window = _window([args["start"], args["end"]])
        return {
            "appid": game.appid,
            "start": args["start"],
            "end": args["end"],
            "patches": [
                {
                    "patch_id": p.patch_id,
                    "day": _iso(p.day),
                    "title": p.title,
                    "type": p.patch_type,
                    "bundle_id": p.bundle_id,
                }
                for p in game.patches
                if _within(p.day, window)
            ],
        }

    def _timeseries(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        first, last = _window([args["start"], args["end"]])
        granularity = args["granularity"]
        if granularity not in ("day", "week"):
            raise ToolError(f"granularity must be day or week, not {granularity!r}")
        leave_out = args.get("leave_out_awards", False)
        step = 1 if granularity == "day" else 7
        points = []
        start = first
        while start <= last:
            end = min(start + timedelta(days=step - 1), last)
            points.append(self._period(game, (start, end), leave_out))
            start = end + timedelta(days=1)
        return {
            "appid": game.appid,
            "start": args["start"],
            "end": args["end"],
            "granularity": granularity,
            "points": points,
            "total": self._period(game, (first, last), leave_out),
        }

    @staticmethod
    def _period(game: GameData, window: Window, leave_out_awards: bool) -> Result:
        def counted(day: date) -> bool:
            return not (leave_out_awards and is_awards_day(day))

        days = [d for d in _rows_in(game.days, window) if counted(d.date)]
        positives = sum(d.positives for d in days)
        totals = sum(d.totals for d in days)
        buckets = _rows_in(game.buckets, window)
        new = sum(b.totals for b in buckets if b.bucket == NEW_PLAYERS and counted(b.date))
        interval = wilson(positives, totals)
        known = [d.discount for d in days if d.discount is not None]
        span = ordinary_days(*window) if leave_out_awards else (window[1] - window[0]).days + 1
        return {
            "start": _iso(window[0]),
            "end": _iso(window[1]),
            "reviews": totals,
            "positives": positives,
            "share": _pct(positives, totals),
            "lo90": None if interval is None else _round(100 * interval[0]),
            "hi90": None if interval is None else _round(100 * interval[1]),
            "new_players": new,
            "new_players_share": _pct(new, totals),
            "sale_days": sum(1 for d in days if d.sale),
            "discount_days": sum(1 for v in known if v > 0),
            "max_discount": max(known) if known else None,
            "price_unknown_days": span - len(known),
        }

    def _aspects(self, args: dict[str, Any]) -> Result:
        if self._earlier_topics:
            raise ToolError("tonight's data still has an earlier list of topics")
        game = self._game(args["appid"])
        window, baseline = _window(args["window"]), _window(args["baseline_window"])
        sums: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
        for period, span in (("window", window), ("baseline", baseline)):
            for a in _rows_in(game.aspects, span):
                if period == "window" or not is_awards_day(a.date):
                    for polarity, mentions, scored in (
                        ("negative", a.neg_mentions, a.neg_scored),
                        ("positive", a.pos_mentions, a.pos_scored),
                    ):
                        counts = sums[(a.aspect, polarity, period)]
                        counts[0] += mentions
                        counts[1] += scored

        def side(code: str, polarity: str) -> Result:
            x1, n1 = sums.get((code, polarity, "window"), (0, 0))
            x0, n0 = sums.get((code, polarity, "baseline"), (0, 0))
            interval = newcombe(x1, n1, x0, n0)
            return {
                "window_mentions": x1,
                "window_scored": n1,
                "window_share": _pct(x1, n1),
                "baseline_mentions": x0,
                "baseline_scored": n0,
                "baseline_share": _pct(x0, n0),
                "change": None if interval is None else _round(100 * (x1 / n1 - x0 / n0)),
                "lo90": None if interval is None else _round(100 * interval[0]),
                "hi90": None if interval is None else _round(100 * interval[1]),
            }

        return {
            "appid": game.appid,
            "window": args["window"],
            "baseline_window": args["baseline_window"],
            "aspects": {
                code: {"negative": side(code, "negative"), "positive": side(code, "positive")}
                for code in ASPECTS
            },
            NO_REASON: {p: side(NO_REASON, p) for p in ("negative", "positive")},
        }

    def _mentions(self, args: dict[str, Any]) -> Result:
        """Among the negative and the positive reviews, the share that mentions an update."""
        game = self._game(args["appid"])
        window, baseline = _window(args["window"]), _window(args["baseline_window"])

        def compared(day: date) -> str | None:
            if _within(day, window):
                return "window"
            return "baseline" if _within(day, baseline) and not is_awards_day(day) else None

        counted = {m.date for m in game.mentions}
        missing = sum(d.totals > 0 and d.date not in counted for d in game.days if compared(d.date))
        if missing:
            days = "the days compared has" if missing == 1 else "the days compared have"
            raise ToolError(f"{missing} of {days} no count of mentions yet")
        sums: dict[tuple[str, str | None], list[int]] = defaultdict(lambda: [0, 0])
        for m in game.mentions:
            period = compared(m.date)
            for side, mentions, reviews in (
                ("negative", m.negative_mentions, m.negative),
                ("positive", m.positive_mentions, m.positive),
            ):
                counts = sums[side, period]
                counts[0] += mentions
                counts[1] += reviews

        def shares(side: str) -> Result:
            (x1, n1), (x0, n0) = sums[side, "window"], sums[side, "baseline"]
            return {
                "window_mentions": x1,
                "window_reviews": n1,
                "window_share": _pct(x1, n1),
                "baseline_mentions": x0,
                "baseline_reviews": n0,
                "baseline_share": _pct(x0, n0),
                "change": _round(100 * (x1 / n1 - x0 / n0)) if n1 and n0 else None,
            }

        return {
            "appid": game.appid,
            "window": args["window"],
            "baseline_window": args["baseline_window"],
            "negative": shares("negative"),
            "positive": shares("positive"),
        }

    def _other_events(self, args: dict[str, Any]) -> Result:
        """Those with a day in the window. A new price, going free to play and free days nobody
        gave an end for count on their first day."""
        game = self._game(args["appid"])
        first, last = _window(args["window"])
        return {
            "appid": game.appid,
            "window": args["window"],
            "events": [
                {
                    "kind": e.kind.value,
                    "first": _iso(e.first),
                    "last": None if e.last is None else _iso(e.last),
                    "gid": e.gid,
                }
                for e in game.events
                if e.first <= last and (e.last or e.first) >= first
            ],
        }

    def _came_out(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        first, last = _window(args["window"])
        if game.appid not in self._happenings:
            self._happenings[game.appid] = happenings(game)
        known = self._happenings[game.appid]
        found = close_to(known, first, last)
        kinds = {h.kind for h in found}
        before = first - timedelta(days=1)
        since = max(game.days[0].date if game.days else first, first - timedelta(days=YEAR_DAYS))
        history = (first - since).days
        often = None
        if (
            found
            and history >= MIN_HISTORY_DAYS
            and (DISCOUNT not in kinds or prices_known(game, since, before))
        ):
            often = share_as_close(known, kinds, (last - first).days + 1, since, before)
        items = [
            {
                "kind": h.kind,
                # An awards week that began earlier is here for its end.
                "day": _iso(next(d for d in h.days if first <= d <= last)),
                "ends": h.kind == AWARDS and h.first < first,
                "last": None if h.last is None else _iso(h.last),
                "title": h.title,
                "gid": h.gid,
                "percent": h.percent,
            }
            for h in found
        ]
        return {
            "appid": game.appid,
            "window": args["window"],
            "items": sorted(items, key=lambda i: (i["day"], i["kind"])),
            "often_pct": _round(often, 1),
            "often_days": history,
        }

    def _usual_level(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        level, months = usual_level(game.days, date.fromisoformat(args["before"]))
        return {**args, "level": level, "months": months}

    def _served(self, args: dict[str, Any]) -> tuple[str, list[StoredEstimate]]:
        found = self._patches.get(args["patch_id"])
        if found is None:
            raise ToolError(f"no patch {args['patch_id']} in the data")
        game, patch = found
        if patch.bundle_id is None:
            raise ToolError(
                f"patch {patch.patch_id} ({patch.patch_type}) isn't a treatment candidate, "
                "so it has no estimate"
            )
        chosen = args["method"] or self.bundle.causal.default_method
        rows = [
            e
            for e in game.estimates
            if (e.bundle_id, e.outcome, e.sample)
            == (patch.bundle_id, args["outcome"], args["sample"])
        ]
        return patch.bundle_id, serve(rows, chosen, fallback=args["method"] is None)

    def _estimate(self, args: dict[str, Any]) -> Result:
        bundle_id, served = self._served(args)
        game, _ = self._patches[args["patch_id"]]
        members = sorted(
            (p for p in game.patches if p.bundle_id == bundle_id), key=lambda p: (p.day, p.patch_id)
        )
        return {
            "patch_id": args["patch_id"],
            "bundle_id": bundle_id,
            "bundle_start": _iso(members[0].day),
            "patch_ids": [p.patch_id for p in members],
            "outcome": args["outcome"],
            "sample": args["sample"],
            "default_method": self.bundle.causal.default_method,
            "horizons": {str(e.horizon): _estimate_view(e) for e in served},
        }

    def _decompose(self, args: dict[str, Any]) -> Result:
        game = self._game(args["appid"])
        window, baseline = _window(args["window"]), _window(args["baseline_window"])
        if game.appid not in self._sums:
            self._sums[game.appid] = _BucketSums(game)
        sums = self._sums[game.appid]
        before, after = sums.counts(baseline, leave_out_awards=True), sums.counts(window)
        try:
            split = decompose(before, after)
        except ValueError as error:  # an empty window
            raise ToolError(str(error)) from error

        gap, days = window[0] - baseline[1], ordinary_days(*baseline)

        def changes_at(start: date) -> dict[str, Change] | None:
            """The same comparison for the window from `start`: as many ordinary days before it."""
            first = first_day_before(start - gap + timedelta(days=1), days)
            if first < sums.first_day:
                return None
            then = sums.counts((first, start - gap), leave_out_awards=True)
            week = sums.counts((start, start + (window[1] - window[0])))
            return _changes(decompose(then, week), then, week) if then and week else None

        ordinary = ordinary_weeks(
            changes_at,
            window[0],
            (window[1] - window[0]).days + 1,
            _busy_days(game),
            sums.first_day + gap + timedelta(days=days - 1),
        )
        changes = _changes(split, before, after)
        intervals: dict[str, list[float | None]] = {name: [None, None] for name in changes}
        if ordinary.spreads is not None:
            # A share was between 0 and 100% in the weeks before, so it can't have moved by more.
            now = {
                "total": 100 * sum(p for p, _ in after.values()) / split.window_n,
                NEW_PLAYERS_CHANGE: 100 * after.get(NEW_PLAYERS, (0, 0))[1] / split.window_n,
            }
            for name, change in changes.items():
                half = ordinary.spreads[name].half_width(change.error)
                highest = now.get(name, 100.0)
                lowest = now[name] - 100 if name in now else -100.0
                intervals[name] = [
                    _round(max(lowest, change.value - half)),
                    _round(min(highest, change.value + half)),
                ]
        buckets: dict[str, Result] = {}
        present = set(before) | set(after)
        for bucket in [b for b in BUCKETS if b in present] + sorted(present - set(BUCKETS)):
            p0, n0 = before.get(bucket, (0, 0))
            p1, n1 = after.get(bucket, (0, 0))
            buckets[bucket] = {
                "baseline_reviews": n0,
                "window_reviews": n1,
                "baseline_mix": _pct(n0, split.baseline_n),
                "window_mix": _pct(n1, split.window_n),
                "baseline_share": _pct(p0, n0),
                "window_share": _pct(p1, n1),
            }
        return {
            "appid": game.appid,
            "window": args["window"],
            "baseline_window": args["baseline_window"],
            **{name: _round(change.value) for name, change in changes.items()},
            "intervals": intervals,
            "compared_with": {"weeks": ordinary.weeks, "quiet": ordinary.quiet},
            "baseline_reviews": split.baseline_n,
            "window_reviews": split.window_n,
            "buckets": buckets,
        }


class _BucketSums:
    """A game's reviews per playtime bucket, added up day by day: any window's counts are one
    subtraction (a report compares its window with up to 52 past weeks)."""

    def __init__(self, game: GameData) -> None:
        days = [b.date for b in game.buckets]
        self.first_day = min(days, default=date.max)
        self._length = (max(days) - self.first_day).days + 1 if days else 0
        self._sums = {
            b.bucket: np.zeros((self._length + 1, 2), dtype=np.int64) for b in game.buckets
        }
        for b in game.buckets:
            row = (b.date - self.first_day).days + 1
            self._sums[b.bucket][row] += (b.positives, b.totals)
        awards = [i + 1 for i in range(self._length) if is_awards_day(self._day(i))]
        self._ordinary: dict[str, NDArray[np.int64]] = {}
        for name, daily in self._sums.items():
            self._sums[name] = daily.cumsum(axis=0)
            daily[awards] = 0
            self._ordinary[name] = daily.cumsum(axis=0)

    def _day(self, index: int) -> date:
        return self.first_day + timedelta(days=index)

    def counts(
        self, window: Window, *, leave_out_awards: bool = False
    ) -> dict[str, tuple[int, int]]:
        """The buckets with reviews in the window."""
        if not self._sums:
            return {}
        start, end = (
            min(max((day - self.first_day).days, 0), self._length)
            for day in (window[0], window[1] + timedelta(days=1))
        )
        source = self._ordinary if leave_out_awards else self._sums
        found = {bucket: sums[end] - sums[start] for bucket, sums in source.items()}
        return {bucket: (int(p), int(n)) for bucket, (p, n) in found.items() if n > 0}


def _busy_days(game: GameData) -> frozenset[date]:
    """The days that make a week no quiet one: updates, Steam sales, the game's discounts."""
    updates = {p.day for p in game.patches if p.bundle_id is not None}
    return frozenset(updates | {d.date for d in game.days if d.sale or (d.discount or 0) > 0})


def _changes(split: Decomposition, before: BucketCounts, after: BucketCounts) -> dict[str, Change]:
    """In points: the split's parts, and new players' share of the reviews."""
    changes = {part: Change(getattr(split, part), split.errors[part]) for part in PARTS}
    new0 = before.get(NEW_PLAYERS, (0, 0))[1] / split.baseline_n
    new1 = after.get(NEW_PLAYERS, (0, 0))[1] / split.window_n
    variance = new0 * (1 - new0) / split.baseline_n + new1 * (1 - new1) / split.window_n
    changes[NEW_PLAYERS_CHANGE] = Change(100 * (new1 - new0), 100 * sqrt(variance))
    return changes


def _estimate_view(row: StoredEstimate) -> Result:
    return {
        "horizon": row.horizon,
        "method": row.method,
        "effect": _round(row.effect),
        "lo90": _round(row.lo90),
        "hi90": _round(row.hi90),
        "p_value": _round(row.p_value, 3),
        "pre_fit_rmse": _round(row.pre_fit_rmse),
        "donors": [[appid, round(weight, 3)] for appid, weight in row.donors],
        "flags": sorted(row.flags),
        "reason": row.reason,
        "run_id": row.run_id,
    }
