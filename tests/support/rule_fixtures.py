"""Core evidence built by hand, for the tests of the rules, the gate and the verdict: a quiet window
unless told otherwise."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent_fixtures import estimate

from patchpulse.agent.rules import H3_SIGNALS, CoreEvidence
from patchpulse.causal.config import CausalConfig
from patchpulse.causal.store import StoredEstimate
from patchpulse.labeling.taxonomy import NO_REASON

CONFIG = CausalConfig("its", "e2", "ab" * 32, validated=True, names_causes=True)


def row(
    lo: float | None, hi: float | None, *, method: str = "its", p: float | None = None,
    flags: tuple[str, ...] = (),
) -> StoredEstimate:  # fmt: skip
    effect = None if lo is None or hi is None else (lo + hi) / 2
    return replace(estimate(7, method, effect), lo90=lo, hi90=hi, p_value=p, flags=frozenset(flags))


def period(
    reviews: int,
    new_players: int,
    *,
    share: float | None = 85.0,
    sale: int = 0,
    discount: int = 0,
    unknown: int = 0,
) -> dict[str, Any]:
    return {
        "share": share,
        "reviews": reviews,
        "positives": 0 if share is None else round(reviews * share / 100),
        "new_players": new_players,
        "sale_days": sale,
        "discount_days": discount,
        "price_unknown_days": unknown,
    }


def shares(**moved: tuple[float | None, float | None, float | None]) -> dict[str, Any]:
    """The aspect breakdown, with each H3 signal's change among negative reviews and its range:
    quiet unless given."""

    def side(signal: str) -> dict[str, Any]:
        change, lo, hi = moved.get(signal, (0.5, -3.0, 4.0))
        return {"negative": {"change": change, "lo90": lo, "hi90": hi, **topic(0, 0)}}

    aspects = {signal: side(signal) for signal in H3_SIGNALS if signal != NO_REASON}
    return {"aspects": aspects, NO_REASON: side(NO_REASON)}


def topic(before: int, after: int, *, scored: tuple[int, int] = (100, 100)) -> dict[str, int]:
    """How many of the negative reviews scored mention a topic, before and after."""
    return {
        "baseline_mentions": before,
        "baseline_scored": scored[0],
        "window_mentions": after,
        "window_scored": scored[1],
    }


def mentions(
    before: float, after: float, *, reviews: tuple[int, int] = (200, 100)
) -> dict[str, Any]:
    """How many reviews mention an update, in percent before and after, the same on both sides."""
    side = {
        "baseline_share": before,
        "window_share": after,
        "change": after - before,
        "baseline_reviews": reviews[0],
        "window_reviews": reviews[1],
    }
    return {"negative": side, "positive": side}


RISEN = (24.0, 15.0, 33.0)  # its low end just reaches the bar


Range = tuple[float | None, float | None]


def split(
    total: float,
    total_iv: Range,
    composition: float,
    comp_iv: Range,
    new_players: float = 0.0,
    new_iv: Range = (-3.0, 3.0),
) -> dict[str, Any]:
    """The tool's split: each change with its range against the game's own weeks."""
    return {
        "total": total,
        "composition": composition,
        "new_players_change": new_players,
        "intervals": {
            "total": list(total_iv),
            "composition": list(comp_iv),
            "new_players_change": list(new_iv),
        },
    }


QUIET = CoreEvidence(
    estimate=row(-1.0, 1.5),
    window=period(200, 40, share=85.4),
    baseline=period(800, 160),
    near_start=period(150, 30),
    aspects=shares(),
    decomposition=split(0.4, (-1.5, 2.3), 0.1, (-0.4, 0.6)),
)
# A clear change: from 85% to 73%, more than the game does by itself, in reviews that mention an
# update much more than before.
FALL = replace(
    QUIET,
    window=period(200, 40, share=73.0),
    decomposition=split(-12.0, (-16.0, -8.0), 0.1, (-0.4, 0.6)),
    mentions=mentions(8.0, 34.0),
)
