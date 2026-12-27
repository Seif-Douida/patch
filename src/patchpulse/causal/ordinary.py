"""How much a game's weeks differ by themselves (ADR-029).

A report asks whether a window differs from the weeks before it. Counting each review as an
independent draw, a quarter of quiet weeks "really changed" where a tenth should: one week's
reviewers aren't a fresh sample of the same crowd. So the same comparison is made at the game's own
past weeks, and the range counts their swing as well (`placebos`).

The weeks are the quiet ones (no update, sale or discount from a week before to the window's end),
weekly, a year back at most. A game with fewer than 9 of them is judged by all its past weeks,
updates included, which asks for a larger change; one with fewer than 9 of those gets no range.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import date

from patchpulse.causal.placebos import Change, Spread, placebo_starts, spread_of


@dataclass(frozen=True)
class OrdinaryWeeks:
    spreads: Mapping[str, Spread] | None  # None with too little history to judge
    weeks: int
    quiet: bool  # the weeks are quiet ones, not every past week


def ordinary_weeks(
    changes_at: Callable[[date], Mapping[str, Change] | None],
    start: date,
    days: int,
    busy_days: Collection[date],
    first_day: date,
) -> OrdinaryWeeks:
    """What the game's past says of a window of `days` days from `start`. `changes_at` gives the
    same changes for the window starting on a date, or None where a side has no reviews;
    `first_day` is the first date a window can start on with its baseline in the data."""
    past: list[Mapping[str, Change]] = []
    for busy in (busy_days, ()):
        dates = placebo_starts(start, days, busy, first_day=first_day)
        past = [found for day in dates if (found := changes_at(day)) is not None]
        spreads: dict[str, Spread] = {}
        for name in past[0] if past else ():
            if (spread := spread_of([week[name] for week in past])) is not None:
                spreads[name] = spread
        if spreads:
            return OrdinaryWeeks(spreads, len(past), quiet=busy is busy_days)
    return OrdinaryWeeks(None, len(past), quiet=False)
