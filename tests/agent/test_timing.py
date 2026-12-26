"""When a change started (ADR-030): an update gets no credit for one that began on other days."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta

import pytest

from patchpulse.agent.bundle import DayRow
from patchpulse.agent.timing import Start, change_start

UPDATE = date(2026, 9, 15)


def day(late: int) -> date:
    return UPDATE + timedelta(days=late)


def days(shares: Sequence[int], *, reviews: int = 100, before: int = 14) -> list[DayRow]:
    """A game's days, from `before` days before the update, by their positive share in percent."""
    first = UPDATE - timedelta(days=before)
    return [
        DayRow(first + timedelta(days=i), reviews * s // 100, reviews, sale=False, discount=None)
        for i, s in enumerate(shares)
    ]


@pytest.mark.parametrize("late", [-1, 0, 1, 2])
def test_a_change_that_starts_with_the_update_is_on_time(late: int) -> None:
    start = change_start(days([80] * (14 + late) + [40] * (14 - late)), UPDATE)

    assert start == Start(day(late), late, on_time=True, first=day(late), last=day(late), up=False)
    assert start.width == 1


@pytest.mark.parametrize("late", [-6, 5, 8, 12])
def test_a_change_that_starts_on_other_days_isnt(late: int) -> None:
    """Cities: Skylines II, 15 September 2026: the share held for eight days, then fell on the
    first day of a review bomb."""
    start = change_start(days([80] * (14 + late) + [40] * (14 - late)), UPDATE)

    assert start == Start(day(late), late, on_time=False, first=day(late), last=day(late), up=False)


def test_a_near_tie_goes_to_the_update() -> None:
    """Helldivers 2, 28 April 2026, its real days: the share was already sliding, and a start two
    days before the patch fits as well as one on the day."""
    positives = [238, 152, 141, 128, 160, 179, 139, 156, 133, 125, 140, 165, 177, 136]
    positives += [412, 490, 411, 272, 239, 244, 158]
    reviews = [263, 173, 173, 157, 187, 211, 159, 229, 229, 235, 229, 237, 349, 276]
    reviews += [1781, 2302, 1881, 864, 565, 477, 328]
    rows = [
        replace(row, positives=good, totals=n)
        for row, good, n in zip(days([0] * 21), positives, reviews, strict=True)
    ]

    start = change_start(rows, UPDATE)
    assert start == Start(day(-2), -2, on_time=True, first=day(-2), last=day(0), up=False)
    assert start.width == 3


def test_a_change_says_which_way_and_how_sure_its_day_is() -> None:
    sharp = change_start(days([40] * 14 + [80] * 14), UPDATE)
    # The same 40 points with few reviews and a day in between: several days fit as well.
    loose = change_start(days([80] * 14 + [60] + [40] * 13, reviews=8), UPDATE)

    assert sharp is not None
    assert (sharp.up, sharp.width) == (True, 1)
    assert loose is not None
    assert (loose.up, loose.width > 1) == (False, True)
    assert loose.first <= loose.day <= loose.last


def test_few_reviews_rule_nothing_out() -> None:
    shares = [80] * 20 + [60] * 8

    many = change_start(days(shares, reviews=1000), UPDATE)
    few = change_start(days(shares, reviews=20), UPDATE)

    assert many is not None
    assert few is not None
    assert (many.offset, many.on_time) == (6, False)
    assert (few.offset, few.on_time) == (6, True)


def test_days_without_reviews_are_no_evidence() -> None:
    rows = days([80] * 14 + [40] * 7)
    empty = [DayRow(r.date, 0, 0, r.sale, r.discount) if r.date == UPDATE else r for r in rows]

    start = change_start(empty, UPDATE)

    assert start is not None
    assert start.on_time


def test_without_days_on_both_sides_there_is_no_answer() -> None:
    assert change_start([], UPDATE) is None
    assert change_start(days([80] * 14), UPDATE) is None  # none from the update on
    assert change_start(days([80, 40, 40], before=1), UPDATE) is None
    assert change_start(days([0] * 28, reviews=0), UPDATE) is None
