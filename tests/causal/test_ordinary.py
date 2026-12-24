"""How much a game's weeks differ by themselves (ADR-029): the range a change is given."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import date, timedelta

import numpy as np
import pytest

from patchpulse.causal.ordinary import ordinary_weeks
from patchpulse.causal.placebos import TEXTBOOK, Change, Spread

START = date(2026, 6, 4)


def before(days: int) -> date:
    return START - timedelta(days=days)


def judged(
    past: Mapping[date, Change] | None = None,
    *,
    days: int = 7,
    busy: Collection[date] = (),
    first_day: date | None = None,
) -> tuple[Mapping[str, Spread] | None, int, bool, list[date]]:
    """The past weeks' spread, and the weeks asked for; without `past` every week moved 3 points."""
    asked: list[date] = []

    def week(start: date) -> dict[str, Change] | None:
        asked.append(start)
        if past is None:
            return {"total": Change(3.0, 1.0)}
        return {"total": past[start]} if start in past else None

    found = ordinary_weeks(week, START, days, busy, first_day or before(500))
    return found.spreads, found.weeks, found.quiet, asked


def test_quiet_weeks_come_first() -> None:
    spreads, weeks, quiet, asked = judged(busy={before(20)})

    assert (quiet, weeks) == (True, 50)
    assert before(7) in asked
    # The update 20 days before spoils the windows holding it and the week after it.
    assert before(14) not in asked
    assert before(21) not in asked
    assert before(28) in asked
    assert min(asked) == before(364)
    assert spreads is not None


def test_a_game_that_never_rests_is_judged_by_every_past_week() -> None:
    every_five_days = {before(d) for d in range(1, 400, 5)}

    _, weeks, quiet, asked = judged(days=14, busy=every_five_days)

    assert (quiet, weeks) == (False, 51)
    assert sorted(asked) == [before(d) for d in range(364, 13, -7)]


def test_under_nine_past_weeks_there_is_nothing_to_judge_by() -> None:
    eight, eight_weeks, *_ = judged(first_day=before(56))
    nine, nine_weeks, *_ = judged(first_day=before(63))

    assert (eight, eight_weeks) == (None, 8)
    assert nine is not None
    assert nine_weeks == 9


def test_weeks_without_reviews_dont_count() -> None:
    spreads, weeks, *_ = judged({before(7 * k): Change(2.0, 1.0) for k in range(1, 9)})

    assert (spreads, weeks) == (None, 8)


def test_equal_weeks_give_their_own_ninetieth_percentile() -> None:
    # 19 weeks that moved 1 to 19 points, each measured with the same error: the limit is the
    # ceil(0.9 * 20) = 18th smallest, whatever part of the swing sampling explains.
    past = {before(7 * k): Change((-1.0) ** k * k, 2.0) for k in range(1, 20)}

    spreads, *_ = judged(past)

    assert spreads is not None
    assert spreads["total"].half_width(2.0) == pytest.approx(18.0)


def test_swings_dont_shrink_with_the_number_of_reviews() -> None:
    # A game measured to 0.2 points (50,000 reviews a week) swung by 4 points a week. With 25
    # times fewer reviews (an error of 1 point) its weeks swing by about as much, not 25 times.
    rng = np.random.default_rng(5)
    past = {before(7 * k): Change(float(rng.normal(0, 4)), 0.2) for k in range(1, 53)}

    spreads, *_ = judged(past)

    assert spreads is not None
    then, now = spreads["total"].half_width(0.2), spreads["total"].half_width(1.0)
    assert 5.0 < then < 9.0
    assert then < now < 1.1 * then


def test_a_range_is_never_under_the_textbooks() -> None:
    # Weeks that differ less than sampling alone gives are luck.
    spreads, *_ = judged({before(7 * k): Change(0.1, 1.0) for k in range(1, 40)})

    assert spreads is not None
    assert spreads["total"].half_width(1.0) == pytest.approx(TEXTBOOK)


def test_false_alarms_stay_at_ten_percent_when_the_reviews_shrink() -> None:
    rng = np.random.default_rng(3)
    alarms = 0
    for _ in range(1000):
        errors = np.linspace(2.0, 0.5, 41)  # this week's is 2 points, a year ago's was 0.5
        moved = rng.normal(0, np.sqrt(errors**2 + 1.5**2))
        past = {before(7 * k): Change(float(moved[k]), float(errors[k])) for k in range(1, 41)}
        spreads, *_ = judged(past)
        assert spreads is not None
        alarms += abs(float(moved[0])) > spreads["total"].half_width(float(errors[0]))

    assert 0.06 <= alarms / 1000 <= 0.14
