"""A question about a month finds the week an update changed (agent/focus.py): the days asked about
stay unless their change isn't clear and the page of an update inside them shows a clear one."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

from agent_fixtures import LAST, game_data, make_bundle

from patchpulse.agent.bundle import BucketRow, Bundle, DayRow, GameData, PatchRow
from patchpulse.agent.evidence import BASELINE_DAYS, Asked, Scope, bundle_scope
from patchpulse.agent.focus import focused
from patchpulse.agent.store import bundle_verdicts

YEAR_BEFORE = date(2025, 9, 1)
SEPTEMBER = (date(2026, 9, 1), date(2026, 9, 30))
UPDATE = date(2026, 9, 8)


def game(
    weeks: Mapping[date, int],
    updates: Mapping[str, date] | None = None,
    *,
    first: date = YEAR_BEFORE,
) -> GameData:
    """A game at 80% positive, but for the 7 days from each of `weeks`, and its updates."""
    shares = {day + timedelta(days=i): share for day, share in weeks.items() for i in range(7)}
    base = game_data(first)
    days, buckets = [], []
    for d in base.days:
        positives = shares.get(d.date, 80)
        days.append(DayRow(d.date, positives, 100, sale=False, discount=0))
        buckets += [
            BucketRow(d.date, "lt_2h", positives // 4, 25),
            BucketRow(d.date, "10h_50h", positives - positives // 4, 75),
        ]
    posts = tuple(
        PatchRow(k, k, datetime.combine(day, time(12), UTC), day, f"Update {k}", "patch", k)
        for k, day in ({"a": UPDATE} if updates is None else updates).items()
    )
    return replace(
        base, days=tuple(days), buckets=tuple(buckets), patches=posts, estimates=(), events=()
    )


def bundle_of(data: GameData) -> Bundle:
    bundle = make_bundle(data)
    return replace(bundle, causal=replace(bundle.causal, names_causes=False))


def asked_about(window: tuple[date, date], patch: PatchRow | None = None) -> Scope:
    start = window[0]
    return Scope(
        appid=game_data().appid,
        window=window,
        baseline=(start - timedelta(days=BASELINE_DAYS), start - timedelta(days=1)),
        start=start,
        bundle_id=None if patch is None else patch.bundle_id,
        horizon=None if patch is None else 14,
        patch=patch,
    )


def test_a_week_lost_in_a_month_is_found() -> None:
    bundle = bundle_of(game({UPDATE: 65}))

    found = focused(bundle, asked_about(SEPTEMBER))

    # The days and the verdict of the update's own page, so the two can't disagree.
    page = bundle_scope(bundle, "a", 14)
    assert found == replace(page, asked=Asked(*SEPTEMBER, before=80, after=77))
    assert bundle_verdicts(bundle)["a"].level == "clear"


def test_days_with_a_clear_change_stay() -> None:
    bundle = bundle_of(game({UPDATE: 50}))
    scope = asked_about((UPDATE - timedelta(days=3), UPDATE + timedelta(days=8)))

    assert focused(bundle, scope) is scope


def test_an_update_that_changed_nothing_is_no_answer() -> None:
    scope = asked_about(SEPTEMBER)

    assert focused(bundle_of(game({})), scope) is scope


def test_a_change_without_an_update_isnt_searched_for() -> None:
    scope = asked_about(SEPTEMBER)

    assert focused(bundle_of(game({UPDATE: 65}, {})), scope) is scope


def test_an_update_outside_the_days_doesnt_count() -> None:
    bundle = bundle_of(game({UPDATE: 65}))
    scope = asked_about((UPDATE + timedelta(days=1), UPDATE + timedelta(days=30)))

    assert focused(bundle, scope) is scope


def test_of_several_updates_the_biggest_move_is_the_answer() -> None:
    days = (date(2026, 7, 20), date(2026, 9, 30))
    early, late = date(2026, 7, 28), date(2026, 9, 8)

    def chosen(first: int, second: int) -> str | None:
        data = game({early: first, late: second}, {"a": early, "b": late})
        return focused(bundle_of(data), asked_about(days)).bundle_id

    assert (chosen(66, 60), chosen(60, 66)) == ("b", "a")
    assert chosen(64, 64) == "a"  # the earliest of two alike


def test_a_question_about_one_update_isnt_answered_with_another() -> None:
    data = game({date(2026, 9, 22): 65}, {"a": UPDATE, "b": date(2026, 9, 22)})
    days = (UPDATE, UPDATE + timedelta(days=27))

    about_a = asked_about(days, data.patches[0])
    assert focused(bundle_of(data), about_a) is about_a
    assert focused(bundle_of(data), asked_about(days)).bundle_id == "b"


def test_a_week_asked_about_stays_that_week() -> None:
    week = (UPDATE - timedelta(days=6), UPDATE)
    scope = asked_about(week)

    assert focused(bundle_of(game({UPDATE: 65})), scope) is scope


def test_too_few_past_weeks_stay_too_few() -> None:
    bundle = bundle_of(game({UPDATE: 20}, first=date(2026, 8, 1)))
    scope = asked_about(SEPTEMBER)

    assert focused(bundle, scope) is scope


def test_an_update_without_a_full_week_has_no_page_to_follow() -> None:
    update = LAST - timedelta(days=4)
    bundle = bundle_of(game({update: 60}, {"a": update}))
    scope = asked_about((LAST - timedelta(days=29), LAST))

    assert focused(bundle, scope) is scope


def test_days_cut_at_the_end_of_the_data_arent_cut_any_more() -> None:
    update = LAST - timedelta(days=10)
    bundle = bundle_of(game({update: 65}, {"a": update}))
    cut = replace(asked_about((LAST - timedelta(days=29), LAST)), data_ends=LAST)

    found = focused(bundle, cut)

    assert (found.window[0], found.data_ends) == (update, None)
