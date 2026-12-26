"""The causal gate (plan Task 5, design D7 V4, Seif's option C): when an estimate may be stated as
the patch's effect, and the first condition that blocks it otherwise."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from agent_fixtures import estimate

from patchpulse.agent.gate import (
    AFTER_AWARDS,
    AWARDS_CAVEAT,
    BUSY_WINDOW,
    CAUSES_OFF,
    CLOSE_CAVEAT,
    CLOSE_UPDATE,
    CONFOUNDED,
    DISCOUNTS_NOTE,
    NO_BURST,
    NO_ESTIMATE,
    NOT_CONFIRMED,
    NOT_MENTIONED,
    NOT_VALIDATED,
    OPPOSITE,
    OTHER_DAYS,
    OTHER_EVENT,
    OTHER_START,
    PLACEBO_FAILED,
    RANGE_INCLUDES_ZERO,
    REVIEW_BOMB,
    SMALL_CHANGE,
    SPIKE_CAVEAT,
    VOLUME_SPIKE,
    Change,
    Gate,
    causal_gate,
    no_effect,
)
from patchpulse.causal.config import CausalConfig, read_causal_config
from patchpulse.causal.store import StoredEstimate

REPO = Path(__file__).resolve().parents[2]


def config(
    *,
    validated: bool = True,
    spike_ok: bool = False,
    close_ok: bool = False,
    awards_ok: bool = False,
    names_causes: bool = True,
) -> CausalConfig:
    return CausalConfig(
        "its",
        "e2",
        "ab" * 32,
        validated=validated,
        spike_causal_ok=spike_ok,
        close_causal_ok=close_ok,
        awards_causal_ok=awards_ok,
        names_causes=names_causes,
    )


def row(
    lo: float | None = -14.0,
    hi: float | None = -9.0,
    *,
    method: str = "its",
    p: float | None = None,
    flags: tuple[str, ...] = (),
    outcome: str = "positive_share",
    sample: str = "all",
) -> StoredEstimate:
    effect = None if lo is None or hi is None else (lo + hi) / 2
    return replace(
        estimate(7, method, effect, outcome=outcome, sample=sample),
        lo90=lo,
        hi90=hi,
        p_value=p,
        flags=frozenset(flags),
    )


ALLOWED = Gate(allowed=True, caveat=None, blocked_by=None)


def blocked(reason: str) -> Gate:
    return Gate(allowed=False, caveat=None, blocked_by=reason)


@pytest.mark.parametrize(
    ("case", "settings", "expected"),
    [
        (row(), config(), ALLOWED),
        (row(9.0, 14.0), config(), ALLOWED),  # a rise excludes 0 too
        (row(None, None), config(), blocked(NO_ESTIMATE)),
        (row(-4.0, 1.0), config(), blocked(RANGE_INCLUDES_ZERO)),
        (row(-4.0, 0.0), config(), blocked(RANGE_INCLUDES_ZERO)),  # touching 0 includes it
        (row(method="synth", p=0.2), config(), blocked(PLACEBO_FAILED)),
        (row(method="synth", p=None), config(), blocked(PLACEBO_FAILED)),
        (row(method="synth", p=0.10), config(), ALLOWED),  # spec §9.2's 10% level
        (row(method="synth", p=0.11), config(), blocked(PLACEBO_FAILED)),
        (row(), config(validated=False), blocked(NOT_VALIDATED)),
        (row(outcome="aspect:performance"), config(), blocked(NOT_VALIDATED)),
        (row(sample="established"), config(), blocked(NOT_VALIDATED)),
        (row(outcome="volume"), config(), blocked(NOT_VALIDATED)),
        # Stored by an earlier version of the method, and not recomputed yet.
        (replace(row(), version="e1"), config(), blocked(NOT_VALIDATED)),
        (row(flags=("confounded",)), config(), blocked(CONFOUNDED)),
        (row(flags=("volume_spike",)), config(), blocked(VOLUME_SPIKE)),
        # the first failing condition, in the order above
        (row(-4.0, 1.0, flags=("confounded",)), config(), blocked(RANGE_INCLUDES_ZERO)),
        (row(method="synth", p=0.5), config(validated=False), blocked(PLACEBO_FAILED)),
        (row(flags=("confounded",)), config(validated=False), blocked(NOT_VALIDATED)),
        (row(flags=("confounded", "volume_spike")), config(), blocked(CONFOUNDED)),
        (row(flags=("close_update",)), config(), blocked(CLOSE_UPDATE)),
        (row(flags=("close_update", "volume_spike")), config(), blocked(VOLUME_SPIKE)),
        (row(flags=("after_awards",)), config(close_ok=True), blocked(AFTER_AWARDS)),
        (row(flags=("after_awards", "close_update")), config(), blocked(CLOSE_UPDATE)),
    ],
)
def test_each_gate_condition(case: StoredEstimate, settings: CausalConfig, expected: Gate) -> None:
    assert causal_gate(case, settings) == expected


def test_spike_follows_the_benchmark_verdict() -> None:
    spike = row(flags=("volume_spike",))

    assert causal_gate(spike, config(spike_ok=True)) == Gate(True, SPIKE_CAVEAT, None)
    assert causal_gate(spike, config(spike_ok=False)) == blocked(VOLUME_SPIKE)


def test_a_close_update_follows_its_own_verdict() -> None:
    close = row(flags=("close_update",))
    both = row(flags=("close_update", "volume_spike"))

    assert causal_gate(close, config(close_ok=True)) == Gate(True, CLOSE_CAVEAT, None)
    assert causal_gate(close, config(spike_ok=True)) == blocked(CLOSE_UPDATE)
    assert causal_gate(both, config(spike_ok=True, close_ok=True)) == Gate(
        True, f"{SPIKE_CAVEAT} {CLOSE_CAVEAT}", None
    )


def test_an_update_after_an_awards_week_follows_its_own_verdict() -> None:
    after = row(flags=("after_awards",))

    assert causal_gate(after, config(awards_ok=True)) == Gate(True, AWARDS_CAVEAT, None)
    assert causal_gate(after, config(spike_ok=True, close_ok=True)) == blocked(AFTER_AWARDS)


def test_unknown_discounts_get_the_note() -> None:
    unknown = row(flags=("discounts_unknown",))
    both = row(flags=("discounts_unknown", "volume_spike"))

    assert causal_gate(unknown, config()) == Gate(True, DISCOUNTS_NOTE, None)
    assert causal_gate(both, config(spike_ok=True)) == Gate(
        True, f"{SPIKE_CAVEAT} {DISCOUNTS_NOTE}", None
    )
    assert causal_gate(both, config(spike_ok=False)) == blocked(VOLUME_SPIKE)


def test_a_review_bomb_blocks_crediting_the_patch() -> None:
    """Seif, 3 Nov 2026: Cities: Skylines II's 1.6.2f1 report credited the patch with a drop that
    was the Turkish review bomb a week later; with H3 supported, the estimate isn't the patch's."""
    spike = row(flags=("volume_spike",))

    assert causal_gate(row(), config(), review_bomb=True) == blocked(REVIEW_BOMB)
    assert causal_gate(spike, config(spike_ok=True), review_bomb=True) == blocked(REVIEW_BOMB)
    assert causal_gate(row(), config(), review_bomb=False) == ALLOWED
    # the estimate's own conditions come first
    assert causal_gate(row(flags=("confounded",)), config(), review_bomb=True) == blocked(
        CONFOUNDED
    )
    assert causal_gate(spike, config(spike_ok=False), review_bomb=True) == blocked(VOLUME_SPIKE)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (Change.of(85.0, 73.0, True, mentioned=True), ALLOWED),
        (Change.of(85.0, 73.0, True, mentioned=False), blocked(NOT_MENTIONED)),
        (Change.of(85.0, 73.0, True, mentioned=None), blocked(NOT_MENTIONED)),
        (Change.of(85.0, 81.0, True), blocked(SMALL_CHANGE)),
        (Change.of(85.0, 73.0, False), blocked(NOT_CONFIRMED)),
        (Change.of(85.0, 73.0, None), blocked(NOT_CONFIRMED)),
        (Change.of(73.0, 85.0, True), blocked(OPPOSITE)),
        (Change.of(None, 73.0, None), blocked(SMALL_CHANGE)),
        (Change.of(85.0, 73.0, True, same_days=False), blocked(OTHER_DAYS)),
        (Change.of(85.0, 73.0, True, on_time=False), blocked(OTHER_START)),
        (Change.of(85.0, 73.0, True, sale_days=1), blocked(BUSY_WINDOW)),
        (Change.of(85.0, 73.0, True, discount_days=1), blocked(BUSY_WINDOW)),
        (Change.of(85.0, 73.0, True, awards_days=1), blocked(BUSY_WINDOW)),
        (Change.of(85.0, 73.0, True, mentioned=True, other_event=True), blocked(OTHER_EVENT)),
    ],
)
def test_the_change_on_the_page_must_be_clear_too(change: Change, expected: Gate) -> None:
    """ADR-030: at dates without an update, the estimates that passed every other check stood
    beside changes under 5 points."""
    assert causal_gate(row(flags=("volume_spike",)), config(), change=change) == expected


def test_a_burst_counts_for_the_update_once_the_change_is_known() -> None:
    """ADR-030: with a clear change beside it, a burst is the best sign there is of the update, and
    without one the estimate is as common at dates without an update."""
    clear = Change.of(85.0, 73.0, True, mentioned=True)
    assert causal_gate(row(), config(), change=clear) == blocked(NO_BURST)
    burst = row(flags=("volume_spike",))
    assert causal_gate(burst, config(spike_ok=False), change=clear) == ALLOWED
    # The estimate alone still follows the benchmark's verdict on bursts.
    assert causal_gate(burst, config(spike_ok=False)) == blocked(VOLUME_SPIKE)


def test_what_else_ran_is_named_before_the_reviews_silence() -> None:
    silent = Change.of(85.0, 73.0, True, sale_days=1, mentioned=False)
    burst = row(flags=("volume_spike",))
    assert causal_gate(burst, config(), change=silent) == blocked(BUSY_WINDOW)
    assert causal_gate(burst, config(), review_bomb=True, change=replace(silent, sale_days=0)) == (
        blocked(REVIEW_BOMB)
    )


def test_a_change_counts_as_the_page_prints_it() -> None:
    assert Change.of(89.5, 84.49, True) == Change(90, 84, True)
    assert Change.of(88.49, 83.5, True).points == -4  # 5 points before rounding, 4 on the page
    assert not Change.of(88.49, 83.5, True).large
    assert Change.of(85.0, 80.0, True).large


def test_the_estimates_own_failures_come_first() -> None:
    small = Change.of(85.0, 84.0, False)
    assert causal_gate(row(-2.0, 1.0), config(), change=small) == blocked(RANGE_INCLUDES_ZERO)
    confounded = row(flags=("confounded",))
    assert causal_gate(confounded, config(), change=small) == blocked(SMALL_CHANGE)


def test_nothing_passes_while_no_report_may_name_a_cause() -> None:
    """The rules failed on 30 games they had never seen (reports/evals/new-games.md)."""
    off = config(names_causes=False)

    assert causal_gate(row(), config()).allowed
    assert causal_gate(row(), off).blocked_by == CAUSES_OFF
    assert no_effect(row(), off, Change.of(85.0, 73.0, True, mentioned=True)) == CAUSES_OFF
    assert not read_causal_config(REPO / "config" / "causal.yaml").names_causes
