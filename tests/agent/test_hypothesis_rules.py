"""The H1-H5 rules (plan Task 5, design D5): each hypothesis's status set by a fixed rule from the
core evidence, never by the model, with the rule's id and the values it read."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from typing import Any

import pytest
from rule_fixtures import CONFIG, FALL, QUIET, RISEN, mentions, period, row, shares, split

from patchpulse.agent import rules, store
from patchpulse.agent.gate import causal_gate
from patchpulse.agent.rules import H3_SIGNALS, CoreEvidence, HypothesisResult, change_in, decide
from patchpulse.causal.config import CausalConfig


def status(evidence: CoreEvidence, code: str, config: CausalConfig = CONFIG) -> tuple[str, str]:
    (result,) = [r for r in decide(evidence, config) if r.code == code]
    return result.status, result.rule


def test_quiet_evidence_points_to_noise() -> None:
    results = decide(QUIET, CONFIG)

    assert [(r.code, r.status) for r in results] == [
        ("H1", "rejected"),
        ("H2", "rejected"),
        ("H3", "rejected"),
        ("H4", "rejected"),
        ("H5", "supported"),
    ]


def test_h1_the_patch() -> None:
    burst = row(-14.0, -9.0, flags=("volume_spike",))
    assert status(replace(FALL, estimate=burst), "H1") == ("supported", "H1.gate_allows")
    assert status(replace(FALL, estimate=row(-14.0, -9.0)), "H1") == (
        "inconclusive",
        "H1.blocked.no_burst",
    )
    silent = replace(FALL, estimate=burst, mentions=mentions(8.0, 9.0))
    assert status(silent, "H1") == ("inconclusive", "H1.blocked.not_mentioned")
    # An estimate alone isn't enough: the share the page shows must have clearly moved (ADR-030).
    assert status(replace(QUIET, estimate=row(-14.0, -9.0)), "H1") == (
        "inconclusive",
        "H1.blocked.small_change",
    )
    swinging = replace(FALL, decomposition=split(-12.0, (-30.0, 6.0), 0.1, (-0.4, 0.6)))
    assert status(replace(swinging, estimate=row(-14.0, -9.0)), "H1") == (
        "inconclusive",
        "H1.blocked.not_confirmed",
    )
    assert status(QUIET, "H1") == ("rejected", "H1.null_band")
    edge = replace(QUIET, estimate=row(-2.0, 2.0))  # the band's ends are inside it
    assert status(edge, "H1") == ("rejected", "H1.null_band")
    just_out = replace(QUIET, estimate=row(-2.5, 1.0))
    assert status(just_out, "H1") == ("inconclusive", "H1.wide_range")
    assert status(replace(QUIET, estimate=row(-6.0, 3.0)), "H1") == (
        "inconclusive",
        "H1.wide_range",
    )
    confounded = row(-14.0, -9.0, flags=("confounded",))
    assert status(replace(FALL, estimate=confounded), "H1") == (
        "inconclusive",
        "H1.blocked.confounded",
    )
    assert status(replace(QUIET, estimate=None), "H1") == ("inconclusive", "H1.no_estimate")
    assert status(replace(QUIET, estimate=row(None, None)), "H1") == (
        "inconclusive",
        "H1.no_estimate",
    )


@pytest.mark.parametrize(
    ("counted", "expected"),
    [
        (mentions(8.0, 18.0), False),  # the measured line is 10.1 points
        (mentions(8.0, 18.5), True),
        (mentions(18.0, 2.0), False),
        (mentions(0.0, 40.0, reviews=(30, 30)), True),
        (mentions(0.0, 40.0, reviews=(29, 100)), None),
        ({"error": "no count"}, None),
        (None, None),
    ],
)
def test_the_reviews_must_mention_an_update_much_more_than_before(
    counted: dict[str, Any] | None, expected: bool | None
) -> None:
    assert change_in(replace(FALL, mentions=counted)).mentioned is expected


def test_the_side_that_moved_the_share_is_the_one_that_counts() -> None:
    """Negative reviews explain a fall, positive ones a rise."""
    sides = {
        "negative": mentions(8.0, 34.0)["negative"],
        "positive": mentions(8.0, 9.0)["positive"],
    }
    risen = replace(FALL, baseline=period(800, 160, share=61.0), mentions=sides)
    assert change_in(replace(FALL, mentions=sides)).mentioned is True
    assert change_in(risen).mentioned is False


def test_h1_isnt_supported_during_a_review_bomb() -> None:
    """Seif, 3 Nov 2026: with H3 supported the gate blocks H1 (Cities: Skylines II's 1.6.2f1
    report credited the patch with the Turkish review bomb that came a week after it)."""
    allowing = replace(CONFIG, spike_causal_ok=True)
    bomb = replace(
        FALL, estimate=row(-14.0, -9.0, flags=("volume_spike",)), aspects=shares(no_reason=RISEN)
    )

    assert status(bomb, "H3", allowing) == ("supported", "H3.big_rise")
    assert status(bomb, "H1", allowing) == ("inconclusive", "H1.blocked.review_bomb")
    assert status(replace(bomb, aspects=QUIET.aspects), "H1", allowing) == (
        "supported",
        "H1.gate_allows",
    )


FELL = (-6.0, (-9.0, -3.0))  # a real change in the share
STEADY = (0.4, (-1.5, 2.3))


def test_h2_a_price_change_or_sale() -> None:
    sale = replace(QUIET, near_start=period(150, 30, sale=1))

    def on_sale(decomposition: dict[str, Any]) -> tuple[str, str]:
        return status(replace(sale, decomposition=decomposition), "H2")

    assert on_sale(split(*FELL, -0.5, (-1.5, 0.5), 30.0, (22.0, 38.0))) == (
        "supported",
        "H2.sale_and_mix",
    )
    assert on_sale(split(*FELL, -2.0, (-3.0, -1.0))) == ("supported", "H2.sale_and_mix")
    assert on_sale(split(*FELL, -0.5, (-1.5, 0.5))) == ("inconclusive", "H2.mix_steady")
    # clear, but under the 5-point bar
    assert on_sale(split(*FELL, -0.5, (-1.5, 0.5), 4.0, (3.0, 5.0))) == (
        "inconclusive",
        "H2.mix_steady",
    )
    assert status(QUIET, "H2") == ("rejected", "H2.no_sale")
    unknown = period(150, 30, unknown=2)
    assert status(replace(QUIET, near_start=unknown), "H2") == (
        "inconclusive",
        "H2.discounts_unknown",
    )


@pytest.mark.parametrize("kind", ["free_days", "free_to_play", "new_price"])
def test_h2_isnt_ruled_out_beside_free_days_or_a_new_price(kind: str) -> None:
    beside = replace(QUIET, events=({"kind": kind, "first": "2026-10-20", "last": None},))
    assert status(beside, "H2") == ("inconclusive", "H2.other_event")
    # A sale keeps its own rules.
    sale = replace(
        beside, near_start=period(150, 30, sale=1), decomposition=split(*FELL, -0.5, (-1.5, 0.5))
    )
    assert status(sale, "H2") == ("inconclusive", "H2.mix_steady")


def test_h2_needs_a_change_to_explain() -> None:
    sale = replace(QUIET, near_start=period(150, 30, discount=3))
    newcomers = replace(sale, decomposition=split(*STEADY, -2.0, (-3.0, -1.0), 30.0, (22.0, 38.0)))
    short_past = replace(
        sale, decomposition=split(-6.0, (None, None), -2.0, (None, None), 30.0, (None, None))
    )

    assert status(newcomers, "H2") == ("inconclusive", "H2.no_change")
    assert status(short_past, "H2") == ("inconclusive", "H2.unknown_change")


@pytest.mark.parametrize("signal", H3_SIGNALS)
@pytest.mark.parametrize("flags", [(), ("volume_spike",)])
def test_h3_a_big_rise_in_any_signal_is_a_review_bomb(signal: str, flags: tuple[str, ...]) -> None:
    # With or without a burst of reviews: Baldur's Gate 3's bomb (December 2024) had none.
    evidence = replace(
        QUIET, estimate=row(-1.0, 1.5, flags=flags), aspects=shares(**{signal: RISEN})
    )

    assert status(evidence, "H3") == ("supported", "H3.big_rise")
    assert status(replace(evidence, estimate=None), "H3") == ("supported", "H3.big_rise")


def test_h3_a_small_rise_isnt_one() -> None:
    spike = row(-1.0, 1.5, flags=("volume_spike",))
    # The largest rise of an ordinary incident: Helldivers 2, September 2025.
    ordinary = shares(developer_trust=(10.4, 7.3, 13.4))
    assert status(QUIET, "H3") == ("rejected", "H3.no_big_rise")
    assert status(replace(QUIET, estimate=spike, aspects=ordinary), "H3") == (
        "rejected",
        "H3.no_big_rise",
    )


def test_h3_too_few_reviews_to_tell() -> None:
    few = shares(no_reason=(18.0, 4.0, 31.0))
    assert status(replace(QUIET, aspects=few), "H3") == ("inconclusive", "H3.wide_range")
    none = shares(**dict.fromkeys(H3_SIGNALS, (None, None, None)))
    assert status(replace(QUIET, aspects=none), "H3") == ("inconclusive", "H3.unknown")


def test_h4_an_audience_shift_not_explained_by_price() -> None:
    large = split(-4.0, (-6.0, -2.0), -3.0, (-4.5, -1.5))  # 75% of the change
    assert status(replace(QUIET, decomposition=large), "H4") == (
        "supported",
        "H4.composition_large",
    )
    assert status(QUIET, "H4") == ("rejected", "H4.composition_small")
    with_sale = replace(QUIET, decomposition=large, near_start=period(150, 30, sale=2))
    assert status(with_sale, "H4") == ("inconclusive", "H4.explained_by_price")
    minor_part = split(-8.0, (-10.0, -6.0), -1.0, (-1.8, -0.2))  # excludes 0, 12% of the change
    assert status(replace(QUIET, decomposition=minor_part), "H4") == (
        "inconclusive",
        "H4.otherwise",
    )
    unsure = split(2.0, (0.5, 3.5), 1.5, (-0.5, 3.5))  # includes 0 but 1.5 points
    assert status(replace(QUIET, decomposition=unsure), "H4") == ("inconclusive", "H4.otherwise")
    # The mix pushed the share up while it fell: it can't be why.
    against = split(-4.0, (-6.0, -2.0), 3.0, (1.5, 4.5))
    assert status(replace(QUIET, decomposition=against), "H4") == ("rejected", "H4.opposite")
    empty = {"error": "no reviews in the baseline window"}
    assert status(replace(QUIET, decomposition=empty), "H4") == (
        "inconclusive",
        "H4.no_decomposition",
    )


def test_h4_needs_a_change_to_explain() -> None:
    """The three wrong answers on the golden controls (16 Nov) were H4 on a share that hadn't
    clearly moved."""
    steady = split(*STEADY, -3.0, (-4.5, -1.5))
    short_past = split(-4.0, (None, None), -3.0, (None, None))

    assert status(replace(QUIET, decomposition=steady), "H4") == ("inconclusive", "H4.no_change")
    assert status(replace(QUIET, decomposition=short_past), "H4") == (
        "inconclusive",
        "H4.unknown_change",
    )
    # A steady mix is ruled out whatever the share did.
    assert status(QUIET, "H4") == ("rejected", "H4.composition_small")


def test_h5_seasonality_or_noise() -> None:
    assert status(QUIET, "H5") == ("supported", "H5.no_change")
    moved = split(-4.0, (-6.0, -2.0), 0.1, (-0.4, 0.6))
    assert status(replace(QUIET, decomposition=moved), "H5") == (
        "rejected",
        "H5.change_established",
    )
    assert status(replace(QUIET, estimate=row(-14.0, -9.0)), "H5") == (
        "rejected",
        "H5.change_established",
    )
    bomb = replace(QUIET, aspects=shares(no_reason=RISEN))
    assert status(bomb, "H5") == ("inconclusive", "H5.other_explanation")
    short_past = split(-4.0, (None, None), -3.0, (None, None))
    assert status(replace(QUIET, decomposition=short_past), "H5") == ("inconclusive", "H5.unknown")
    empty = {"error": "no reviews in the window"}
    assert status(replace(QUIET, decomposition=empty), "H5") == ("inconclusive", "H5.unknown")
    # A game that swings a lot: its range can't tell a 15-point rise from an ordinary week, which
    # isn't the same as knowing it was one. A small change there is still an ordinary week's.
    big = split(15.3, (-1.2, 31.8), 2.3, (-3.2, 7.8))
    assert status(replace(QUIET, decomposition=big), "H5") == ("inconclusive", "H5.big_change")
    fall = split(-8.0, (-24.5, 8.5), 0.1, (-5.0, 5.0))
    assert status(replace(QUIET, decomposition=fall), "H5") == ("inconclusive", "H5.big_change")
    small = split(-3.0, (-19.5, 13.5), 0.1, (-5.0, 5.0))
    assert status(replace(QUIET, decomposition=small), "H5") == ("supported", "H5.no_change")
    # no patch estimate: the before/after difference alone decides
    assert status(replace(QUIET, estimate=None), "H5") == ("supported", "H5.no_change")


def test_a_changed_threshold_redoes_the_reports() -> None:
    # A stored report is redone when its fingerprint changes, which holds every threshold.
    thresholds = {v for k, v in vars(rules).items() if k.endswith(("_PTS", "_SHARE", "_REVIEWS"))}

    assert thresholds <= set(store._THRESHOLDS)


RANGES = [(-14.0, -9.0), (-4.0, 1.0), (None, None), (9.0, 14.0), (-1.0, 1.0)]
METHODS = [("its", None), ("synth", 0.05), ("synth", 0.5)]
FLAGS = [(), ("confounded",), ("volume_spike",), ("discounts_unknown",)]
CONFIGS = [
    CausalConfig("its", "e2", None, validated=v, spike_causal_ok=s, names_causes=True)
    for v, s in itertools.product((True, False), repeat=2)
]


ASPECT_CASES = [QUIET.aspects, shares(no_reason=RISEN)]


@pytest.mark.parametrize("config", CONFIGS)
def test_h1_is_supported_exactly_when_the_gate_allows(config: CausalConfig) -> None:
    for base, (lo, hi), (method, p), flags, aspects in itertools.product(
        (QUIET, FALL), RANGES, METHODS, FLAGS, ASPECT_CASES
    ):
        served = row(lo, hi, method=method, p=p, flags=flags)
        evidence = replace(base, estimate=served, aspects=aspects)
        h1, _, h3, *_ = decide(evidence, config)
        gate = causal_gate(
            served, config, review_bomb=h3.status == "supported", change=change_in(evidence)
        )
        assert (h1.status == "supported") == gate.allowed, (served, config, aspects)


def test_rules_record_the_evidence_they_read() -> None:
    results = decide(QUIET, CONFIG)

    by_code = {r.code: r for r in results}
    assert by_code["H1"].evidence == {
        "effect": 0.25,
        "lo90": -1.0,
        "hi90": 1.5,
        "gate_allowed": False,
    }
    assert by_code["H2"].evidence["sale_days"] == 0
    assert by_code["H2"].evidence["new_players_change"] == 0.0
    assert by_code["H3"].evidence["volume_spike"] is False
    assert by_code["H3"].evidence["no_reason_change"] == 0.5
    assert by_code["H4"].evidence["composition"] == 0.1
    assert (by_code["H5"].evidence["total_lo90"], by_code["H5"].evidence["total_hi90"]) == (
        -1.5,
        2.3,
    )
    for result in results:
        assert result.rule.startswith(result.code + ".")
        assert all(isinstance(v, float | int | bool) or v is None for v in result.evidence.values())
        json.dumps(result.model_dump())
    assert HypothesisResult.model_validate(results[0].model_dump()) == results[0]
