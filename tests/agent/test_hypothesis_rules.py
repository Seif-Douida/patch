"""The H1-H5 rules (plan Task 5, design D5): each hypothesis's status set by a fixed rule from the
core evidence, never by the model, with the rule's id and the values it read."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from typing import Any

import pytest
from agent_fixtures import estimate

from patchpulse.agent.gate import causal_gate
from patchpulse.agent.rules import H3_SIGNALS, CoreEvidence, HypothesisResult, decide
from patchpulse.causal.config import CausalConfig
from patchpulse.causal.store import StoredEstimate
from patchpulse.labeling.taxonomy import NO_REASON

CONFIG = CausalConfig("its", "e2", "ab" * 32, validated=True)


def row(
    lo: float | None, hi: float | None, *, method: str = "its", p: float | None = None,
    flags: tuple[str, ...] = (),
) -> StoredEstimate:  # fmt: skip
    effect = None if lo is None or hi is None else (lo + hi) / 2
    return replace(estimate(7, method, effect), lo90=lo, hi90=hi, p_value=p, flags=frozenset(flags))


def period(
    reviews: int, new_players: int, *, sale: int = 0, discount: int = 0, unknown: int = 0
) -> dict[str, Any]:
    return {
        "reviews": reviews,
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
        return {"negative": {"change": change, "lo90": lo, "hi90": hi}}

    aspects = {signal: side(signal) for signal in H3_SIGNALS if signal != NO_REASON}
    return {"aspects": aspects, NO_REASON: side(NO_REASON)}


RISEN = (24.0, 15.0, 33.0)  # its low end just reaches the bar


def split(
    total: float, total_iv: tuple[float, float], composition: float, comp_iv: tuple[float, float]
) -> dict[str, Any]:
    return {
        "total": total,
        "composition": composition,
        "intervals": {"total": list(total_iv), "composition": list(comp_iv)},
    }


QUIET = CoreEvidence(
    estimate=row(-1.0, 1.5),
    window=period(200, 40),
    baseline=period(800, 160),
    near_start=period(150, 30),
    aspects=shares(),
    decomposition=split(0.4, (-1.5, 2.3), 0.1, (-0.4, 0.6)),
)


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
    assert status(replace(QUIET, estimate=row(-14.0, -9.0)), "H1") == (
        "supported",
        "H1.gate_allows",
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
    assert status(replace(QUIET, estimate=confounded), "H1") == (
        "inconclusive",
        "H1.blocked.confounded",
    )
    assert status(replace(QUIET, estimate=None), "H1") == ("inconclusive", "H1.no_estimate")
    assert status(replace(QUIET, estimate=row(None, None)), "H1") == (
        "inconclusive",
        "H1.no_estimate",
    )


def test_h1_isnt_supported_during_a_review_bomb() -> None:
    """Seif, 3 Nov 2026: with H3 supported the gate blocks H1 (Cities: Skylines II's 1.6.2f1
    report credited the patch with the Turkish review bomb that came a week after it)."""
    allowing = replace(CONFIG, spike_causal_ok=True)
    bomb = replace(
        QUIET, estimate=row(-14.0, -9.0, flags=("volume_spike",)), aspects=shares(no_reason=RISEN)
    )

    assert status(bomb, "H3", allowing) == ("supported", "H3.big_rise")
    assert status(bomb, "H1", allowing) == ("inconclusive", "H1.blocked.review_bomb")
    assert status(replace(bomb, aspects=QUIET.aspects), "H1", allowing) == (
        "supported",
        "H1.gate_allows",
    )


def test_h2_a_price_change_or_sale() -> None:
    sale = period(150, 30, sale=1)
    new_players_up = replace(QUIET, near_start=sale, window=period(200, 100))  # 20% -> 50%
    assert status(new_players_up, "H2") == ("supported", "H2.sale_and_mix")
    mix_moved = split(0.4, (-1.5, 2.3), -2.0, (-3.0, -1.0))
    assert status(replace(QUIET, near_start=sale, decomposition=mix_moved), "H2") == (
        "supported",
        "H2.sale_and_mix",
    )
    assert status(QUIET, "H2") == ("rejected", "H2.no_sale")
    unknown = period(150, 30, unknown=2)
    assert status(replace(QUIET, near_start=unknown), "H2") == (
        "inconclusive",
        "H2.discounts_unknown",
    )
    assert status(replace(QUIET, near_start=sale), "H2") == ("inconclusive", "H2.mix_steady")
    # 20% -> 24% on many reviews: its interval excludes 0, but it's under the 5-point bar
    small_rise = replace(
        QUIET,
        near_start=period(150, 30, discount=3),
        window=period(10_000, 2_400),
        baseline=period(10_000, 2_000),
    )
    assert status(small_rise, "H2") == ("inconclusive", "H2.mix_steady")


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
    with_sale = replace(
        QUIET, decomposition=large, near_start=period(150, 30, sale=2), window=period(200, 100)
    )
    assert status(with_sale, "H4") == ("inconclusive", "H4.explained_by_price")
    minor_part = split(-8.0, (-10.0, -6.0), -1.0, (-1.8, -0.2))  # excludes 0, 12% of the change
    assert status(replace(QUIET, decomposition=minor_part), "H4") == (
        "inconclusive",
        "H4.otherwise",
    )
    unsure = split(2.0, (0.5, 3.5), 1.5, (-0.5, 3.5))  # includes 0 but 1.5 points
    assert status(replace(QUIET, decomposition=unsure), "H4") == ("inconclusive", "H4.otherwise")
    empty = {"error": "no reviews in the baseline window"}
    assert status(replace(QUIET, decomposition=empty), "H4") == (
        "inconclusive",
        "H4.no_decomposition",
    )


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
    sale_mix = replace(QUIET, near_start=period(150, 30, sale=1), window=period(200, 100))
    assert status(sale_mix, "H5") == ("inconclusive", "H5.other_explanation")
    empty = {"error": "no reviews in the window"}
    assert status(replace(QUIET, decomposition=empty), "H5") == ("inconclusive", "H5.unknown")
    # no patch estimate: the before/after difference alone decides
    assert status(replace(QUIET, estimate=None), "H5") == ("supported", "H5.no_change")


RANGES = [(-14.0, -9.0), (-4.0, 1.0), (None, None), (9.0, 14.0), (-1.0, 1.0)]
METHODS = [("its", None), ("synth", 0.05), ("synth", 0.5)]
FLAGS = [(), ("confounded",), ("volume_spike",), ("discounts_unknown",)]
CONFIGS = [
    CausalConfig("its", "e2", None, validated=v, spike_causal_ok=s)
    for v, s in itertools.product((True, False), repeat=2)
]


ASPECT_CASES = [QUIET.aspects, shares(no_reason=RISEN)]


@pytest.mark.parametrize("config", CONFIGS)
def test_h1_is_supported_exactly_when_the_gate_allows(config: CausalConfig) -> None:
    for (lo, hi), (method, p), flags, aspects in itertools.product(
        RANGES, METHODS, FLAGS, ASPECT_CASES
    ):
        served = row(lo, hi, method=method, p=p, flags=flags)
        h1, _, h3, *_ = decide(replace(QUIET, estimate=served, aspects=aspects), config)
        gate = causal_gate(served, config, review_bomb=h3.status == "supported")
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
