"""The report schema and its two copies (plan Task 6, design D6, spec §10.4): the stored report
keeps quote spans, review ids and the withheld claims' text; the public copy keeps none of them."""

from __future__ import annotations

import json
import string
from datetime import date

import numpy as np
import pytest

from patchpulse.agent.report import (
    DRAFT_SCHEMA,
    Claim,
    DateWindow,
    Draft,
    EvidenceRef,
    Finding,
    QuoteSpan,
    Report,
    Tolerance,
    WithheldClaim,
    confidence_for,
    plain_figures,
    public_copy,
)
from patchpulse.agent.rules import HypothesisResult


def claim(
    claim_id: str,
    claim_type: str = "descriptive",
    *,
    review_ids: tuple[int, ...] = (),
    quotes: tuple[tuple[int, str], ...] = (),
    text: str = "Negative reviews mentioning performance rose from 12% to 31%.",
    unit: str | None = "pp",
    reworded: bool = False,
) -> Claim:
    return Claim.model_validate(
        {
            "claim_id": claim_id,
            "text": text,
            "claim_type": claim_type,
            "value": 19.0,
            "unit": unit,
            "evidence": {"call_id": "r1.4", "json_path": "aspects.performance.negative.change"},
            "review_ids": list(review_ids),
            "quote_spans": [{"review_id": r, "text": t} for r, t in quotes],
            "reworded": reworded,
        }
    )


HYPOTHESES = [
    HypothesisResult(code=code, status="inconclusive", rule=f"{code}.x", evidence={"v": 1.0})
    for code in ("H1", "H2", "H3", "H4", "H5")
]


def report(
    claims: list[Claim], withheld: list[WithheldClaim] | None = None, **values: object
) -> Report:
    fields: dict[str, object] = {
        "report_id": "p1-7d-52",
        "appid": 553850,
        "scope": "bundle",
        "bundle_id": "p1",
        "horizon": 7,
        "question": None,
        "window": {"start": "2026-09-10", "end": "2026-09-16"},
        "data_version": 52,
        "model_ids": {"draft": "gemini-3.5-flash-lite"},
        "prompt_version": "abc123",
        "summary": "Performance complaints rose after the patch.",
        "findings": [{"title": "Performance", "hypothesis": "H1", "claim_ids": ["c1"]}],
        "hypotheses": [h.model_dump() for h in HYPOTHESES],
        "claims": [c.model_dump() for c in claims],
        "withheld_claims": [w.model_dump() for w in withheld or []],
        "confidence": "medium",
        "basic": False,
        "rule_pass_rates": {"V1": 1.0, "V2": 0.75},
    }
    fields.update(values)
    return Report.model_validate(fields)


def test_tolerance_follows_the_unit() -> None:
    share = claim("c1", unit="pp")
    count = claim("c2", unit="reviews")

    assert share.tolerance == Tolerance(absolute=0.5, relative=None)
    assert count.tolerance == Tolerance(absolute=None, relative=0.02)
    assert share.tolerance.accepts(19.5, 19.0)
    assert not share.tolerance.accepts(19.6, 19.0)
    assert count.tolerance.accepts(102, 100)
    assert not count.tolerance.accepts(103, 100)
    assert claim("c3", unit="%").tolerance == Tolerance(absolute=0.5, relative=None)


def words(rng: np.random.Generator, n: int) -> str:
    letters = list(string.ascii_lowercase)
    return " ".join("".join(rng.choice(letters, size=int(rng.integers(3, 10)))) for _ in range(n))


@pytest.mark.parametrize("seed", range(20))
def test_public_copy_drops_quotes_ids_and_withheld_text(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ids = sorted({int(i) for i in rng.integers(1_000_000_000, 10_000_000_000, size=12)})
    assert len(ids) == 12
    spans = [(rid, words(rng, int(rng.integers(2, 13)))) for rid in ids[:6]]
    verified = [
        claim(f"c{i}", str(rng.choice(["descriptive", "comparative", "causal"])),
              review_ids=tuple(ids[6 + i : 8 + i]), quotes=(spans[i],))
        for i in range(4)
    ]  # fmt: skip
    hidden = words(rng, 15)
    withheld = [
        WithheldClaim(claim=claim("w1", text=hidden, quotes=(spans[4], spans[5])), rule="V3"),
        WithheldClaim(claim=claim("w2", text=hidden + " again"), rule="V7"),
        WithheldClaim(claim=claim("w3", text="caused it"), rule="V3"),
    ]
    stored = report(verified, withheld)

    copy = json.dumps(public_copy(stored))

    for rid, text in spans:
        assert text not in copy
        assert str(rid) not in copy
    for rid in ids:
        assert str(rid) not in copy
    assert hidden not in copy
    assert "caused it" not in copy
    shown = public_copy(stored)
    assert shown["withheld"] == {"V3": 2, "V7": 1}
    assert [c["supported_by"] for c in shown["claims"]] == [None] * 4  # each cites a result
    assert "quote_spans" in stored.claims[0].model_dump()  # the stored copy keeps them


def test_a_claims_line_is_its_figures_basis_or_its_reviews() -> None:
    """Seif, 4 Nov: a claim citing a tool result shows how many reviews its figure was computed
    from; "supported by" counts reviews only for a claim resting on them alone (the example
    reviews a model attaches to a figure aren't what supports it)."""
    figure = claim("c1", review_ids=(11,), quotes=((12, "crashes"),))
    figure = figure.model_copy(update={"based_on": 2310})
    estimate = claim("c2", "comparative")  # an estimate's result has no review count
    reviews = Claim.model_validate(
        {
            "claim_id": "c3",
            "text": "A player reports crashes.",
            "claim_type": "descriptive",
            "review_ids": [11],
            "quote_spans": [{"review_id": 12, "text": "crashes"}],
        }
    )

    shown = public_copy(report([figure, estimate, reviews], []))

    lines = [(c["based_on"], c["supported_by"]) for c in shown["claims"]]
    assert lines == [(2310, None), (None, None), (None, 2)]


def test_public_copy_keeps_reworded_and_drops_findings_without_verified_claims() -> None:
    stored = report(
        [claim("c1", "comparative", reworded=True)],
        [WithheldClaim(claim=claim("c2", "causal"), rule="V4")],
        findings=[
            {"title": "The patch", "hypothesis": "H1", "claim_ids": ["c1", "c2"]},
            {"title": "Only withheld", "hypothesis": "H3", "claim_ids": ["c2"]},
        ],
    )

    shown = public_copy(stored)

    assert shown["claims"][0]["reworded"] is True
    assert shown["findings"] == [{"title": "The patch", "hypothesis": "H1", "claim_ids": ["c1"]}]
    assert shown["withheld"] == {"V4": 1}
    assert [h["code"] for h in shown["hypotheses"]] == ["H1", "H2", "H3", "H4", "H5"]
    assert shown["window"] == {"start": "2026-09-10", "end": "2026-09-16"}


def test_confidence_rule() -> None:
    causal = claim("c1", "causal", review_ids=(1, 2))
    quoted = claim("c2", review_ids=(3,), quotes=((2, "runs badly"),))

    assert confidence_for(report([causal, quoted])) == "high"  # reviews 1, 2 and 3
    # A causal claim the gate allowed, with 2 reviews: medium, never below a report without one
    # (Seif, 26 Oct, reversing the Task 6 ruling the review disputed).
    assert confidence_for(report([causal])) == "medium"
    assert confidence_for(report([quoted, claim("c3", "comparative")])) == "medium"
    reworded = claim("c1", "causal", review_ids=(1, 2, 3), reworded=True)
    assert confidence_for(report([reworded])) == "medium"  # a hedged claim isn't causal
    assert confidence_for(report([])) == "low"


def test_report_round_trips() -> None:
    stored = report(
        [claim("c1", review_ids=(11,), quotes=((11, "frame drops"),))],
        [WithheldClaim(claim=claim("c2", "causal"), rule="V4")],
        question="Why did reviews drop after the patch?",
        scope="question",
    )

    again = Report.model_validate_json(stored.model_dump_json())

    assert again == stored
    assert again.window == DateWindow(start=date(2026, 9, 10), end=date(2026, 9, 16))
    assert again.claims[0].evidence == EvidenceRef(
        call_id="r1.4", json_path="aspects.performance.negative.change"
    )
    assert again.claims[0].quote_spans == [QuoteSpan(review_id=11, text="frame drops")]


def test_the_draft_schema_matches_the_draft_model() -> None:
    claim_schema = DRAFT_SCHEMA["properties"]["claims"]["items"]
    finding_schema = DRAFT_SCHEMA["properties"]["findings"]["items"]
    written = {"claim_id", "text", "claim_type", "value", "unit", "evidence", "review_ids",
               "quote_spans"}  # fmt: skip

    assert set(claim_schema["properties"]) == written
    assert written < set(Claim.model_fields)  # tolerance and reworded aren't the model's
    assert set(finding_schema["properties"]) == set(Finding.model_fields)
    assert "summary" not in DRAFT_SCHEMA["properties"]
    draft = Draft.model_validate(
        {
            "findings": [{"title": "Performance", "hypothesis": "H1", "claim_ids": ["c1"]}],
            "claims": [
                {
                    "claim_id": "c1",
                    "text": "Performance complaints rose.",
                    "claim_type": "descriptive",
                }
            ],
        }
    )
    assert draft.claims[0].tolerance == Tolerance(absolute=None, relative=0.02)


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("Crashes rose by 17.11 percentage points.", "Crashes rose by 17 points."),
        ("They rose by 6.48 pp, then fell 2.50 pp.", "They rose by 6 points, then fell 3 points."),
        ("Down from 5.00% to 3.92% of reviews.", "Down from 5% to 4% of reviews."),
        ("Up from 8.21 to 12.93 points.", "Up from 8 to 13 points."),
        ("It moved by 1.04 points.", "It moved by 1 point."),
        ("Of the +3.24-point change, +1.61 points.", "Of the +3-point change, +2 points."),
    ],
)
def test_a_reader_sees_shares_as_whole_numbers(written: str, shown: str) -> None:
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("It moved by 0.42 points.", "It moved by 0.4 points."),  # not "0 points"
        ("99.72% were positive.", "99.7% were positive."),  # not "100%"
        ("0.04% mention it.", "0.04% mention it."),
        ("100.00% were positive.", "100% were positive."),
    ],
)
def test_rounding_never_turns_some_into_none_or_all(written: str, shown: str) -> None:
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("New players made up 19% of all reviewers in the window.",
         "New players made up 19% of all reviewers."),
        ("During the window, crashes led.", "During the period, crashes led."),
        ("Updates reached 16% of negative reviews in the window after the patch.",
         "Updates reached 16% of negative reviews in the period after the patch."),
        ("Positive reviews reached 94% across the total window.",
         "Positive reviews reached 94% across the total period."),
        ("Sale days occurred on 4 days of the window.",
         "Sale days occurred on 4 days of the period."),
        ("The size of the window can't be changed.", "The size of the window can't be changed."),
        ("It crashes in the window mode.", "It crashes in the window mode."),
        ("Players crash when they resize in the windowed mode.",
         "Players crash when they resize in the windowed mode."),
    ],
)  # fmt: skip
def test_our_word_for_the_days_isnt_shown(written: str, shown: str) -> None:
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("Bug complaints rose by 19.69 points in negative reviews, moving from 36.56% to 56.25%.",
         "Bug complaints rose in negative reviews, moving from 37% to 56%."),
        ("Crashes rose by 30.96 points from 20.29% to 51.25%.", "Crashes rose from 20% to 51%."),
        ("Lag fell by 3.72 pp, from 9.90 percent to 6.18 percent.",
         "Lag fell, from 10 percent to 6 percent."),
        # Another change than the one between the two ends stays.
        ("Bugs rose by 5.20 points while crashes went from 3.10% to 9.40%.",
         "Bugs rose by 5 points while crashes went from 3% to 9%."),
        ("Trust rose from 10.53% to 22.34% of negative reviews, changing by 11.81 points.",
         "Trust rose from 11% to 22% of negative reviews."),
        # Stored before this rule, so already rounded.
        ("Trust rose from 11% to 22% of negative reviews, changing by 12 points.",
         "Trust rose from 11% to 22% of negative reviews."),
        ("Content rose from 19% to 41%, a change of 23 points, among negative reviews.",
         "Content rose from 19% to 41%, among negative reviews."),
        ("Bugs rose from 3% to 9%, a change of 5 points for lag.",
         "Bugs rose from 3% to 9%, a change of 5 points for lag."),
        ("Bugs rose from 3% to 9%, changing by 20 points.",
         "Bugs rose from 3% to 9%, changing by 20 points."),
    ],
)  # fmt: skip
def test_a_change_isnt_shown_beside_its_two_ends(written: str, shown: str) -> None:
    """Rounded apart they don't add up: "rose by 20 points, moving from 37% to 56%"."""
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("Graphics rose from 6.67% to 7.31% of positive reviews.",
         "Graphics rose from 6.7% to 7.3% of positive reviews."),
        ("It went from 6.71 to 6.74 points.", "It went from 6.71 to 6.74 points."),
        ("It stayed from 7.00% to 7.00%.", "It stayed from 7% to 7%."),
    ],
)  # fmt: skip
def test_two_ends_that_differ_never_read_the_same(written: str, shown: str) -> None:
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("Bugs changed by -1.21 points among negative reviews.",
         "Bugs fell by 1 point among negative reviews."),
        ("New players changed by -0.6 points.", "New players fell by 0.6 points."),
        ("Bugs changed by 2.10 points.", "Bugs changed by 2 points."),
    ],
)  # fmt: skip
def test_a_change_below_zero_reads_as_a_fall(written: str, shown: str) -> None:
    assert plain_figures(written) == shown


@pytest.mark.parametrize(
    "text",
    [
        "Bugs rose in negative reviews, moving from 37% to 56%.",
        "Bugs rose by 5 points while crashes went from 3% to 9%.",
        "Graphics rose from 6.7% to 7.3% of positive reviews.",
        "It went from 6.71 to 6.74 points.",
        "99.7% were positive.",
        "It moved by 0.4 points.",
        "0.04% mention it.",
    ],
)
def test_a_sentence_already_plain_stays_as_it_is(text: str) -> None:
    """Stored sentences are made plain again when they are shown."""
    assert plain_figures(text) == text


def test_the_public_copy_makes_a_stored_sentence_plain() -> None:
    stored = report(
        [claim("c1", text="Bugs rose from 19% to 41% of reviews, changing by 23 points.")]
    )

    shown = public_copy(stored)["claims"][0]

    assert shown["text"] == "Bugs rose from 19% to 41% of reviews."
    assert shown["value"] == 19.0


@pytest.mark.parametrize(
    "text",
    [
        "Patch 1.03.2 changed the boss.",
        "Patch 1.03 changed 12 points of balance.",
        "They had played 12.5 hours.",
        "It costs 29.99 euros.",
        "No figure at all.",
    ],
)
def test_other_numbers_are_left_alone(text: str) -> None:
    assert plain_figures(text) == text
