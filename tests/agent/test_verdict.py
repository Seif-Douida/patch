"""The verdict a report opens with (ADR-030): one of four levels, set by fixed rules, in fixed
words."""

from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from agent_fixtures import make_bundle, sample_report
from rule_fixtures import CONFIG, RISEN, mentions, period, row, shares, split

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.evidence import Scope, bundle_scope, core_evidence
from patchpulse.agent.gate import CLEAR_PTS
from patchpulse.agent.rules import CoreEvidence, change_in, decide
from patchpulse.agent.store import (
    StoredReport,
    bundle_verdicts,
    report_fingerprint,
    report_inputs,
    shown_reports,
)
from patchpulse.agent.timing import Start
from patchpulse.agent.tools import Tools, Trace
from patchpulse.agent.verdict import Verdict, decide_verdict, verdict_text
from patchpulse.agent.verifier import CAUSAL_LEXICON
from patchpulse.causal.config import CausalConfig

START = date(2026, 10, 20)
UPDATE = Scope(
    appid=1,
    window=(START, date(2026, 10, 26)),
    baseline=(date(2026, 10, 6), date(2026, 10, 19)),
    start=START,
    bundle_id="p1",
    horizon=7,
    patch=None,
)
QUESTION = replace(UPDATE, bundle_id=None, horizon=None)
BURST = ("volume_spike",)


def share(value: float | None, **counts: int) -> dict[str, Any]:
    return period(200, 40, share=value, **counts)


def moved(
    before: float = 85.0,
    after: float = 65.0,
    *,
    confirmed: bool | None = True,
    effect: tuple[float, float] | None = (-25.0, -10.0),
    flags: tuple[str, ...] = BURST,
    weeks: int = 20,
    **changes: Any,
) -> CoreEvidence:
    """An update whose share fell from 85% to 65% in a burst of reviews that mention it, with an
    estimate that agrees."""
    total = after - before
    near = {True: (total - 2, total + 2), False: (-40.0, 40.0), None: (None, None)}[confirmed]
    lo, hi = effect or (None, None)
    evidence = CoreEvidence(
        estimate=None if effect is None else row(lo, hi, flags=flags),
        window=share(after),
        baseline=share(before),
        near_start=period(150, 30),
        aspects=shares(),
        decomposition={
            **split(total, near, 0.1, (-0.4, 0.6)),
            "compared_with": {"weeks": weeks, "quiet": True},
        },
        mentions=mentions(8.0, 34.0),
    )
    return replace(evidence, **changes)


def verdict(
    evidence: CoreEvidence, config: CausalConfig = CONFIG, scope: Scope = UPDATE
) -> Verdict:
    return decide_verdict(evidence, decide(evidence, config), config, scope)


def test_a_clean_effect_on_a_clear_change_is_established() -> None:
    found = verdict(moved())
    assert (found.level, found.doubts, found.named) == ("established", [], [])
    assert (found.before, found.after) == (85, 65)
    assert found.title == "Established: the update caused it"
    assert found.lede.startswith(
        "Positive reviews fell from 85% to 65% in the 7 days from the update of 20 October 2026"
    )
    assert any("in a burst" in line for line in found.reasons)
    assert "34% of negative reviews mention an update, against 8% before." in found.reasons
    assert found.held_back == ["Other news of those days could have played a part."]


@pytest.mark.parametrize(
    ("counted", "words"),
    [
        (
            mentions(18.0, 2.0),
            "Negative reviews don't mention an update more than before: 2%, against 18%.",
        ),
        (
            mentions(14.0, 22.0),
            "More negative reviews mention an update than before, but not enough to be sure: "
            "22%, against 14%.",
        ),
        (
            mentions(0.0, 40.0, reviews=(200, 29)),
            "There are too few negative reviews to check whether they mention the update.",
        ),
        (
            {"error": "3 of the days compared have no count of mentions yet"},
            "We haven't counted yet how many of these reviews mention an update.",
        ),
        (None, "We haven't counted yet how many of these reviews mention an update."),
    ],
    ids=["fewer", "a few more", "too few reviews", "not counted", "no counts at all"],
)
def test_established_also_needs_the_reviews_to_say_it(
    counted: dict[str, Any] | None, words: str
) -> None:
    """ADR-030: of 7,358 dates without an update, the 10 wrongly called established all had
    reviews that didn't mention an update more than before."""
    found = verdict(moved(mentions=counted))
    assert (found.level, found.title) == ("likely", "Likely the update")
    assert found.doubts == ["not_mentioned"]
    assert found.held_back == [words]


def test_a_rise_is_judged_by_its_positive_reviews() -> None:
    quiet, loud = mentions(8.0, 9.0)["negative"], mentions(8.0, 34.0)["positive"]
    risen = moved(60.0, 80.0, effect=(8.0, 25.0), mentions={"negative": quiet, "positive": loud})
    found = verdict(risen)
    assert found.level == "established"
    assert "34% of positive reviews mention an update, against 8% before." in found.reasons


def test_reviews_that_mention_an_update_credit_nothing_by_themselves() -> None:
    """Tested and dropped: it adds 3 real updates and 13 wrong dates."""
    assert verdict(moved(flags=())).level == "clear"
    assert verdict(moved(effect=(-25.0, 3.0))).level == "clear"
    beside_a_sale = verdict(moved(window=share(65.0, sale=2)))
    assert (beside_a_sale.level, beside_a_sale.doubts) == ("likely", ["sale"])


def test_without_a_burst_the_estimate_is_only_a_hint() -> None:
    """ADR-030: without a burst of reviews, a clear change with an estimated effect is as common
    at dates without an update."""
    found = verdict(moved(flags=()))
    assert (found.level, found.title) == ("clear", "A clear change, cause unknown")
    assert found.doubts == ["no_burst"]
    assert found.held_back == [
        "Our estimate points to the update, but no burst of reviews came with it, and such moves "
        "happen without an update too."
    ]
    beside_a_sale = verdict(moved(flags=("confounded",), near_start=period(150, 30, sale=2)))
    assert beside_a_sale.level == "clear"


@pytest.mark.parametrize(
    ("evidence", "doubt"),
    [
        (moved(flags=("confounded", *BURST), near_start=period(150, 30, sale=2)), "sale"),
        (moved(flags=("after_awards", *BURST)), "after_awards"),
        (moved(aspects=shares(no_reason=RISEN)), "review_bomb"),
        (moved(window=share(65.0, sale=2)), "sale"),
        (moved(window=share(65.0, discount=1)), "sale"),
    ],
)
def test_an_effect_with_one_doubt_is_likely(evidence: CoreEvidence, doubt: str) -> None:
    found = verdict(evidence)
    assert (found.level, found.title) == ("likely", "Likely the update")
    assert doubt in found.doubts
    assert found.held_back


def test_the_5_points_are_the_ones_on_the_page() -> None:
    # 4.4 points before rounding, 5 as shown; then 5.4 before, 5 shown; then 4.6 before, 4 shown.
    assert verdict(moved(89.8, 85.4)).level == "established"
    assert verdict(moved(90.4, 85.0)).level == "established"
    small = verdict(moved(89.4, 84.8))
    assert (small.before, small.after, small.level) == (89, 85, "none")


def test_what_else_went_on_is_said_even_with_too_few_weeks() -> None:
    # We can't tell whether the change is unusual for the game, but the marks of a review bomb
    # and a sale have their own rules.
    found = verdict(
        moved(confirmed=None, weeks=4, aspects=shares(no_reason=RISEN), window=share(65.0, sale=2))
    )
    assert (found.level, found.title) == ("no_data", "Not enough data to tell")
    assert found.named == ["review_bomb", "sale"]
    assert found.also[0].startswith("It has the marks of a review bomb")
    assert found.also[1].startswith("A Steam sale was running")
    nothing = verdict(moved(85.0, 82.0, aspects=shares(no_reason=RISEN)))
    assert (nothing.level, nothing.named, nothing.also) == ("none", [], [])  # nothing to explain


def test_a_range_just_above_zero_never_reads_as_reaching_it() -> None:
    near = verdict(moved(78.0, 84.0, effect=(0.2, 12.2))).reasons[1]
    assert near.endswith("than we'd expect without the update (from under 1 to 12).")
    assert "(from 10 to 25)" in verdict(moved()).reasons[1]


def test_a_small_change_is_never_credited_even_when_the_estimate_clears_zero() -> None:
    found = verdict(moved(85.0, 82.0, effect=(-4.0, -2.0)))
    assert (found.level, found.title, found.named) == ("none", "No clear change", [])
    assert "3 points" in found.reasons[0]


def test_a_change_the_game_also_makes_by_itself_isnt_clear() -> None:
    found = verdict(moved(85.0, 71.0, confirmed=False))
    assert found.level == "none"
    assert "14 points" in found.reasons[0]
    assert "without an update" in found.reasons[0]


@pytest.mark.parametrize(
    ("evidence", "words"),
    [
        (moved(effect=None), "couldn't estimate"),
        (moved(effect=(-25.0, 3.0)), "isn't sure"),
        (moved(effect=(4.0, 9.0)), "other way"),
        (replace(moved(), estimate=row(-25.0, -10.0, method="synth", p=0.4)), "own check"),
    ],
)
def test_a_clear_change_without_a_clean_effect_has_no_known_cause(
    evidence: CoreEvidence, words: str
) -> None:
    found = verdict(evidence)
    assert (found.level, found.title) == ("clear", "A clear change, cause unknown")
    assert any(words in line for line in found.held_back)


def test_a_review_bomb_alone_isnt_the_update() -> None:
    bomb = shares(no_reason=RISEN)
    found = verdict(moved(aspects=bomb, flags=()))
    assert (found.level, found.named) == ("clear", ["review_bomb"])
    assert found.title == "A clear change, with the marks of a review bomb"
    # With a burst the sign holds, so both are named.
    both = verdict(moved(aspects=bomb))
    assert (both.level, both.named) == ("likely", ["review_bomb"])
    assert any("review bomb" in line for line in both.also)


def test_awards_days_in_the_window_leave_the_cause_open() -> None:
    found = verdict(moved(60.0, 80.0, effect=(8.0, 25.0), awards_days=4))
    assert (found.level, found.named) == ("clear", ["awards_week"])
    assert found.title == "A clear change, most likely Steam Awards week"
    fall = verdict(moved(awards_days=4))
    assert fall.title == "A clear change, cause unknown"


def test_who_reviewed_takes_the_place_of_unknown() -> None:
    mix = {**moved().decomposition, **split(-20.0, (-22.0, -18.0), -12.0, (-15.0, -9.0))}
    found = verdict(moved(effect=None, decomposition=mix))
    assert (found.level, found.named) == ("clear", ["who_reviewed"])
    assert found.title == "A clear change, mostly from who reviewed"


def test_a_sale_is_mentioned_never_the_reason() -> None:
    mix = {
        **moved().decomposition,
        **split(-20.0, (-22.0, -18.0), -3.0, (-4.0, -1.0), 12.0, (8.0, 16.0)),
    }
    found = verdict(moved(effect=None, near_start=period(150, 30, sale=3), decomposition=mix))
    assert (found.level, found.named) == ("clear", ["sale"])
    assert found.title == "A clear change, cause unknown"
    assert any("sale" in line for line in found.also)


def event(kind: str, first: str, last: str | None = None) -> dict[str, Any]:
    return {"kind": kind, "first": first, "last": last, "gid": "77"}


WEEKEND = event("free_days", "2026-10-23", "2026-10-26")  # a Friday to a Monday


@pytest.mark.parametrize(
    ("other", "title", "line"),
    [
        (
            event("free_days", "2026-10-20", "2026-10-25"),
            "the free days that came with it",
            "The game was free to play from 20 to 25 October 2026. That can bring in other "
            "players, and we can't tell the two apart.",
        ),
        (
            event("free_days", "2026-10-30", "2026-11-02"),
            "the free weekend that came after it",
            "The game was free to play from 30 October to 2 November 2026.",
        ),
        (
            event("free_days", "2026-12-31", "2027-01-03"),
            "the free weekend that came after it",
            "The game was free to play from 31 December 2026 to 3 January 2027.",
        ),
        (
            event("free_days", "2026-10-21"),
            "the free days that came with it",
            "The game was free to play for a few days from 21 October 2026.",
        ),
        (
            event("free_to_play", "2026-10-20"),
            "the game going free to play",
            "The game went free to play on 20 October 2026. That can bring in other players, and "
            "we can't tell the two apart.",
        ),
        (
            event("new_price", "2026-10-19"),
            "the new price that came with it",
            "The game has had a new price since 19 October 2026. That can bring in other buyers, "
            "and we can't tell the two apart.",
        ),
    ],
)
def test_beside_another_event_both_are_named(other: dict[str, Any], title: str, line: str) -> None:
    """Seif, 25 December 2026: an update beside free days or a new price is a clear change with
    both named, however strong its own signs are."""
    found = verdict(moved(events=(other,)))
    assert (found.level, found.doubts, found.named) == ("clear", [other["kind"]], [other["kind"]])
    assert found.title == f"A clear change: the update, or {title}"
    assert found.lede.endswith("We can't say the update did it.")
    assert found.held_back[0].startswith(line)
    assert found.also == []
    assert [e.model_dump(mode="json") for e in found.events] == [other]


def test_the_free_weekend_isnt_told_apart_from_the_update_it_met() -> None:
    assert verdict(moved(events=(WEEKEND,))).title.endswith("the free weekend that came with it")


def test_an_event_is_named_before_who_reviewed_and_after_a_review_bomb() -> None:
    mix = {**moved().decomposition, **split(-20.0, (-22.0, -18.0), -12.0, (-15.0, -9.0))}
    unsure = moved(effect=(-25.0, 3.0), decomposition=mix, events=(WEEKEND,))
    found = verdict(unsure)
    assert found.title == "A clear change: the update, or the free weekend that came with it"
    assert found.named == ["free_days", "who_reviewed"]
    assert found.also[0].endswith("That can bring in other players.")  # nothing to tell apart
    bomb = verdict(moved(events=(WEEKEND,), aspects=shares(no_reason=RISEN)))
    assert (bomb.level, bomb.title) == ("clear", "A clear change, with the marks of a review bomb")
    assert any("free to play from 23 to 26 October" in line for line in bomb.held_back)


@pytest.mark.parametrize(
    "ruled_out",
    [{"start": Start(date(2026, 10, 25), 5, on_time=False)}, {"effect": (4.0, 9.0)}],
    ids=["started later", "points the other way"],
)
def test_an_update_our_own_data_speak_against_isnt_in_the_title(
    ruled_out: dict[str, Any],
) -> None:
    found = verdict(moved(events=(WEEKEND,), **ruled_out))
    assert (found.level, found.title) == ("clear", "A clear change, cause unknown")
    assert found.also == [
        "The game was free to play from 23 to 26 October 2026. That can bring in other players."
    ]


def test_a_question_without_an_update_still_hears_of_the_event() -> None:
    found = verdict(moved(effect=None, events=(WEEKEND,)), scope=QUESTION)
    assert (found.title, found.named) == ("A clear change, cause unknown", ["free_days"])
    assert found.also[0].startswith("The game was free to play from 23 to 26 October 2026.")


def test_the_two_are_the_update_and_the_event_or_it_isnt_said() -> None:
    """With a review bomb or the awards week too, there are more than two."""
    for more in ({"aspects": shares(no_reason=RISEN)}, {"awards_days": 3}):
        (told,) = [x for x in verdict(moved(events=(WEEKEND,), **more)).held_back if "free to" in x]
        assert told.endswith("That can bring in other players.")


def test_the_reason_in_the_title_is_told_first() -> None:
    more = moved(flags=("after_awards", *BURST), window=share(65.0, sale=2), events=(WEEKEND,))
    found = verdict(more)
    assert "the free weekend" in found.title
    assert len(found.held_back) == 3
    assert "free to play" in found.held_back[0]


def test_the_awards_week_is_told_once() -> None:
    both = verdict(moved(flags=("after_awards", *BURST), awards_days=3))
    assert {"after_awards", "awards_week"} <= set(both.doubts)
    assert sum("Steam Awards" in line for line in both.held_back) == 1


def test_two_events_are_both_told() -> None:
    launch = event("free_to_play", "2026-10-20")
    found = verdict(moved(events=(event("new_price", "2026-10-19"), launch)))
    assert found.title == "A clear change: the update, or the game going free to play"
    assert found.named == ["free_to_play", "new_price"]
    assert len(found.held_back) == 2


def test_nothing_is_named_when_there_is_nothing_to_explain() -> None:
    quiet = moved(
        85.0, 84.0, confirmed=False, aspects=shares(no_reason=RISEN), awards_days=3,
        events=(WEEKEND,),
    )  # fmt: skip
    assert verdict(quiet).named == []
    assert verdict(quiet).also == []
    assert verdict(quiet).events == []


def test_too_little_data_is_a_missing_answer() -> None:
    young = verdict(moved(confirmed=None, weeks=3))
    assert (young.level, young.title) == ("no_data", "Not enough data to tell")
    assert "it has 3" in young.reasons[0]
    empty = verdict(moved(decomposition={"error": "no reviews"}, window=share(None)))
    assert (empty.level, empty.before, empty.after) == ("no_data", 85, None)


def test_a_small_change_needs_no_history() -> None:
    # Under 5 points the answer is the same whatever the game's past weeks say.
    assert verdict(moved(85.0, 83.0, confirmed=None)).level == "none"


def test_a_question_without_an_update_never_mentions_one_as_a_cause() -> None:
    found = verdict(moved(effect=None), scope=QUESTION)
    assert found.level == "clear"
    assert "between 20 October 2026 and 26 October 2026" in found.lede
    assert any("No update" in line for line in found.held_back)


def test_a_missing_price_record_is_said() -> None:
    found = verdict(moved(flags=("discounts_unknown", *BURST)))
    assert found.level == "established"
    assert any("price records" in line for line in found.held_back)


def test_an_estimate_of_other_days_credits_nothing() -> None:
    found = verdict(moved(same_days=False))
    assert found.level == "clear"
    assert found.held_back == [
        "Our estimate covers the 7 days from the update, not the days asked about."
    ]


@pytest.mark.parametrize(
    ("offset", "line"),
    [
        (
            5,
            "The change started around 25 October 2026, 5 days after the update, "
            "so the update doesn't explain it.",
        ),
        (
            -4,
            "The change started around 16 October 2026, before the update, "
            "so the update doesn't explain it.",
        ),
    ],
)
def test_a_change_that_starts_on_other_days_isnt_the_updates(offset: int, line: str) -> None:
    start = Start(START + timedelta(days=offset), offset, on_time=False)

    found = verdict(moved(start=start))

    assert (found.level, found.doubts) == ("clear", ["other_start"])
    assert found.held_back == [line]


def test_a_late_review_bomb_takes_the_updates_place() -> None:
    # Cities: Skylines II, 15 September 2026.
    late = Start(date(2026, 10, 25), 5, on_time=False)
    found = verdict(moved(flags=("volume_spike",), aspects=shares(no_reason=RISEN), start=late))

    assert found.title == "A clear change, with the marks of a review bomb"
    assert "5 days after the update" in verdict_text(found)


def test_a_start_the_data_dont_rule_out_changes_nothing() -> None:
    early = Start(date(2026, 10, 18), -2, on_time=True)
    assert verdict(moved(start=early)) == verdict(moved())


def test_a_rise_is_never_a_review_bomb() -> None:
    rise = moved(60.0, 80.0, effect=(8.0, 25.0), aspects=shares(no_reason=RISEN), flags=())
    found = verdict(rise)
    assert (found.level, found.named) == ("clear", [])
    assert found.doubts == ["no_burst", "review_bomb"]
    assert found.held_back  # it says why, all the same


FLAGS = ("volume_spike", "confounded", "after_awards", "close_update", "discounts_unknown")


def test_every_combination_keeps_the_promises() -> None:
    """Whatever the evidence: "caused" only at the top level, which H1 agrees with, and under it
    only when a clear change is there."""
    levels = set()
    for flags in itertools.chain.from_iterable(
        itertools.combinations(FLAGS, n) for n in range(len(FLAGS) + 1)
    ):
        for after, confirmed, bomb, awards, sale, effect, start, others in itertools.product(
            (65.0, 83.0),
            (True, False, None),
            (True, False),
            (0, 3),
            (0, 2),
            ((-25.0, -10.0), (-9.0, 3.0), (2.0, 8.0), None),
            (None, Start(date(2026, 10, 25), 5, on_time=False)),
            ((), (WEEKEND,)),
        ):
            evidence = moved(
                85.0, after, confirmed=confirmed, effect=effect, flags=flags, awards_days=awards,
                window=share(after, sale=sale),
                aspects=shares(no_reason=RISEN) if bomb else shares(), start=start,
                events=others,
            )  # fmt: skip
            hypotheses = decide(evidence, CONFIG)
            found = decide_verdict(evidence, hypotheses, CONFIG, UPDATE)
            levels.add(found.level)
            words = f"{found.title}. {verdict_text(found)}".replace("cause unknown", "")
            assert bool(CAUSAL_LEXICON.search(words)) == (found.level == "established")
            assert (hypotheses[0].status == "supported") == (found.level == "established")
            if found.level in ("established", "likely", "clear"):
                assert change_in(evidence).clear
            assert bool(found.held_back) or found.level not in ("likely", "clear")
            assert len(verdict_text(found).split()) <= 120
            assert not others or found.level not in ("established", "likely")
            assert "H1" not in words
    assert levels == {"established", "likely", "clear", "none", "no_data"}


def test_an_event_only_ever_takes_the_credit_away() -> None:
    """The same evidence with and without a free weekend: a credit becomes a clear change, and no
    other level moves."""
    credited = 0
    for flags, after, confirmed, bomb, awards, effect in itertools.product(
        (BURST, (), ("after_awards", *BURST), ("close_update", *BURST)),
        (65.0, 83.0),
        (True, False, None),
        (True, False),
        (0, 3),
        ((-25.0, -10.0), (-9.0, 3.0), (2.0, 8.0), None),
    ):
        without, beside = (
            verdict(
                moved(
                    85.0, after, confirmed=confirmed, effect=effect, flags=flags,
                    awards_days=awards, events=events,
                    aspects=shares(no_reason=RISEN) if bomb else shares(),
                )
            )
            for events in ((), (WEEKEND,))
        )  # fmt: skip
        credit = without.level in ("established", "likely")
        credited += credit
        assert beside.level == ("clear" if credit else without.level)
        assert beside.before == without.before
        assert beside.after == without.after
    assert credited > 0


def test_every_update_with_estimates_gets_tonights_verdict() -> None:
    # What the nightly export asks for: p1 has 7- and 14-day estimates, and the site shows 14.
    bundle = make_bundle()

    found = bundle_verdicts(bundle)

    assert list(found) == ["p1"]
    scope = bundle_scope(bundle, "p1", 14)
    evidence = core_evidence(Tools(bundle, Trace(run="t")), scope)
    assert found["p1"] == decide_verdict(
        evidence, decide(evidence, bundle.causal), bundle.causal, scope
    )
    assert "14 days" in found["p1"].lede
    (first, *rest) = bundle.games
    seven = replace(first, estimates=tuple(e for e in first.estimates if e.horizon == 7))
    assert "7 days" in bundle_verdicts(replace(bundle, games=(seven, *rest)))["p1"].lede


def without_estimate(bundle: Bundle, *horizons: int) -> Bundle:
    """The rows are there, as each night stores them, but nothing could be estimated."""
    gone: dict[str, Any] = {"effect": None, "lo90": None, "hi90": None, "reason": "few_placebos"}
    first, *rest = bundle.games
    rows = tuple(replace(e, **gone) if e.horizon in horizons else e for e in first.estimates)
    return replace(bundle, games=(replace(first, estimates=rows), *rest))


def test_without_a_14_day_estimate_the_7_day_one_is_judged() -> None:
    """As in the patch list. The dates without an update were judged this way too (ADR-030)."""
    bundle = make_bundle()

    assert "7 days" in bundle_verdicts(without_estimate(bundle, 14))["p1"].lede
    assert "14 days" in bundle_verdicts(without_estimate(bundle, 7))["p1"].lede
    assert "14 days" in bundle_verdicts(without_estimate(bundle, 7, 14))["p1"].lede


def stored_report(horizon: int, verdict: Verdict | None) -> StoredReport:
    report = sample_report("p1", horizon).model_copy(update={"verdict": verdict})
    return StoredReport(
        report_id=report.report_id,
        bundle_id="p1",
        horizon=horizon,
        run_id=52,
        scope="bundle",
        data_version=52,
        fingerprint="0" * 64,
        prompt_version=report.prompt_version,
        model_ids={},
        basic=False,
        report=report,
        public={},
        created_at=datetime(2026, 12, 25, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("seven", "fourteen", "shown"),
    [
        (True, True, 14),
        (True, False, 7),  # the 14-day estimate couldn't be computed
        (False, True, 14),
        (False, False, 14),
        (None, None, 14),  # from before ADR-030: no verdict to read it from
        (True, None, 14),
        (None, False, 7),
    ],
)
def test_the_report_shown_is_the_one_with_an_estimate(
    seven: bool | None, fourteen: bool | None, shown: int
) -> None:
    known = {
        True: verdict(moved()),
        False: verdict(moved(effect=None)),
        None: None,
    }
    stored = {
        ("p1", 7): stored_report(7, known[seven]),
        ("p1", 14): stored_report(14, known[fourteen]),
    }

    assert shown_reports(stored)["p1"].horizon == shown
    assert shown_reports({("p1", 14): stored["p1", 14]})["p1"].horizon == 14


def test_a_new_line_or_verdict_version_makes_every_report_due_again() -> None:
    inputs = report_inputs(make_bundle(), "p1", 7)
    before = report_fingerprint(inputs)

    assert report_fingerprint(report_inputs(make_bundle(), "p1", 7)) == before
    assert CLEAR_PTS in inputs.thresholds
    assert report_fingerprint(replace(inputs, verdict_version="v0")) != before
    assert report_fingerprint(replace(inputs, thresholds=(*inputs.thresholds[:-1], 8.0))) != before
