"""The verdict a report opens with: what changed, since when and what came out around then, set by
fixed rules, in fixed words, with no cause named."""

from __future__ import annotations

import itertools
import re
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from agent_fixtures import make_bundle, sample_report
from rule_fixtures import CONFIG, RISEN, mentions, period, shares, split, topic

from patchpulse.agent import verdict as module
from patchpulse.agent.evidence import Scope, bundle_scope, core_evidence
from patchpulse.agent.gate import CLEAR_PTS
from patchpulse.agent.rules import CoreEvidence, change_in, decide
from patchpulse.agent.store import (
    StoredReport,
    bundle_verdicts,
    horizons_of,
    longest_horizons,
    report_fingerprint,
    report_inputs,
    shown_reports,
)
from patchpulse.agent.timing import Start
from patchpulse.agent.tools import Tools, Trace
from patchpulse.agent.verdict import LIMIT, Verdict, decide_verdict, verdict_text
from patchpulse.agent.verifier import CAUSAL_LEXICON
from patchpulse.labeling.taxonomy import ASPECTS

START = date(2026, 10, 20)
BUNDLE = make_bundle()
UPDATE = replace(
    bundle_scope(BUNDLE, "p1", 7),
    appid=1,
    window=(START, date(2026, 10, 26)),
    baseline=(date(2026, 10, 6), date(2026, 10, 19)),
    start=START,
)
UPDATE = replace(UPDATE, patch=replace(UPDATE.patch, day=START)) if UPDATE.patch else UPDATE
QUESTION = replace(UPDATE, bundle_id=None, horizon=None, patch=None)


def share(value: float | None, reviews: int = 200, **counts: int) -> dict[str, Any]:
    return period(reviews, 40, share=value, **counts)


def start(first: int, last: int, best: int | None = None, *, up: bool = False) -> Start:
    """A start on the update's day plus `best`, between two others."""
    best = first if best is None else best
    day = {n: START + timedelta(days=n) for n in (first, best, last)}
    return Start(day[best], best, on_time=True, first=day[first], last=day[last], up=up)


def around(*items: dict[str, Any], often: float | None = 30.0, days: int = 365) -> dict[str, Any]:
    return {
        "window": ["2026-10-17", "2026-10-21"],
        "items": [item | {"kind": item["kind"], "day": item["day"]} for item in items],
        "often_pct": often if items else None,
        "often_days": days,
    }


NEW_UPDATE = {"kind": "update", "day": "2026-10-20", "title": "Patch 1.2", "gid": "1"}


def moved(
    before: float = 85.0,
    after: float = 65.0,
    *,
    confirmed: bool | None = True,
    usual: int | None = 84,
    weeks: int = 20,
    **changes: Any,
) -> CoreEvidence:
    """An update whose share fell from 85% to 65% on its day."""
    total = after - before
    near = {True: (total - 2, total + 2), False: (-40.0, 40.0), None: (None, None)}[confirmed]
    evidence = CoreEvidence(
        estimate=None,
        window=share(after),
        baseline=share(before),
        near_start=period(150, 30),
        aspects=shares(),
        decomposition={
            **split(total, near, 0.1, (-0.4, 0.6)),
            "compared_with": {"weeks": weeks, "quiet": True},
        },
        mentions=mentions(8.0, 34.0),
        start=start(0, 0, up=after > before),
        usual={"level": usual, "months": 12},
        around=around(NEW_UPDATE),
    )
    return replace(evidence, **changes)


def verdict(evidence: CoreEvidence, scope: Scope = UPDATE) -> Verdict:
    return decide_verdict(evidence, decide(evidence, CONFIG), scope)


# The level.


def test_a_clear_change_is_its_own_title() -> None:
    found = verdict(moved())

    assert (found.level, found.before, found.after, found.usual) == ("clear", 85, 65, 84)
    assert found.title == "Positive reviews fell from 85% to 65%"
    assert found.lede == (
        "Positive reviews fell from 85% to 65% in the 7 days from the update of 20 October 2026."
    )
    assert found.reasons == [
        "This game rarely moves that much by itself in weeks without an update.",
        "Its usual level is 84%, so it is now 19 points below that.",
    ]
    assert found.limit == LIMIT
    assert verdict(moved(60.0, 80.0, usual=62)).title == "Positive reviews rose from 60% to 80%"


@pytest.mark.parametrize(
    ("before", "after", "usual", "level"),
    [
        (56, 85, 87, "back"),  # up again after a review bomb
        (89, 76, 78, "back"),  # down again after a good month
        (56, 85, 91, "clear"),  # still 6 away
        (56, 85, 90, "clear"),  # 5 away: the site calls that below its usual
        (84, 78, 80, "clear"),  # it wasn't away before
        (85, 65, 84, "clear"),
        (56, 85, None, "clear"),  # too young a game to have a usual level
    ],
)
def test_a_change_back_to_the_usual_level_is_said_as_that(
    before: int, after: int, usual: int | None, level: str
) -> None:
    found = verdict(moved(before, after, usual=usual))

    assert found.level == level
    assert (found.title == "Back to its usual level") == (level == "back")


def test_the_words_on_the_usual_level_fit_the_numbers() -> None:
    back = verdict(moved(56.0, 85.0, usual=87))
    assert back.reasons[1] == (
        "Its usual level is 87%, and the days before were 31 points below it."
    )
    assert verdict(moved(92.0, 98.0, usual=95)).reasons[1] == "It is now close to its usual 95%."
    assert len(verdict(moved(usual=None)).reasons) == 1


def test_the_5_points_are_the_ones_on_the_page() -> None:
    # 84.6 to 80.4 reads "85% to 80%" on the page: 5 points, though the share moved by 4.2.
    assert verdict(moved(84.6, 80.4)).level == "clear"
    assert verdict(moved(85.4, 80.6)).level == "none"  # 85% to 81%


def test_a_small_or_ordinary_change_isnt_clear() -> None:
    small, ordinary = verdict(moved(85.0, 82.0)), verdict(moved(confirmed=False))

    for found in (small, ordinary):
        assert (found.level, found.title) == ("none", "No clear change")
        assert (found.started, found.limit, found.around, found.complaints) == (None, None, [], [])
    assert small.lede.startswith("Positive reviews went from 85% to 82%")
    assert small.reasons == [
        f"The share moved by 3 points. We call a change clear from {CLEAR_PTS}."
    ]
    assert "isn't unusual for this game" in ordinary.reasons[0]
    assert verdict(moved(85.0, 85.0)).lede.startswith("Positive reviews stayed at 85%")


def test_too_little_data_is_a_missing_answer() -> None:
    young = verdict(moved(confirmed=None, weeks=3))
    assert (young.level, young.title) == ("no_data", "Not enough data to tell")
    assert "it has 3" in young.reasons[0]
    nothing = verdict(moved(window=share(None, 0), decomposition={"error": "an empty window"}))
    assert (nothing.level, nothing.after) == ("no_data", None)
    first = verdict(moved(baseline=share(None, 0), decomposition={"error": "an empty window"}))
    assert (first.level, first.before) == ("no_data", None)
    # A small change needs no history to be called small.
    assert verdict(moved(85.0, 84.0, confirmed=None)).level == "none"


def test_a_question_without_an_update_never_mentions_one() -> None:
    found = verdict(moved(mentions=None), QUESTION)
    assert found.lede == "Positive reviews fell from 85% to 65% between 20 and 26 October 2026."
    assert found.started == "It started on 20 October 2026."


# Since when.


@pytest.mark.parametrize(
    ("first", "last", "best", "words"),
    [
        (0, 0, 0, "It started on 20 October 2026, the day of the update."),
        (-1, 1, 0, "It started around 20 October 2026."),
        (0, 2, 1, "It started around 21 October 2026."),  # it can still be the update's day
        (3, 3, 3, "It started on 23 October 2026, 3 days after the update."),
        (1, 1, 1, "It started on 21 October 2026, 1 day after the update."),
        (-6, -4, -5, "It started around 15 October 2026, 5 days before the update."),
        (-3, 3, 0, "It started between 17 and 23 October 2026."),
        (-4, 3, 0, "We can't tell which day it started."),  # 8 days
    ],
)
def test_the_start_is_a_day_a_few_days_or_unknown(
    first: int, last: int, best: int, words: str
) -> None:
    found = verdict(moved(start=start(first, last, best)))

    assert found.started == words
    known = last - first < 7
    assert (found.start_first is not None, found.start_last is not None) == (known, known)


def test_a_start_that_goes_the_other_way_isnt_the_changes() -> None:
    found = verdict(moved(start=start(0, 0, up=True)))
    assert (found.started, found.start_first) == ("We can't tell which day it started.", None)
    assert verdict(moved(start=None)).start_first is None


def test_days_in_two_months_or_years_are_both_named() -> None:
    late = replace(QUESTION, window=(date(2026, 12, 28), date(2027, 1, 3)))
    assert "between 28 December 2026 and 3 January 2027" in verdict(moved(), late).lede
    same_year = replace(QUESTION, window=(date(2026, 10, 28), date(2026, 11, 3)))
    assert "between 28 October and 3 November 2026" in verdict(moved(), same_year).lede


# What came out around then.


def test_what_came_out_comes_with_how_often_that_happens() -> None:
    sale = {"kind": "sale", "day": "2026-10-21", "percent": 50}
    found = verdict(moved(around=around(NEW_UPDATE, sale)))

    assert [(a.kind, a.day.isoformat()) for a in found.around] == [
        ("update", "2026-10-20"),
        ("sale", "2026-10-21"),
    ]
    assert found.around_note == (
        "In the year before, 30% of all 5-day periods had something like it too, so being close "
        "doesn't make it the cause."
    )
    text = verdict_text(found)
    assert "Close to it: an update on 20 October, a Steam sale (50% off) on 21 October." in text
    assert "Patch 1.2" not in text  # the studio's own words stay out of ours


@pytest.mark.parametrize(
    ("often", "days", "words"),
    [
        (4.2, 365, "That is rare for this game: 4% of the 5-day periods in the year before"),
        (0.0, 365, "That is rare for this game: under 1% of the 5-day periods"),
        (34.0, 120, "In the 4 months before, 34% of all 5-day periods"),
        (None, 40, "Being close to a change doesn't make something its cause."),
    ],
)
def test_the_note_fits_how_often_it_happens(often: float | None, days: int, words: str) -> None:
    found = verdict(moved(around=around(NEW_UPDATE, often=often, days=days)))
    assert found.around_note is not None
    assert found.around_note.startswith(words)
    assert "prove" in found.around_note or "doesn't make" in found.around_note


def test_when_nothing_came_out_the_page_says_what_we_follow() -> None:
    found = verdict(moved(around=around()))
    assert found.around == []
    assert found.around_note is not None
    assert found.around_note.endswith("None came close to it.")
    # With no day to be close to, there is nothing to say.
    assert verdict(moved(around=around(), start=None)).around_note is None


def test_a_long_list_keeps_what_matters_in_order_of_day() -> None:
    kinds = ("hotfix", "sale", "awards_week", "free_days", "content", "discount", "update")
    items = [{"kind": k, "day": f"2026-10-{17 + n}", "percent": 20} for n, k in enumerate(kinds)]

    found = verdict(moved(around=around(*items)))

    assert [a.kind for a in found.around] == [
        "sale",
        "awards_week",
        "free_days",
        "content",
        "update",
    ]
    assert found.around_more == 2


def test_every_kind_has_its_words() -> None:
    kinds = module.IMPORTANCE
    items = [Around for Around in ({"kind": k, "day": "2026-10-20", "percent": 20} for k in kinds)]
    for item in items:
        text = verdict_text(verdict(moved(around=around(item))))
        assert "on 20 October" in text
    ending = {"kind": "awards_week", "day": "2026-10-20", "ends": True}
    assert "the end of Steam Awards week" in verdict_text(verdict(moved(around=around(ending))))


# What the reviews complain about.


def talked(sides: dict[str, tuple[int, int]], **moved_signals: Any) -> dict[str, Any]:
    """Of 100 negative reviews scored, how many mention each topic before and after."""
    quiet = {"change": 0.0, "lo90": -3.0, "hi90": 3.0}
    found = shares(**moved_signals)
    aspects = {code: {"negative": quiet | topic(*sides.get(code, (0, 0)))} for code in ASPECTS}
    for code, kept in found["aspects"].items():
        aspects[code]["negative"] |= {k: kept["negative"][k] for k in ("change", "lo90", "hi90")}
    return {**found, "aspects": aspects}


BIG: dict[str, Any] = {"window": share(65.0, 2000), "baseline": share(85.0, 2000)}


def test_the_complaints_that_grew_are_told_per_100_reviews() -> None:
    topics = {"stability_bugs": (10, 50), "performance": (20, 30), "content": (30, 31)}
    found = verdict(moved(aspects=talked(topics), **BIG))

    # 10% of 15 negative reviews in 100, then 50% of 35.
    assert [(c.aspect, c.before, c.after) for c in found.complaints] == [
        ("stability_bugs", 1.5, 17.5),
        ("performance", 3.0, 10.5),
        ("content", 4.5, 10.8),  # as many of the negative ones, but there are more of those
    ]
    assert found.complaints_note is None
    assert "Complaints per 100 reviews: stability and bugs from 1.5 to 17.5" in verdict_text(found)


def test_a_rise_tells_the_complaints_that_shrank() -> None:
    risen: dict[str, Any] = {"window": share(85.0, 2000), "baseline": share(65.0, 2000)}
    found = verdict(moved(65.0, 85.0, aspects=talked({"stability_bugs": (50, 10)}), **risen))
    assert [(c.aspect, c.before, c.after) for c in found.complaints] == [
        ("stability_bugs", 17.5, 1.5)
    ]


def test_fun_and_a_topic_the_model_misreads_are_never_a_complaint() -> None:
    topics = {"enjoyment": (0, 90), "access_drm": (0, 90)}
    found = verdict(moved(aspects=talked(topics), **BIG))
    assert (found.complaints, found.complaints_note) == (
        [],
        "No single complaint grew enough to stand out.",
    )


def test_a_few_reviews_are_not_enough_to_say_what_they_complain_about() -> None:
    few: dict[str, Any] = {"window": share(65.0, 99), "baseline": share(85.0, 2000)}
    found = verdict(moved(aspects=talked({"stability_bugs": (10, 50)}), **few))
    assert found.complaints == []
    assert found.complaints_note == (
        "There are too few reviews to compare what they complain about."
    )
    # Enough reviews, but the same move could be chance.
    small: dict[str, Any] = {"window": share(65.0, 110), "baseline": share(85.0, 110)}
    noisy = verdict(moved(aspects=talked({"stability_bugs": (10, 20)}), **small))
    assert noisy.complaints_note == "No single complaint grew enough to stand out."
    assert "tonight" in str(verdict(moved(aspects={"error": "an earlier list"})).complaints_note)


# What else marks it.


def test_the_reviews_that_mention_an_update_are_counted_not_judged() -> None:
    fell = verdict(moved())
    assert fell.also == ["34% of negative reviews mention an update, against 8% before."]
    rose = verdict(moved(60.0, 80.0, usual=62))
    assert rose.also == ["34% of positive reviews mention an update, against 8% before."]
    assert verdict(moved(mentions=mentions(8.0, 34.0, reviews=(200, 29)))).also == []
    assert verdict(moved(mentions={"error": "not counted yet"})).also == []


def test_the_marks_are_told_and_coded() -> None:
    bomb = verdict(moved(aspects=shares(no_reason=RISEN)))
    assert bomb.marks == ["review_bomb"]
    assert "negative reviews that give no reason rose by 24 points" in bomb.also[-1]
    awards = verdict(moved(awards_days=3))
    assert awards.marks == ["awards_week"]
    who = verdict(moved(decomposition=split(-20.0, (-22.0, -18.0), -12.0, (-14.0, -10.0))))
    assert who.marks == ["who_reviewed"]
    # A rise is never a review bomb.
    assert verdict(moved(60.0, 80.0, aspects=shares(no_reason=RISEN))).marks == []


# The words.

# On top of the verifier's own list: words that say one thing made another.
BLAME = re.compile(
    r"\b(?:because|due to|thanks to|led to|leads to|result(?:s|ed)? (?:of|in|from)|owing to"
    r"|responsible|explain\w*|impact\w*|effect\w*|blame\w*|credit\w*|made (?:it|the)|drov\w+"
    r"|driv\w+|trigger\w*|respons\w+|likely|probably|cause\w*)\b",
    re.IGNORECASE,
)


def test_no_sentence_ever_names_a_cause() -> None:
    """Every combination of what a report can meet: levels, starts, lists, complaints and marks."""
    whens = (start(0, 0), start(0, 0, up=True), start(3, 3), start(-3, 3), start(-9, 9), None)
    kinds = [{"kind": k, "day": "2026-10-20", "percent": 20} for k in module.IMPORTANCE]
    lists = (around(), around(*kinds), around(kinds[0], often=2.0), around(kinds[0], often=None))
    topics = (shares(), talked({"stability_bugs": (10, 50)}), shares(no_reason=RISEN))
    counts = (mentions(8.0, 34.0), mentions(34.0, 8.0), {"error": "none"}, None)
    pairs = ((85.0, 65.0), (65.0, 85.0), (85.0, 83.0), (85.0, 85.0))
    seen = 0
    for (
        before,
        after,
    ), confirmed, when, near, aspects, counted, awards, scope in itertools.product(
        pairs, (True, False, None), whens, lists, topics, counts, (0, 2), (UPDATE, QUESTION)
    ):
        found = verdict(
            moved(
                before, after, confirmed=confirmed, start=when, around=near, aspects=aspects,
                mentions=counted, awards_days=awards,
                window=share(after, 2000), baseline=share(before, 2000),
            ),
            scope,
        )  # fmt: skip
        ours = verdict_text(found).replace(LIMIT, "")
        for said in ("being close doesn't make it the cause", "make something its cause"):
            ours = ours.replace(said, "")
        assert not BLAME.search(ours), ours
        assert not CAUSAL_LEXICON.search(ours), ours
        assert (LIMIT in verdict_text(found)) == (found.level in ("clear", "back"))
        assert found.level != "clear" or change_in(moved(before, after, confirmed=confirmed)).clear
        seen += 1
    assert seen == 4 * 3 * 6 * 4 * 3 * 4 * 2 * 2


# Tonight's verdicts and the stored reports.


def test_every_update_gets_tonights_verdict_at_its_longest_days() -> None:
    # What the nightly export asks for, without an estimate: p0 has none, and p1's 14 days are over.
    tonight = replace(BUNDLE, causal=replace(BUNDLE.causal, names_causes=False))
    found = bundle_verdicts(tonight)

    assert list(found) == ["p0", "p1"]
    scope = bundle_scope(tonight, "p1", 14)
    evidence = core_evidence(Tools(tonight, Trace(run="t")), scope)
    assert found["p1"] == decide_verdict(evidence, decide(evidence, tonight.causal), scope)
    assert "14 days" in found["p1"].lede
    assert bundle_verdicts(tonight, only="p1") == {"p1": found["p1"]}


def test_a_report_waits_for_its_days_and_the_long_one_for_a_quiet_fortnight() -> None:
    day = date(2026, 10, 1)
    other = [day, date(2026, 10, 14)]
    assert horizons_of(day, [day], date(2026, 10, 6)) == []
    assert horizons_of(day, [day], date(2026, 10, 7)) == [7]
    assert horizons_of(day, [day], date(2026, 10, 14)) == [7, 14]
    assert horizons_of(day, other, date(2026, 11, 30)) == [7]
    assert horizons_of(day, [day, date(2026, 10, 15)], date(2026, 11, 30)) == [7, 14]
    assert horizons_of(date(2026, 10, 14), other, date(2026, 11, 30)) == [7, 14]


def stored_report(horizon: int) -> StoredReport:
    report = sample_report("p1", horizon)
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


def test_the_report_shown_is_the_longest() -> None:
    stored = {("p1", 14): stored_report(14), ("p1", 7): stored_report(7)}
    assert shown_reports(stored)["p1"].horizon == 14
    assert shown_reports({("p1", 7): stored["p1", 7]})["p1"].horizon == 7


def test_a_report_on_days_that_no_longer_count_isnt_shown() -> None:
    """Another update turned up in the 14 days: only the 7-day report is kept up to date, but a
    Monster Hunter Wilds page showed the old 14-day one for weeks (1 January 2027)."""
    stored = {("p1", 14): stored_report(14), ("p1", 7): stored_report(7)}

    assert shown_reports(stored, {"p1": 7})["p1"].horizon == 7
    assert shown_reports(stored, {"p1": 14})["p1"].horizon == 14
    assert shown_reports({("p1", 14): stored["p1", 14]}, {"p1": 7}) == {}
    assert shown_reports(stored, {"p2": 14}) == {}  # a group gone from tonight's data


def test_the_longest_report_of_each_update_group() -> None:
    bundle = make_bundle()
    game = bundle.games[0]
    start = {p.bundle_id: p.day for p in reversed(game.patches) if p.bundle_id}
    found = longest_horizons(bundle)
    assert set(found) == set(start)
    for bundle_id, day in start.items():
        alone = not any(0 < (other - day).days < 14 for other in start.values())
        assert found[bundle_id] == (14 if alone else 7)
    close = replace(game.patches[-1], patch_id="p8", bundle_id="p8", day=start["p1"] + timedelta(9))
    crowded = replace(bundle, games=(replace(game, patches=(*game.patches, close)),))
    assert longest_horizons(crowded)["p1"] == 7


def test_a_new_verdict_version_or_the_switch_makes_every_report_due_again() -> None:
    inputs = report_inputs(BUNDLE, "p1", 14)
    again = replace(inputs, verdict_version="v0")
    assert report_fingerprint(again) != report_fingerprint(inputs)
    on = replace(BUNDLE, causal=replace(BUNDLE.causal, names_causes=not BUNDLE.causal.names_causes))
    assert report_fingerprint(report_inputs(on, "p1", 14)) != report_fingerprint(inputs)
