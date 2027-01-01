"""The nightly step that writes "What players say" (pipeline/said.py), with a stand-in for the
models. Every sentence and review here is invented."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agent_fixtures import make_bundle, sample_verdict
from sqlalchemy import Engine, select

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.said import (
    COUNT,
    MIN_REVIEWS,
    READ,
    SAID_VERSION,
    TOGETHER,
    Counted,
    Days,
    Found,
    NotCountedError,
    Point,
    Said,
    Sample,
)
from patchpulse.agent.said_live import UnfinishedError, counting_seconds
from patchpulse.agent.said_store import Fall, latest_said
from patchpulse.config import Settings
from patchpulse.db import tables
from patchpulse.labeling.decision_scores import ScoreStore
from patchpulse.labeling.decisions import DecisionAnswer
from patchpulse.labeling.teachers import load_model_config
from patchpulse.pipeline.said import (
    COUNTER,
    START_S,
    SaidOutcome,
    make_section,
    seconds_for,
    write_sections,
)

CRASH = "The game crashes when a mission starts."
FALLS = {"p0": sample_verdict(), "p1": sample_verdict()}


def two_falls() -> Bundle:
    bundle = make_bundle()
    return replace(bundle, causal=replace(bundle.causal, names_causes=False))


def found(text: str = CRASH) -> Found:
    said = Said(
        version=SAID_VERSION,
        points=(Point(text=text, share=35, before=4),),
        counted=2,
        total=2,
        counted_before=1,
        total_before=1,
    )
    counted = (Counted(text, "shown", (7,), 2, 0.35, 0.04),)
    return Found(
        said, counted, Sample((7,), (9,), (7, 8), (9,), 2, 1), {7: {text: 1.0}, 8: {text: 0.0}}
    )


class Clock:
    """Each reading is the next of `readings`; the last one stays."""

    def __init__(self, *readings: float) -> None:
        self.readings = list(readings)

    def __call__(self) -> float:
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


class Section:
    """Gives each fall its answer, in turn."""

    def __init__(self, *answers: Found | Exception | None) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    def __call__(self, fall: Fall) -> Found | None:
        self.asked.append(fall.bundle_id)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def night(
    engine: Engine, settings: Settings, section: Section, clock: Callable[[], float], run_id: int
) -> SaidOutcome:
    return write_sections(
        engine,
        settings,
        two_falls(),
        FALLS,
        run_id=run_id,
        clock=clock,
        deadline=10_000.0,
        section=section,
    )


@pytest.mark.integration
def test_each_fall_is_written_once(migrated_engine: Engine, sql_settings: Settings) -> None:
    first = night(migrated_engine, sql_settings, Section(found(), found()), Clock(0), 61)
    again = night(migrated_engine, sql_settings, Section(), Clock(0), 63)

    assert first == SaidOutcome(falls=2, due=2, written=2, too_few=0, failed=0, remaining=0)
    assert again == SaidOutcome(falls=2, due=0, written=0, too_few=0, failed=0, remaining=0)
    with migrated_engine.connect() as connection:
        stored = latest_said(connection)
        (row, _) = connection.execute(select(tables.said)).all()
    assert {k: v.said.points[0].text for k, v in stored.items()} == {
        ("p1", 14): CRASH,
        ("p0", 14): CRASH,
    }
    assert json.loads(row.evidence_json)["counted"] == [7, 8]


@pytest.mark.integration
def test_what_cannot_be_counted_is_kept_empty_and_the_rest_goes_on(
    migrated_engine: Engine, sql_settings: Settings
) -> None:
    section = Section(NotCountedError("400 of 500 reviews answered"), found())

    outcome = night(migrated_engine, sql_settings, section, Clock(0), 61)

    # Google refuses the same reviews every night: asking again would cost each night's time.
    assert outcome == SaidOutcome(falls=2, due=2, written=2, too_few=0, failed=0, remaining=0)
    with migrated_engine.connect() as connection:
        stored = latest_said(connection)
    assert stored[("p1", 14)].said.points == ()
    assert stored[("p1", 14)].said.withheld == ("not_counted",)


@pytest.mark.integration
def test_a_fall_with_too_few_reviews_or_an_error_waits(
    migrated_engine: Engine, sql_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    section = Section(None, ValueError("the search is down"))

    outcome = night(migrated_engine, sql_settings, section, Clock(0), 61)

    assert outcome == SaidOutcome(falls=2, due=2, written=0, too_few=1, failed=1, remaining=0)
    assert "p0-14d: ValueError: the search is down" in caplog.text


@pytest.mark.integration
def test_no_more_answers_ends_the_night(migrated_engine: Engine, sql_settings: Settings) -> None:
    section = Section(UnfinishedError("300 reviews still to ask"), found())

    outcome = night(migrated_engine, sql_settings, section, Clock(0), 61)

    assert section.asked == ["p1"]  # the next would stop at once too
    assert outcome == SaidOutcome(falls=2, due=2, written=0, too_few=0, failed=0, remaining=2)


@pytest.mark.integration
def test_a_fall_that_would_not_finish_is_not_started(
    migrated_engine: Engine, sql_settings: Settings
) -> None:
    section = Section()

    outcome = night(migrated_engine, sql_settings, section, Clock(9_990.0), 61)

    assert section.asked == []
    assert outcome == SaidOutcome(falls=2, due=2, written=0, too_few=0, failed=0, remaining=2)


# One section, with invented models: what a night asks Google.


class Client:
    """Says yes to a review that crashes."""

    def __init__(self) -> None:
        self.asked = 0

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.asked += 1
        yes = 1.0 if "crashes" in input_text.rsplit("\n", 1)[-1] else 0.0
        return DecisionAnswer(dict.fromkeys(questions, yes), 10)


class Reviews:
    """Half of the period's reviews crash, none before."""

    def negative(self, appid: int, days: Days) -> Sequence[int]:
        return range(1, 201) if days.awards else range(1_001, 1_101)

    def texts(self, ids: Sequence[int]) -> dict[int, str]:
        return {i: "it crashes" if i <= 100 else "it is dull" for i in ids}


def one_fall(reviews: int = 1_000) -> Fall:
    two = two_falls()
    game = two.games[0]
    first = game.days[0].date
    return Fall(
        "p1",
        14,
        game.appid,
        game.name,
        Days(first, first, reviews, reviews // 2),
        Days(first, first, reviews, reviews, awards=False),
    )


def test_counting_takes_as_long_as_google_lets_one_key() -> None:
    config = load_model_config().candidates[COUNTER]

    alone, fives = (counting_seconds(1_000, 0, config, together=n) for n in (1, 5))
    assert alone == 1_200  # 50 look-alike requests a minute
    assert 480 < fives < 600  # the key's tokens a minute
    # More keys have more tokens, never more look-alike requests.
    assert counting_seconds(1_000, 0, config, keys=5, together=1) == alone
    assert counting_seconds(1_000, 0, config, keys=5, together=5) == 240
    # The reviews read are asked about every draft, so each takes longer.
    assert counting_seconds(0, 200, config) > counting_seconds(200, 0, config)


def test_a_section_is_made_with_the_two_models(tmp_path: Path) -> None:
    client = Client()

    def write(system: str, user: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"points": [CRASH]}

    made = make_section(
        one_fall(),
        Reviews(),
        [write, write],
        client,
        ScoreStore(tmp_path / "counts.sqlite"),
        model="m",
        stop=lambda: False,
    )

    assert made is not None
    assert [(p.text, p.share, p.before) for p in made.said.points] == [(CRASH, 50, 0)]
    # Each review once, in fives, and whether the sentence names a person.
    assert client.asked == 300 / TOGETHER + 1


def test_a_section_stops_when_the_time_is_up(tmp_path: Path) -> None:
    with pytest.raises(UnfinishedError, match="out of time"):
        make_section(
            one_fall(),
            Reviews(),
            [lambda *_: {"points": [CRASH]}],
            Client(),
            ScoreStore(tmp_path / "counts.sqlite"),
            model="m",
            stop=lambda: True,
        )


def test_the_time_a_fall_needs_comes_from_its_negative_reviews() -> None:
    small, big = one_fall(2 * MIN_REVIEWS), one_fall(100_000)

    config = load_model_config().candidates[COUNTER]

    assert seconds_for(small, config) < seconds_for(big, config)
    # None before.
    assert seconds_for(big, config) == START_S + counting_seconds(COUNT, READ, config)
