"""Phase 7 Task 6: the nightly teacher spot-check and the weekly agreement (design D3)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from monitoring_fixtures import SENTINEL_TEXT, add_rows, review_row, score_row
from pydantic import SecretStr
from sqlalchemy import Engine, insert, inspect, text

from patchpulse.config import Settings
from patchpulse.db import tables
from patchpulse.labeling import topics_v2
from patchpulse.labeling.decisions import (
    DecisionAnswer,
    DecisionClient,
    DecisionError,
    DecisionUnavailableError,
)
from patchpulse.labeling.taxonomy import ASPECTS
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.teachers import load_model_config
from patchpulse.labeling.topics_v2 import TEACHER_OWN_CUTOFFS, prompt_d4, teacher_rule_hash
from patchpulse.models.metrics import assessable_macro_f1
from patchpulse.monitoring.alerts import _check_body, load_rules
from patchpulse.monitoring.reference import Reference
from patchpulse.monitoring.store import (
    MetricRow,
    StoredTeacherLabel,
    read_teacher_labels,
    write_teacher_labels,
)
from patchpulse.pipeline.spotcheck import (
    SPOTCHECK_ATTEMPTS,
    SPOTCHECK_OUTAGE_PAUSE_S,
    SPOTCHECK_OUTAGE_TRIES,
    SPOTCHECK_SIZE,
    SpotcheckTeacher,
    current_labeller,
    is_holdout,
    make_teacher,
    new_reviews,
    run_spotcheck,
    teacher_outcomes,
    weekly_agreement,
)

LABELLER = "gemini-decision-2"
CHAMPION = "20261012T223218Z"
RUN_ID = 42
CREATED = datetime(2026, 11, 22, 10, 0)


class FakeDecider:
    """Answers yes to `content` for every review; an outage from a given call on or on given calls
    only, and a refusal on given calls."""

    def __init__(
        self,
        *,
        fail_from: int | None = None,
        fail_on: frozenset[int] = frozenset(),
        refuse_on: frozenset[int] = frozenset(),
    ) -> None:
        self.inputs: list[str] = []
        self.fail_from = fail_from
        self.fail_on = fail_on
        self.refuse_on = refuse_on

    @property
    def calls(self) -> int:
        return len(self.inputs)

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        self.inputs.append(input_text)
        failing = self.fail_from is not None and self.calls >= self.fail_from
        if failing or self.calls in self.fail_on:
            raise DecisionUnavailableError(503, "high demand")
        if self.calls in self.refuse_on:
            raise DecisionError(400, f"blocked: {SENTINEL_TEXT}", code="safety")
        return DecisionAnswer({k: 0.9 if k == "content" else 0.05 for k in questions}, 2_700)


def teacher(decider: FakeDecider) -> SpotcheckTeacher:
    return SpotcheckTeacher(decider, LABELLER)


def spotcheck(engine: Engine, decider: FakeDecider, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "run_id": RUN_ID,
        "teacher": teacher(decider),
        "deadline": float("inf"),
        "clock": lambda: 0.0,
        "sleep": lambda _: None,
    }
    return run_spotcheck(engine, **{**arguments, **overrides})


def seed(engine: Engine, n: int = 250) -> None:
    with engine.begin() as connection:
        connection.execute(
            insert(tables.game),
            [
                {
                    "appid": 553850,
                    "name": "Helldivers 2",
                    "genres": "[]",
                    "role": "tracked",
                    "backfill_start": date(2024, 2, 8),
                    "updated_run_id": 1,
                }
            ],
        )
    reviews = [review_row(i, CREATED, first_seen_run_id=RUN_ID) for i in range(1, n + 1)]
    reviews.append(review_row(9_999, CREATED, first_seen_run_id=RUN_ID - 1))  # an older review
    add_rows(engine, reviews)


def test_the_holdout_split_is_stable_and_about_a_fifth() -> None:
    ids = range(1, 10_001)
    share = sum(is_holdout(i) for i in ids) / 10_000
    assert 0.18 <= share <= 0.22
    assert [is_holdout(i) for i in range(50)] == [is_holdout(i) for i in range(50)]


def test_the_teacher_is_asked_as_it_was_for_the_training_labels() -> None:
    review = ReviewIn(review_id=1, game="Hades", voted_up=False, text="It crashes")

    class Unsure(FakeDecider):
        def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
            super().decide(input_text, questions)
            assert questions == prompt_d4().questions
            return DecisionAnswer({k: 0.3 for k in questions}, 2_700)

    decider = Unsure()

    # 0.3 is a yes only where the cut-off is lower.
    assert teacher(decider).topics(review) == frozenset(TEACHER_OWN_CUTOFFS)
    assert decider.inputs == [prompt_d4().input_for(review)]


def test_the_rules_name_changes_with_a_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    before = teacher_rule_hash()
    assert len(before) == 64  # the column's width
    monkeypatch.setattr(topics_v2, "TEACHER_CUTOFF", 0.5)
    assert teacher_rule_hash() != before


@pytest.mark.integration
def test_the_nights_draw_is_labeled_one_request_a_review(migrated_engine: Engine) -> None:
    seed(migrated_engine)
    decider = FakeDecider()

    outcome = spotcheck(migrated_engine, decider)

    assert (outcome.drawn, outcome.labeled) == (SPOTCHECK_SIZE, SPOTCHECK_SIZE)
    assert (outcome.refused, outcome.stopped) == (0, None)
    assert decider.calls == SPOTCHECK_SIZE
    with migrated_engine.connect() as connection:
        labels = read_teacher_labels(connection, source="spotcheck")
    ids = {label.recommendation_id for label in labels}
    assert len(ids) == len(labels) == SPOTCHECK_SIZE
    assert 9_999 not in ids
    assert {(label.model, label.prompt_hash) for label in labels} == {
        (LABELLER, teacher_rule_hash())
    }
    assert all(label.aspects == frozenset({"content"}) for label in labels)


@pytest.mark.integration
def test_an_outage_keeps_the_reviews_already_labeled(
    migrated_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    seed(migrated_engine)
    decider = FakeDecider(fail_from=31)
    pauses: list[float] = []

    with caplog.at_level(logging.INFO, logger="patchpulse.pipeline.spotcheck"):
        outcome = spotcheck(migrated_engine, decider, sleep=pauses.append)

    assert (outcome.labeled, outcome.stopped) == (30, "outage")
    assert decider.calls == 30 + SPOTCHECK_OUTAGE_TRIES  # one review, tried and given up
    assert pauses == [SPOTCHECK_OUTAGE_PAUSE_S] * (SPOTCHECK_OUTAGE_TRIES - 1)
    assert "stopped (outage: 503: high demand)" in caplog.text
    assert f"{LABELLER} is unavailable (503: high demand); try 2 of 3 in 20 s" in caplog.text
    with migrated_engine.connect() as connection:
        assert len(read_teacher_labels(connection)) == 30


@pytest.mark.integration
def test_a_passing_outage_is_waited_out_and_only_its_review_asked_again(
    migrated_engine: Engine,
) -> None:
    # The first night (19 Nov): one 503 ended the spot-check at once, with nothing labeled, and
    # the month's retrain had no recent labels to judge on.
    seed(migrated_engine)
    decider = FakeDecider(fail_on=frozenset({4}))
    pauses: list[float] = []

    outcome = spotcheck(migrated_engine, decider, sleep=pauses.append)

    assert (outcome.labeled, outcome.stopped) == (SPOTCHECK_SIZE, None)
    assert decider.calls == SPOTCHECK_SIZE + 1
    assert decider.inputs[3] == decider.inputs[4]
    assert pauses == [SPOTCHECK_OUTAGE_PAUSE_S]


@pytest.mark.integration
def test_an_outage_never_pauses_past_the_deadline(migrated_engine: Engine) -> None:
    seed(migrated_engine)
    decider = FakeDecider(fail_from=1)
    now = [0.0]

    def pause(seconds: float) -> None:
        now[0] += seconds

    outcome = spotcheck(
        migrated_engine,
        decider,
        deadline=1.5 * SPOTCHECK_OUTAGE_PAUSE_S,
        clock=lambda: now[0],
        sleep=pause,
    )

    assert decider.calls == 2  # a second pause would end past the deadline
    assert now[0] == SPOTCHECK_OUTAGE_PAUSE_S
    assert (outcome.labeled, outcome.stopped) == (0, "outage")


@pytest.mark.integration
def test_a_refused_review_is_skipped_and_its_message_never_logged(
    migrated_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    seed(migrated_engine)

    outcome = spotcheck(migrated_engine, FakeDecider(refuse_on=frozenset({2})))

    assert (outcome.labeled, outcome.refused) == (SPOTCHECK_SIZE - 1, 1)
    assert outcome.stopped is None
    assert "refused (safety)" in caplog.text
    assert SENTINEL_TEXT not in caplog.text


def drawn_ids(engine: Engine, seed_value: int) -> list[int]:
    with engine.connect() as connection:
        drawn = new_reviews(connection, run_id=RUN_ID, n=SPOTCHECK_SIZE, seed=seed_value)
    return [review.review_id for review, _ in drawn]


@pytest.mark.integration
def test_the_draw_keeps_its_random_order(migrated_engine: Engine) -> None:
    seed(migrated_engine)

    first = drawn_ids(migrated_engine, 7)

    assert first == drawn_ids(migrated_engine, 7)  # the same seed, the same order
    assert len(first) == SPOTCHECK_SIZE
    assert first != sorted(first)


@pytest.mark.integration
def test_a_night_cut_short_labels_a_random_part_of_the_draw(migrated_engine: Engine) -> None:
    seed(migrated_engine)
    ticks = iter(range(100))

    outcome = spotcheck(
        migrated_engine, FakeDecider(), deadline=20.0, clock=lambda: float(next(ticks))
    )

    with migrated_engine.connect() as connection:
        labels = read_teacher_labels(connection, source="spotcheck")
    labelled = sorted(label.recommendation_id for label in labels)
    assert (outcome.labeled, outcome.stopped) == (len(labelled), "deadline")
    assert 0 < len(labelled) < SPOTCHECK_SIZE
    lowest = sorted(drawn_ids(migrated_engine, RUN_ID))[: len(labelled)]
    assert labelled != lowest  # not just the earliest-posted reviews of the night


@pytest.mark.integration
def test_spotcheck_labels_hold_no_text(
    migrated_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    seed(migrated_engine)
    caplog.set_level(logging.DEBUG)

    spotcheck(migrated_engine, FakeDecider())

    columns = [
        c["name"] for c in inspect(migrated_engine).get_columns("teacher_label", schema="raw")
    ]
    with migrated_engine.connect() as connection:
        stored = connection.execute(text("SELECT * FROM raw.teacher_label")).all()
    assert all(SENTINEL_TEXT not in str(value) for row in stored for value in row)
    assert "text" not in " ".join(columns)
    assert SENTINEL_TEXT not in caplog.text


def test_agreement_on_constructed_labels() -> None:
    truth = np.zeros((10, len(ASPECTS)), dtype=bool)
    truth[:5, 0] = True
    truth[5:, 3] = True
    assert assessable_macro_f1(truth, truth) == pytest.approx(1.0)  # aspects never seen don't count
    wrong = truth.copy()
    wrong[:, 0] = False
    assert assessable_macro_f1(truth, wrong) == pytest.approx(0.5)


@pytest.mark.integration
def test_weekly_agreement_compares_the_champion_with_the_teacher(migrated_engine: Engine) -> None:
    seed(migrated_engine, n=40)
    add_rows(
        migrated_engine,
        [],
        [
            score_row(
                i,
                CREATED,
                model_version=CHAMPION,
                aspects=["content"] if i <= 30 else ["performance"],
            )
            for i in range(1, 41)
        ]
        + [score_row(i, CREATED, model_version="other", aspects=[]) for i in range(1, 41)],
    )
    spotcheck(migrated_engine, FakeDecider())
    today = datetime.now(UTC).date()

    with migrated_engine.connect() as connection:
        rows = weekly_agreement(
            connection, (today - timedelta(days=7), today), scored_as=CHAMPION, labeller=LABELLER
        )

    by_name = {row.metric: row for row in rows}
    assert by_name["macro_f1"].n == 40
    assert by_name["f1.content"].value == pytest.approx(2 * 30 / (2 * 30 + 10))
    assert by_name["macro_f1"].lo is not None
    assert all(row.family == "agreement" and row.scope == "week" for row in rows)


def reference(agreement: float = 0.75) -> Reference:
    return Reference(
        model_version=CHAMPION,
        languages_top=["english"],
        language_shares={"english": 1.0},
        length_shares={"bin4": 1.0},
        aspect_shares={c: 0.1 for c in ASPECTS},
        uncertain_share=0.0,
        thresholds={c: 0.5 for c in ASPECTS},
        teacher_agreement_macro_f1=agreement,
        sample_ids=[],
        n=1,
        teacher_model=LABELLER,
    )


def week_row(value: float, hi: float) -> MetricRow:
    return MetricRow(
        "agreement",
        "macro_f1",
        "week",
        date(2026, 11, 16),
        date(2026, 11, 22),
        value,
        value - 0.05,
        hi,
        700,
    )


def test_agreement_alert_uses_the_upper_bound() -> None:
    now = datetime(2026, 11, 23, 3, 0)
    rules = load_rules()
    low = {
        o.rule_id: o
        for o in teacher_outcomes(
            [week_row(0.6, 0.69)],
            reference(),
            labeller=LABELLER,
            last_label_at=now,
            first_label_at=now - timedelta(days=30),
            now=now,
            rules=rules,
        )
    }
    close = {
        o.rule_id: o
        for o in teacher_outcomes(
            [week_row(0.6, 0.71)],
            reference(),
            labeller=LABELLER,
            last_label_at=now,
            first_label_at=now - timedelta(days=30),
            now=now,
            rules=rules,
        )
    }

    assert low["agreement_dropped"].breached is True
    assert close["agreement_dropped"].breached is False


def test_agreement_not_compared_across_labellers() -> None:
    """A week labelled by another model than the reference's says nothing, however low its
    agreement, and the body says why (ADR-025)."""
    now = datetime(2026, 11, 23, 3, 0)

    outcomes = {
        o.rule_id: o
        for o in teacher_outcomes(
            [week_row(0.1, 0.2)],
            reference(),
            labeller="gemini-decision-1",
            last_label_at=now,
            first_label_at=now - timedelta(days=30),
            now=now,
            rules=load_rules(),
        )
    }

    dropped = outcomes["agreement_dropped"]
    assert dropped.breached is None
    assert LABELLER in dropped.body
    assert "gemini-decision-1" in dropped.body
    _check_body(dropped.body)  # a refused body would stop the whole monitoring stage


def test_teacher_unavailable_waits_a_week_after_the_first_label() -> None:
    now = datetime(2026, 11, 23, 3, 0)
    rules = load_rules()

    def unavailable(last: datetime | None, first: datetime | None) -> bool | None:
        outcomes = teacher_outcomes(
            [],
            reference(),
            labeller=LABELLER,
            last_label_at=last,
            first_label_at=first,
            now=now,
            rules=rules,
        )
        return {o.rule_id: o for o in outcomes}["teacher_unavailable"].breached

    assert unavailable(None, None) is None  # never labeled yet: nothing to say
    assert unavailable(now - timedelta(days=8), now - timedelta(days=8)) is True
    assert unavailable(now - timedelta(days=2), now - timedelta(days=20)) is False
    assert unavailable(now - timedelta(days=8), now - timedelta(days=30)) is True


def settings(*, key: bool = True) -> Settings:
    return Settings.model_construct(gemini_api_key=SecretStr("k-test") if key else None)


def test_the_nightly_asks_decision_2_on_the_whole_free_quota(tmp_path: Path) -> None:
    made = make_teacher(
        settings(), None,  # type: ignore[arg-type]  # the client is built, never asked
        state_path=tmp_path / "s.json", clock=lambda: CREATED,
    )  # fmt: skip

    assert made.model_id == LABELLER == current_labeller(load_model_config())
    assert isinstance(made.client, DecisionClient)
    assert made.client.max_attempts == SPOTCHECK_ATTEMPTS
    assert made.client.retry_errors is False  # an outage is the spot-check's to wait out
    assert made.client.limiter.tokens_per_minute == 50_000


def test_the_teacher_needs_the_gemini_key_and_a_configured_labeller(tmp_path: Path) -> None:
    models = load_model_config().model_copy(update={"spotcheck": None})

    with pytest.raises(ValueError, match="PP_GEMINI_API_KEY"):
        make_teacher(
            settings(key=False), None,  # type: ignore[arg-type]
            state_path=tmp_path / "s.json", clock=lambda: CREATED,
        )  # fmt: skip
    with pytest.raises(ValueError, match="no spot-check labeller"):
        make_teacher(
            settings(), None,  # type: ignore[arg-type]
            state_path=tmp_path / "s.json", clock=lambda: CREATED, models=models,
        )  # fmt: skip


def week_of_labels(engine: Engine, models: Mapping[int, str]) -> None:
    """Spot-check labels (performance) stored now under each review's model, and the champion's
    scores (performance) beside them."""
    add_rows(
        engine,
        [],
        [score_row(i, CREATED, model_version=CHAMPION, aspects=["performance"]) for i in models],
    )
    labels = [
        StoredTeacherLabel(i, CREATED, model, "p", "spotcheck", frozenset({"performance"}))
        for i, model in models.items()
    ]
    with engine.begin() as connection:
        write_teacher_labels(connection, labels, run_id=1)


def agreement_for(engine: Engine, labeller: str) -> dict[str, MetricRow]:
    today = datetime.now(UTC).date()
    with engine.connect() as connection:
        rows = weekly_agreement(
            connection, (today - timedelta(days=7), today), scored_as=CHAMPION,
            labeller=labeller,
        )  # fmt: skip
    return {row.metric: row for row in rows}


@pytest.mark.integration
def test_weekly_agreement_uses_one_labeller(migrated_engine: Engine) -> None:
    seed(migrated_engine, n=40)
    week_of_labels(
        migrated_engine, {i: "gemini-decision-1" if i <= 20 else LABELLER for i in range(1, 41)}
    )

    rows = agreement_for(migrated_engine, LABELLER)

    assert rows["macro_f1"].n == 20
    labeller = rows[f"labeller.{LABELLER}"]
    assert (labeller.family, labeller.scope, labeller.value, labeller.n) == (
        "agreement",
        "week",
        None,
        20,
    )
