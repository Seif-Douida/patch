"""The mentions stage (ADR-030): per game and day, how many negative and positive reviews mention an
update, newest days first within a time budget. The reviews are invented."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, insert, text

from patchpulse.config import Settings
from patchpulse.db import tables
from patchpulse.db.engine import make_engine
from patchpulse.db.migrate import upgrade_to_head
from patchpulse.db.provision import WRITER_USER, provision_writer
from patchpulse.ingest.coverage import Coverage
from patchpulse.labeling.update_words import WORDS_VERSION
from patchpulse.pipeline.mentions import (
    BLOCK_DAYS,
    MentionsOutcome,
    count_mentions,
    days_to_count,
    in_blocks,
)

TODAY = date(2026, 12, 25)
GAME, OTHER, DONOR = 553850, 949230, 548430
ROLES = {GAME: "tracked", OTHER: "tracked", DONOR: "donor"}


def ago(days: int) -> date:
    return TODAY - timedelta(days=days)


def at(day: date, hour: int = 0) -> datetime:
    return datetime.combine(day, time(hour), UTC)


TONIGHT = at(TODAY, 3)
FOUR_DAYS_AGO = ago(4)


def covered(first: datetime, last: datetime = TONIGHT) -> dict[int, Coverage]:
    return {GAME: Coverage(first, last)}


def test_every_complete_day_a_game_covers_is_counted() -> None:
    assert days_to_count(covered(at(ago(4))), {}, TODAY) == {ago(n): {GAME} for n in (1, 2, 3, 4)}


def test_the_day_a_history_has_only_reached_the_middle_of_waits() -> None:
    assert min(days_to_count(covered(at(ago(4), 9)), {}, TODAY)) == ago(3)


def test_a_game_that_failed_tonight_stops_at_its_own_last_complete_day() -> None:
    behind = covered(at(ago(5)), at(ago(2), 3))
    assert max(days_to_count(behind, {}, TODAY)) == ago(3)


def test_a_recent_day_is_counted_again_until_its_edits_are_in() -> None:
    """A review may be edited for two days after it was written, so a day settles on its third."""
    counted = {
        (GAME, ago(1)): (WORDS_VERSION, ago(0)),
        (GAME, ago(4)): (WORDS_VERSION, ago(2)),  # two days after: not settled then
        (GAME, ago(5)): (WORDS_VERSION, ago(2)),  # three days after: settled
        (GAME, ago(6)): ("w0", ago(0)),  # another list of words
    }
    due = days_to_count(covered(at(ago(6))), counted, TODAY)
    assert sorted(due) == [ago(6), ago(4), ago(3), ago(2), ago(1)]


def test_days_go_in_blocks_newest_first() -> None:
    days = [ago(1), ago(2), ago(1 + BLOCK_DAYS), ago(40)]
    assert in_blocks({d: {GAME} for d in reversed(days)}) == [
        [ago(1), ago(2)],
        [ago(1 + BLOCK_DAYS)],
        [ago(40)],
    ]
    assert in_blocks({}) == []


class Ticking:
    """A clock that moves by `step` seconds at each reading."""

    def __init__(self, step: float = 0.0) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def review(
    rid: int,
    day: date,
    words: str,
    *,
    appid: int = GAME,
    voted_up: bool = False,
    language: str = "english",
    edited_after: int = 0,
) -> dict[str, Any]:
    created = datetime.combine(day, time(12))
    return {
        "recommendation_id": rid,
        "timestamp_updated": created + timedelta(days=edited_after),
        "appid": appid,
        "author_hash": "a" * 64,
        "language": language,
        "review_text": words,
        "timestamp_created": created,
        "voted_up": voted_up,
        "votes_up": 0,
        "votes_funny": 0,
        "weighted_vote_score": 0.0,
        "comment_count": 0,
        "steam_purchase": True,
        "received_for_free": False,
        "written_during_early_access": False,
        "first_seen_run_id": 1,
        "last_seen_run_id": 1,
    }


@pytest.fixture
def engine(new_database: Callable[[], Settings]) -> Engine:
    """As the nightly job connects: the least-privilege writer."""
    admin = new_database()
    upgrade_to_head(make_engine(admin))
    with make_engine(admin).begin() as connection:
        provision_writer(connection, password="Writer-Mentions-1")
        connection.execute(
            insert(tables.game),
            [
                {
                    "appid": appid,
                    "name": f"Game {appid}",
                    "genres": "[]",
                    "role": role,
                    "backfill_start": date(2024, 7, 1),
                    "updated_run_id": 1,
                }
                for appid, role in ROLES.items()
            ],
        )
    return make_engine(
        admin.model_copy(
            update={"db_user": WRITER_USER, "db_password": SecretStr("Writer-Mentions-1")}
        )
    )


def store(engine: Engine, *reviews: dict[str, Any], first: date = FOUR_DAYS_AGO) -> None:
    with engine.begin() as connection:
        connection.execute(insert(tables.steam_review), list(reviews))
        for appid in {r["appid"] for r in reviews}:
            connection.execute(
                insert(tables.ingest_state).values(
                    appid=appid,
                    covered_from=datetime.combine(first, time()),
                    covered_to=datetime.combine(TODAY, time(3)),
                    updated_run_id=1,
                )
            )


def count(engine: Engine, *, today: date = TODAY, budget_s: float = 60.0, step: float = 0.0,
          run_id: int = 7) -> MentionsOutcome:  # fmt: skip
    clock = Ticking(step)
    return count_mentions(engine, run_id=run_id, today=today, clock=clock, deadline=budget_s)


def rows(engine: Engine) -> dict[tuple[int, date], tuple[int, int, int, int]]:
    with engine.connect() as connection:
        found = connection.execute(
            text(
                "SELECT appid, day, negative, negative_mentions, positive, positive_mentions "
                "FROM app.update_mentions"
            )
        ).all()
    return {(r.appid, r.day): tuple(r)[2:] for r in found}


@pytest.mark.integration
def test_the_counts_per_day_and_vote(engine: Engine) -> None:
    store(
        engine,
        review(1, ago(4), "the update broke it"),
        review(2, ago(4), "boring"),
        review(3, ago(4), "love the patch", voted_up=True),
        review(4, ago(2), "更新之后闪退", language="schinese"),
        review(5, ago(2), "nice", appid=OTHER, voted_up=True),
        review(6, TODAY, "update"),  # today isn't over
        review(7, ago(2), "update", appid=DONOR),  # a donor gets no report
    )

    outcome = count(engine)

    assert outcome == MentionsOutcome(days=8, reviews=5, remaining=0)
    found = rows(engine)
    assert found[GAME, ago(4)] == (2, 1, 1, 1)
    assert found[GAME, ago(2)] == (1, 1, 0, 0)
    assert found[OTHER, ago(2)] == (0, 0, 1, 0)
    assert found[GAME, ago(3)] == (0, 0, 0, 0)  # counted: it had none
    assert len(found) == 8


@pytest.mark.integration
def test_a_review_counts_as_it_was_within_two_days(engine: Engine) -> None:
    """An edit months later speaks of another update."""
    store(
        engine,
        review(1, ago(9), "fine"),
        review(1, ago(9), "fine until the update", edited_after=2),
        review(2, ago(9), "fine"),
        review(2, ago(9), "the update killed it", edited_after=6),
        review(3, ago(9), "the update killed it", edited_after=6),  # its first words are lost
        first=ago(9),
    )

    count(engine)

    assert rows(engine)[GAME, ago(9)] == (2, 1, 0, 0)


@pytest.mark.integration
def test_a_later_night_counts_only_what_is_new(engine: Engine) -> None:
    store(engine, review(1, ago(4), "the update broke it"), review(2, ago(1), "fine"))
    count(engine)
    with engine.begin() as connection:
        connection.execute(insert(tables.steam_review), [review(3, ago(1), "bad patch")])
        connection.execute(
            text("UPDATE ops.ingest_state SET covered_to = :to"),
            {"to": datetime.combine(TODAY + timedelta(days=2), time(3))},
        )

    outcome = count(engine, today=TODAY + timedelta(days=2), run_id=8)

    # Two and one days ago again, and the two days since; the settled ones stay.
    assert outcome == MentionsOutcome(days=4, reviews=2, remaining=0)
    assert rows(engine)[GAME, ago(1)] == (2, 1, 0, 0)
    assert rows(engine)[GAME, ago(4)] == (1, 1, 0, 0)


@pytest.mark.integration
def test_the_budget_leaves_the_oldest_days_for_the_next_night(engine: Engine) -> None:
    first = ago(3 * BLOCK_DAYS)
    store(engine, review(1, first, "patch"), review(2, ago(1), "patch"), first=first)

    outcome = count(engine, budget_s=1.5, step=1.0)

    assert (outcome.days, outcome.remaining) == (BLOCK_DAYS, 2 * BLOCK_DAYS)
    assert min(rows(engine))[1] == ago(BLOCK_DAYS)
    assert count(engine).remaining == 0
