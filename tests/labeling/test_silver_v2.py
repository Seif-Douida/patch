"""Topics v2's training set: which reviews are drawn, and the run that waits for the quota."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.labeling.decision_scores import (
    KEEP_GOING_MAX_S,
    ScoreRun,
    ScoreStore,
    score_until_done,
)
from patchpulse.labeling.decisions import DecisionAnswer, DecisionError, DecisionUnavailableError
from patchpulse.labeling.gold_v2 import RARE, word_group
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.silver import HOLDOUT, TRAIN
from patchpulse.labeling.silver_v2 import RANDOM, Sizes, draw_training_set
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_v2 import prompt_d4
from patchpulse.models.snapshot import Snapshot

SMALL = Sizes(
    per_game=100, holdout_per_game=20, words=dict.fromkeys(RARE, 30), search_per_game=2000
)
WORDS = {0: "needs a psn account", 1: "servers down", 2: "love the mods", 3: "toxic", 4: "  "}


def snapshot() -> Snapshot:
    rows = [
        {
            "review_id": i,
            "appid": 1 + i % 3,
            "language": ("english", "schinese")[i // 3 % 2],
            "voted_up": True,
            "text": WORDS.get(i // 6 % 40, "a lovely game"),
        }
        for i in range(1, 9001)
    ]
    games = pd.DataFrame({"appid": [1, 2, 3], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


def draw(**changes: object) -> pd.DataFrame:
    options = {"exclude_ids": (), "seed": 1, "sizes": SMALL} | changes
    return draw_training_set(snapshot(), **options)  # type: ignore[arg-type]


def test_most_reviews_are_random_and_equal_per_game_with_a_holdout() -> None:
    sample = draw()
    random = sample[sample["source"] == RANDOM]

    assert list(sample.columns) == ["review_id", "appid", "language", "source", "split"]
    assert random["appid"].value_counts().to_dict() == {1: 100, 2: 100, 3: 100}
    held = sample[sample["split"] == HOLDOUT]
    assert held["appid"].value_counts().to_dict() == {1: 20, 2: 20, 3: 20}
    assert set(held["source"]) == {RANDOM}  # the holdout describes ordinary reviews
    assert set(sample["split"]) == {TRAIN, HOLDOUT}
    assert set(sample["language"]) == {"english", "schinese"}  # the site scores every language


def test_reviews_with_a_rare_topics_words_are_added() -> None:
    sample = draw()
    texts = snapshot().reviews.set_index("review_id")["text"]

    for code in RARE:
        added = sample[sample["source"] == f"words:{code}"]
        assert added["appid"].value_counts().to_dict() == {1: 10, 2: 10, 3: 10}
        assert {word_group(texts[i]) for i in added["review_id"]} == {f"words:{code}"}


def test_no_review_twice_none_excluded_none_empty() -> None:
    first = draw()
    excluded = set(first["review_id"])

    second = draw(exclude_ids=excluded)

    assert first["review_id"].is_unique
    assert not set(second["review_id"]) & excluded
    texts = snapshot().reviews.set_index("review_id")["text"]
    assert all(texts[i].strip() for i in first["review_id"])


def test_the_draw_is_seeded_and_mixed() -> None:
    sample = draw()

    pd.testing.assert_frame_equal(sample, draw())
    assert set(draw(seed=2)["review_id"]) != set(sample["review_id"])
    # A run that stops halfway has labelled a fair half, not the oldest reviews.
    half = sample.head(len(sample) // 2)
    assert (half["source"] == RANDOM).mean() == pytest.approx(300 / 420, abs=0.1)
    assert half["review_id"].mean() == pytest.approx(4500, rel=0.15)


def test_a_rare_topic_with_too_few_reviews_gives_what_it_has() -> None:
    sizes = Sizes(per_game=10, holdout_per_game=2, words={"mods": 5000}, search_per_game=2000)

    added = draw(sizes=sizes)["source"].value_counts()

    assert 100 < added["words:mods"] < 5000


# --- waiting for the quota ----------------------------------------------------------------------


class Clock:
    """A clock that only moves when the run waits."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 23, 5, 0, tzinfo=UTC)  # the quota resets at 08:00
        self.waits: list[timedelta] = []

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(timedelta(seconds=seconds))
        self.now += timedelta(seconds=seconds)


class Key:
    """A key with a daily quota, that Google can fail for a while or refuse for good."""

    def __init__(self, clock: Clock, *, quota: int = 100, down: int = 0, bad: bool = False):
        self.clock, self.quota, self.down, self.bad = clock, quota, down, bad
        self.used: dict[int, int] = {}
        self.asked = 0

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        day = (self.clock.now - timedelta(hours=8)).day
        if self.used.get(day, 0) >= self.quota:
            raise QuotaExhaustedError("used up")
        if self.down:
            self.down -= 1
            raise DecisionUnavailableError(503, "overloaded")
        self.asked += 1
        if self.bad:
            raise DecisionError(403, "refused", code="permission_denied")
        self.used[day] = self.used.get(day, 0) + 1
        return DecisionAnswer(dict.fromkeys(questions, 0.25), input_tokens=900)


@pytest.fixture
def store(tmp_path: Path) -> ScoreStore:
    return ScoreStore(tmp_path / "scores.sqlite")


def ask(
    store: ScoreStore,
    clock: Clock,
    *keys: Key,
    chunk: int = 1000,
    max_s: float = KEEP_GOING_MAX_S,
) -> ScoreRun:
    wanted = [ReviewIn(i, "Test Game", True, f"review {i}") for i in range(1, 21)]
    return score_until_done(
        keys,
        store,
        wanted,
        prompt_d4(),
        model="m",
        chunk=chunk,
        max_s=max_s,
        clock=clock,
        sleep=clock.sleep,
    )


def test_a_spent_quota_waits_for_the_reset_and_goes_on(store: ScoreStore) -> None:
    clock = Clock()

    run = ask(store, clock, Key(clock, quota=5), Key(clock, quota=8))

    assert (run.scored, run.remaining) == (20, 0)
    assert len(clock.waits) == 1
    assert timedelta(hours=3) < clock.waits[0] < timedelta(hours=3, minutes=15)


def test_a_key_that_ran_out_first_comes_back_after_the_reset(store: ScoreStore) -> None:
    clock = Clock()
    first = Key(clock, quota=2)

    ask(store, clock, first, Key(clock, quota=8), chunk=5)

    assert first.asked > 2


def test_an_outage_pauses_for_minutes(store: ScoreStore) -> None:
    clock = Clock()

    run = ask(store, clock, Key(clock, down=2))

    assert (run.scored, run.remaining) == (20, 0)
    assert clock.waits == [timedelta(minutes=15)] * 2


def test_a_key_google_refuses_is_not_retried_all_night(store: ScoreStore) -> None:
    clock = Clock()

    run = ask(store, clock, Key(clock, bad=True))

    assert (run.scored, run.remaining, clock.waits) == (0, 20, [])


def test_a_refused_key_leaves_the_others_waiting_for_their_quota(store: ScoreStore) -> None:
    clock = Clock()

    run = ask(store, clock, Key(clock, bad=True), Key(clock, quota=10), chunk=20)

    assert len(clock.waits) == 1  # the reset, not one outage pause after another
    assert (run.scored, run.remaining) == (20, 0)


def test_it_gives_up_in_the_end(store: ScoreStore) -> None:
    clock = Clock()

    run = ask(store, clock, Key(clock, down=10_000), max_s=3600)

    assert run.remaining == 20
    assert sum(clock.waits, timedelta()) <= timedelta(hours=1)
