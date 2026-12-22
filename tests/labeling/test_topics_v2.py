"""Topics v2: prompt d2, the scorer that keeps probabilities, the pilot and the Decision 2 test."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.labeling import topics_v2
from patchpulse.labeling.decision_labeller import decision_prompt_hash
from patchpulse.labeling.decision_scores import (
    REFUSALS_IN_A_ROW,
    ScoreStore,
    score_reviews,
)
from patchpulse.labeling.decisions import DecisionAnswer, DecisionError, DecisionUnavailableError
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.taxonomy import ASPECTS, format_aspects, parse_aspects
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_pilot import (
    MIN_POSITIVES,
    PASS_F1,
    compare_topics,
    decision_2_test,
    draw_pilot,
    halves_stay,
    pilot_batches,
    read_batch_labels,
    render_decision_2,
    render_pilot,
    tune_cutoff,
)
from patchpulse.labeling.topics_v2 import ASKED, join_topics, labels_at, prompt_d1, prompt_d2
from patchpulse.models.snapshot import Snapshot

SECRET = "SECRET-REVIEW-TEXT-9f2"


class FakeDecider:
    def __init__(self, fail: Mapping[str, Exception] | None = None, after: int | None = None):
        self.fail = dict(fail or {})
        self.after = after  # the daily quota: this many answers, then none
        self.texts: list[str] = []
        self.questions: dict[str, str] = {}

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        text = json.loads(input_text[input_text.rindex("{") :])["text"]
        if self.after is not None and len(self.texts) >= self.after:
            raise QuotaExhaustedError("used up")
        if text in self.fail:
            raise self.fail[text]
        self.texts.append(text)
        self.questions = dict(questions)
        return DecisionAnswer({key: 0.25 for key in questions}, input_tokens=900)


def reviews(*texts: str) -> list[ReviewIn]:
    return [ReviewIn(i, "Test Game", True, text) for i, text in enumerate(texts, start=1)]


@pytest.fixture
def store(tmp_path: Path) -> ScoreStore:
    return ScoreStore(tmp_path / "scores.sqlite")


# --- the prompt ---------------------------------------------------------------------------------


def test_d2_asks_one_question_per_topic_and_defines_each() -> None:
    prompt = prompt_d2()

    assert len(ASKED) == len(set(ASKED)) == 14  # 13 topics, gameplay in two halves
    assert list(prompt.questions) == list(ASKED)
    for code in ASKED:
        assert f"- `{code}`: " in prompt.text
        assert f"`{code}`" in prompt.questions[code]
    assert not {"platform_policy", "story_world", "gameplay_balance"} & set(ASKED)


def test_d2_input_ends_with_the_cleaned_review_as_json() -> None:
    text = prompt_d2().input_for(ReviewIn(1, "Test Game", False, "[b]bad[/b]  servers"))

    assert text.startswith(prompt_d2().text)
    assert json.loads(text[text.rindex("{") :]) == {
        "game": "Test Game",
        "thumbs": "down",
        "text": "bad servers",
    }


def test_d1_is_the_frozen_prompt() -> None:
    """The Decision 2 test asks both models exactly what the nightly asks Decision 1."""
    assert prompt_d1().digest == decision_prompt_hash()
    assert list(prompt_d1().questions) == list(ASPECTS)


# Pinned before the first request: a change to d2, its questions or the cleaning needs a new pilot.
D2_DIGEST = "3adaa84de816a0a953fb990c5da3e460a65debd383d79603c013e890eb70305b"


def test_d2_is_frozen() -> None:
    assert prompt_d2().digest == D2_DIGEST


def test_d2_ends_with_one_newline() -> None:
    raw = (Path(topics_v2.__file__).parent / "prompts" / "d2.md").read_bytes()
    assert raw.endswith(b"\n")
    assert not raw.endswith(b"\n\n")


def test_labels_at_a_cutoff() -> None:
    scores = {"mods": 0.4, "content": 0.39, "off_topic": 0.9}

    assert labels_at(scores, 0.4) == {"mods"}  # inclusive; off_topic gives way to a named topic
    assert labels_at(scores, 0.5) == {"off_topic"}
    assert labels_at(scores, 0.95) == frozenset()


def test_the_halves_join_into_one_topic() -> None:
    assert join_topics(frozenset({"balance_difficulty", "mods"})) == {"gameplay_balance", "mods"}
    assert join_topics(frozenset({"content"})) == {"content"}


def test_label_cells_can_use_another_topic_list() -> None:
    assert parse_aspects("mods|content", known=ASKED) == {"mods", "content"}
    assert format_aspects(frozenset({"mods", "content"}), known=ASKED) == "content|mods"
    with pytest.raises(ValueError, match="unknown aspect"):
        parse_aspects("mods")
    with pytest.raises(ValueError, match="unknown aspect"):
        parse_aspects("story_world", known=ASKED)


# --- the scorer ---------------------------------------------------------------------------------


def test_scores_are_kept_as_probabilities_and_never_asked_twice(store: ScoreStore) -> None:
    client = FakeDecider()

    first = score_reviews([client], store, reviews("a", "b"), prompt_d2(), model="m")
    again = score_reviews([client], store, reviews("a", "b", "c"), prompt_d2(), model="m")

    assert (first.scored, first.cached, first.remaining) == (2, 0, 0)
    assert (again.scored, again.cached, again.remaining) == (1, 2, 0)
    assert client.texts == ["a", "b", "c"]
    kept = store.get_many([1, 2, 3], model="m", digest=prompt_d2().digest)
    assert kept[3] == dict.fromkeys(ASKED, 0.25)
    assert store.get_many([1], model="other", digest=prompt_d2().digest) == {}
    assert store.get_many([1], model="m", digest="other") == {}


def test_the_keys_share_the_work(store: ScoreStore) -> None:
    """Each key's worker waits for the others, so all three must be asking at the same time."""
    barrier = threading.Barrier(3, timeout=10)

    class Together(FakeDecider):
        def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
            barrier.wait()
            return super().decide(input_text, questions)

    clients = [Together() for _ in range(3)]
    run = score_reviews(clients, store, reviews("a", "b", "c"), prompt_d2(), model="m")

    assert run.scored == 3
    assert [len(c.texts) for c in clients] == [1, 1, 1]


def test_a_spent_key_hands_its_review_to_the_others(store: ScoreStore) -> None:
    texts = [f"r{i}" for i in range(20)]

    run = score_reviews(
        [FakeDecider(after=0), FakeDecider()], store, reviews(*texts), prompt_d2(), model="m"
    )

    assert (run.scored, run.remaining) == (20, 0)
    assert run.stopped == {"key 1": "daily quota"}


@pytest.mark.parametrize(
    ("error", "why"),
    [
        (QuotaExhaustedError("x"), "daily quota"),
        (DecisionUnavailableError(503, "overloaded"), "Google unavailable"),
    ],
)
def test_when_every_key_stops_the_rest_waits(store: ScoreStore, error: Exception, why: str) -> None:
    run = score_reviews(
        [FakeDecider({"b": error})], store, reviews("a", "b", "c"), prompt_d2(), model="m"
    )

    assert (run.scored, run.remaining) == (1, 2)
    assert run.stopped == {"key 1": why}


def test_a_blocked_review_is_counted_never_guessed(
    store: ScoreStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    client = FakeDecider({SECRET: DecisionError(400, f"safety: {SECRET}", code="safety")})

    run = score_reviews([client], store, reviews("a", SECRET, "c"), prompt_d2(), model="m")

    assert (run.scored, run.remaining, run.refused) == (2, 1, {"safety": 1})
    assert SECRET not in caplog.text
    assert 2 not in store.get_many([1, 2, 3], model="m", digest=prompt_d2().digest)


def test_a_key_google_keeps_refusing_stops_early(store: ScoreStore) -> None:
    """An invalid key is a refusal for every review: it must not run through all of them."""
    texts = [f"r{i}" for i in range(50)]
    bad = FakeDecider({t: DecisionError(400, "API key not valid") for t in texts})

    run = score_reviews([bad], store, reviews(*texts), prompt_d2(), model="m")

    assert run.refused == {"http_400": REFUSALS_IN_A_ROW}
    assert run.stopped == {"key 1": f"{REFUSALS_IN_A_ROW} refusals in a row"}
    assert run.remaining == 50


# --- the pilot ----------------------------------------------------------------------------------


def snapshot() -> Snapshot:
    rows = []
    for i in range(1, 3001):
        text = f"review {i}"
        if i % 10 == 1:
            text = "needs a PSN account"
        elif i % 10 == 2:
            text = "the developers listen"
        elif i % 10 == 3:
            text = "great modding community"
        elif i % 10 == 4:
            text = "  "
        rows.append(
            {"review_id": i, "appid": i % 3, "language": "english", "voted_up": True, "text": text}
        )
    games = pd.DataFrame({"appid": [0, 1, 2], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


def test_the_pilot_is_mostly_random_with_some_rare_topics() -> None:
    sample = draw_pilot(snapshot(), exclude_ids=set(range(1, 501)), seed=1)

    assert len(sample) == sample["review_id"].nunique() == 500
    assert sample["group"].value_counts().to_dict() == {
        "random": 350,
        "access_drm": 50,
        "developer_trust": 50,
        "mods": 50,
    }
    assert sample["review_id"].min() > 500
    texts = snapshot().reviews.set_index("review_id")["text"]
    assert all(texts[i].strip() for i in sample["review_id"])
    picked = sample[sample["group"] == "access_drm"]["review_id"]
    assert all("PSN" in texts[i] for i in picked)
    per_game = sample[sample["group"] == "random"]["appid"].value_counts()
    assert per_game.max() - per_game.min() <= 1
    assert draw_pilot(snapshot(), exclude_ids=set(range(1, 501)), seed=1).equals(sample)


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("Denuvo again", "access_drm"),
        ("kernel anti-cheat, no thanks", "access_drm"),
        ("les développeurs écoutent", "developer_trust"),
        ("the devs abandoned it", "developer_trust"),
        ("Skyrim with mods", "mods"),
        ("workshop support please", "mods"),
        (
            "\u0441 \u043c\u043e\u0434\u0430\u043c\u0438 \u043b\u0443\u0447\u0448\u0435",
            "mods",
        ),  # Russian: better with mods
        ("\u043c\u043e\u0434\u0435\u043b\u044c", None),  # Russian: a model
        ("modern game with many modes", None),
        ("development of the plot", None),
    ],
)
def test_keywords_find_the_rare_topics(text: str, group: str | None) -> None:
    from patchpulse.labeling.topics_pilot import keyword_groups

    assert keyword_groups(text) == ({group} if group else set())


def test_batches_cover_the_pilot_once_and_mix_the_groups() -> None:
    sample = draw_pilot(snapshot(), exclude_ids=set(), seed=1)

    batches = pilot_batches(sample)

    assert [len(b) for b in batches] == [100] * 5
    assert sorted(i for b in batches for i in b) == sorted(sample["review_id"])
    group = sample.set_index("review_id")["group"]
    assert all(group.loc[b].nunique() == 4 for b in batches)


def write_labels(path: Path, rows: Sequence[tuple[int, str]]) -> Path:
    lines = ["id,aspects,reason", *(f"{i},{a},why" for i, a in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_batch_file_must_hold_exactly_its_reviews(tmp_path: Path) -> None:
    good = write_labels(tmp_path / "a.csv", [(1, "mods|content"), (2, "none")])
    assert read_batch_labels(good, [1, 2]) == {1: {"mods", "content"}, 2: frozenset()}

    with pytest.raises(ValueError, match="missing ids"):
        read_batch_labels(good, [1, 2, 3])
    with pytest.raises(ValueError, match="not in this batch"):
        read_batch_labels(good, [1])
    twice = write_labels(tmp_path / "b.csv", [(1, "none"), (1, "none")])
    with pytest.raises(ValueError, match="more than once"):
        read_batch_labels(twice, [1])
    old = write_labels(tmp_path / "c.csv", [(1, "story_world")])
    with pytest.raises(ValueError, match="review 1: unknown aspect"):
        read_batch_labels(old, [1])


def labelled(positives: int, *, wrong: int, code: str) -> tuple[dict, dict]:  # type: ignore[type-arg]
    """`positives` reviews with `code` for Claude; the model misses the first `wrong`."""
    claude = {i: frozenset({code}) if i < positives else frozenset() for i in range(100)}
    model = {i: frozenset({code}) if wrong <= i < positives else frozenset() for i in range(100)}
    return claude, model


def test_a_topic_passes_at_080_and_needs_enough_examples() -> None:
    assert (PASS_F1, MIN_POSITIVES) == (0.80, 15)
    claude, model = labelled(30, wrong=10, code="mods")  # F1 = 2*20/(2*20+10) = 0.80
    row = next(r for r in compare_topics(claude, model) if r.code == "mods")
    assert row.f1 == pytest.approx(0.80)
    assert row.passes is True

    claude, model = labelled(30, wrong=11, code="mods")
    assert next(r for r in compare_topics(claude, model) if r.code == "mods").passes is False

    claude, model = labelled(14, wrong=0, code="mods")
    row = next(r for r in compare_topics(claude, model) if r.code == "mods")
    assert (row.f1, row.passes) == (1.0, None)

    claude, model = labelled(40, wrong=35, code="mods")  # 40 against 5: a disagreement, not rare
    assert next(r for r in compare_topics(claude, model) if r.code == "mods").passes is False


def test_the_gameplay_split_needs_both_halves() -> None:
    def rows(balance: int, design: int) -> bool:
        a, b = labelled(30, wrong=balance, code="balance_difficulty")
        c, d = labelled(30, wrong=design, code="gameplay_design")
        claude = {i: a[i] | c[i] for i in a}
        model = {i: b[i] | d[i] for i in b}
        return halves_stay(compare_topics(claude, model))

    assert rows(0, 10) is True
    assert rows(0, 11) is False
    few, same = labelled(14, wrong=0, code="balance_difficulty")
    assert halves_stay(compare_topics(few, same)) is False  # too few to show it works


def test_the_pilot_report_holds_counts_only() -> None:
    claude, model = labelled(30, wrong=5, code="mods")

    text = render_pilot(compare_topics(claude, model), n=100, cutoff=0.4)

    assert "| mods | 30 | 25 | 0.91 | pass |" in text
    assert "gameplay_balance" in text  # the joined topic is shown beside its halves
    assert "stays one topic" in text


# --- the Decision 2 test ------------------------------------------------------------------------


def probabilities(gold: Mapping[int, frozenset[str]], yes: float) -> dict[int, dict[str, float]]:
    return {i: {c: yes if c in codes else 0.1 for c in ASPECTS} for i, codes in gold.items()}


def test_the_cutoff_is_tuned_on_topics_with_enough_examples() -> None:
    gold = {i: frozenset({"content"}) if i < 20 else frozenset() for i in range(60)}
    scores = probabilities(gold, 0.3)  # right at any cut-off above 0.1 and up to 0.3

    cutoff = tune_cutoff(gold, scores)

    assert 0.1 < cutoff <= 0.3
    assert cutoff == pytest.approx(0.3)  # among equals, the one nearest 0.5


def test_decision_2_is_judged_on_reviews_it_was_not_tuned_on() -> None:
    dev = {i: frozenset({"content"}) if i % 2 else frozenset() for i in range(60)}
    test = {i: frozenset({ASPECTS[i % 9]}) for i in range(100, 280)}

    better = decision_2_test(
        dev,
        test,
        new_dev=probabilities(dev, 0.3),
        new_test=probabilities(test, 0.3),
        old_test=probabilities(test, 0.9),
    )
    assert better.cutoff == pytest.approx(0.3)
    assert better.difference == pytest.approx(0.0)
    assert better.switch is True

    worse = decision_2_test(
        dev,
        test,
        new_dev=probabilities(dev, 0.9),
        new_test=probabilities(test, 0.2),  # misses everything at its cut-off
        old_test=probabilities(test, 0.9),
    )
    assert worse.high < 0
    assert worse.switch is False
    assert "**Stay**" in render_decision_2(worse)
    assert "**Switch**" in render_decision_2(better)


def test_a_review_google_blocked_counts_as_no_topic() -> None:
    dev = {i: frozenset({"content"}) if i % 2 else frozenset() for i in range(60)}
    test = {i: frozenset({"content"}) for i in range(100, 120)}
    scores = probabilities(test, 0.9)
    del scores[100]

    result = decision_2_test(
        dev,
        test,
        new_dev=probabilities(dev, 0.9),
        new_test=scores,
        old_test=probabilities(test, 0.9),
    )

    assert result.blocked == 1
    assert result.new_f1["content"] == pytest.approx(2 * 19 / (2 * 19 + 1))
