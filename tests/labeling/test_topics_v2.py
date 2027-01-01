"""Topics v2: prompt d2, the scorer that keeps probabilities, the pilot and the Decision 2 test."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
import pytest

from patchpulse.labeling import decision_scores, topics_v2
from patchpulse.labeling.decision_labeller import decision_prompt_hash
from patchpulse.labeling.decision_scores import (
    REFUSALS_IN_A_ROW,
    ScoreStore,
    score_reviews,
)
from patchpulse.labeling.decisions import DecisionAnswer, DecisionError, DecisionUnavailableError
from patchpulse.labeling.limits import QuotaExhaustedError
from patchpulse.labeling.taxonomy import ASPECT_NAMES, V1_ASPECTS, format_aspects, parse_aspects
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_pilot import (
    MIN_POSITIVES,
    PASS_F1,
    RETRIED,
    THIRD_CUTOFF,
    compare_topics,
    decision_2_test,
    draw_pilot,
    draw_second,
    draw_third,
    halves_stay,
    maybe_mentions,
    mentions,
    no_topic_row,
    pilot_batches,
    read_batch_labels,
    render_decision_2,
    render_pilot,
    render_second,
    render_third,
    tune_cutoff,
    tune_one_cutoff,
    tune_topics_cutoff,
    with_new_labels,
)
from patchpulse.labeling.topics_v2 import (
    PILOT_ASKED,
    TOPICS,
    DecisionPrompt,
    labels_at,
    prompt_d1,
    prompt_d2,
    prompt_d3,
    prompt_d4,
    teacher_labels,
)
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


@pytest.mark.parametrize(
    ("prompt", "topics"),
    [(prompt_d2(), PILOT_ASKED), (prompt_d3(), TOPICS), (prompt_d4(), TOPICS)],
    ids=["d2", "d3", "d4"],
)
def test_a_prompt_asks_one_question_per_topic_and_defines_each(
    prompt: DecisionPrompt, topics: tuple[str, ...]
) -> None:
    assert list(prompt.questions) == list(topics)
    for code in topics:
        assert f"- `{code}`: " in prompt.text
        assert f"`{code}`" in prompt.questions[code]
    assert not {"platform_policy", "story_world", "gameplay_balance"} & set(topics)


def test_the_new_list_drops_off_topic_for_community_and_enjoyment() -> None:
    assert len(TOPICS) == len(set(TOPICS)) == 15
    assert set(PILOT_ASKED) - set(TOPICS) == {"off_topic"}
    assert set(TOPICS) - set(PILOT_ASKED) == {"community", "enjoyment"}
    assert "off_topic" not in prompt_d3().text


def test_d2_input_ends_with_the_cleaned_review_as_json() -> None:
    text = prompt_d2().input_for(ReviewIn(1, "Test Game", False, "[b]bad[/b]  servers"))

    assert text.startswith(prompt_d2().text)
    assert json.loads(text[text.rindex("{") :]) == {
        "game": "Test Game",
        "thumbs": "down",
        "text": "bad servers",
    }


def test_d4_only_changes_the_two_topics_that_failed() -> None:
    def definitions(prompt: DecisionPrompt) -> dict[str, str]:
        return {
            c: line for c in TOPICS for line in prompt.text.splitlines() if f"- `{c}`: " in line
        }

    old, new = definitions(prompt_d3()), definitions(prompt_d4())

    assert {code for code in TOPICS if old[code] != new[code]} == set(RETRIED)
    assert dict(prompt_d3().questions) == dict(prompt_d4().questions)


def test_d1_is_the_frozen_prompt() -> None:
    """The Decision 2 test asks both models exactly what the nightly asks Decision 1."""
    assert prompt_d1().digest == decision_prompt_hash()
    assert list(prompt_d1().questions) == list(V1_ASPECTS)


# Pinned before the first request: a change to d2, its questions or the cleaning needs a new pilot.
D2_DIGEST = "3adaa84de816a0a953fb990c5da3e460a65debd383d79603c013e890eb70305b"
D3_DIGEST = "7289bcda3f79f2d4d8ba189542c2cb0ca5a2a979bc096b8bfe2e13baa8fbd3a2"
D4_DIGEST = "61de439bc338ff6f7d75b4790d9357af0a2dfbb45e9257b20db52bf5a3d9d6b2"


def test_the_prompts_are_frozen() -> None:
    assert prompt_d2().digest == D2_DIGEST
    assert prompt_d3().digest == D3_DIGEST
    assert prompt_d4().digest == D4_DIGEST


@pytest.mark.parametrize("name", ["d2", "d3", "d4"])
def test_a_prompt_ends_with_one_newline(name: str) -> None:
    raw = (Path(topics_v2.__file__).parent / "prompts" / f"{name}.md").read_bytes()
    assert raw.endswith(b"\n")
    assert not raw.endswith(b"\n\n")


def test_labels_at_a_cutoff() -> None:
    scores = {"mods": 0.4, "content": 0.39, "off_topic": 0.9}

    assert labels_at(scores, 0.4) == {"mods"}  # inclusive; off_topic gives way to a named topic
    assert labels_at(scores, 0.5) == {"off_topic"}
    assert labels_at(scores, 0.95) == frozenset()


def test_a_topic_can_have_its_own_cutoff() -> None:
    scores = {"mods": 0.4, "content": 0.4, "enjoyment": 0.7}

    assert labels_at(scores, 0.4, own={"enjoyment": 0.75, "mods": 0.3}) == {"mods", "content"}
    assert labels_at(scores, 0.5, own={"mods": 0.4}) == {"mods", "enjoyment"}


def test_label_cells_can_use_another_topic_list() -> None:
    assert parse_aspects("mods|content", known=PILOT_ASKED) == {"mods", "content"}
    assert format_aspects(frozenset({"mods", "content"}), known=PILOT_ASKED) == "content|mods"
    with pytest.raises(ValueError, match="unknown aspect"):
        parse_aspects("mods", known=V1_ASPECTS)
    with pytest.raises(ValueError, match="unknown aspect"):
        parse_aspects("story_world", known=PILOT_ASKED)


# --- the scorer ---------------------------------------------------------------------------------


def test_scores_are_kept_as_probabilities_and_never_asked_twice(store: ScoreStore) -> None:
    client = FakeDecider()

    first = score_reviews([client], store, reviews("a", "b"), prompt_d2(), model="m")
    again = score_reviews([client], store, reviews("a", "b", "c"), prompt_d2(), model="m")

    assert (first.scored, first.cached, first.remaining) == (2, 0, 0)
    assert (again.scored, again.cached, again.remaining) == (1, 2, 0)
    assert client.texts == ["a", "b", "c"]
    kept = store.get_many([1, 2, 3], model="m", digest=prompt_d2().digest)
    assert kept[3] == dict.fromkeys(PILOT_ASKED, 0.25)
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


def test_a_run_ends_when_its_time_is_up(store: ScoreStore) -> None:
    client = FakeDecider()

    run = score_reviews(
        [client],
        store,
        reviews("a", "b", "c"),
        prompt_d2(),
        model="m",
        stop=lambda: len(client.texts) == 2,
    )

    assert (run.scored, run.remaining) == (2, 1)
    assert run.stopped == {"key 1": "out of time"}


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


class Several:
    """Reads the reviews of a request; `blocked` texts make Google refuse the whole request."""

    def __init__(self, blocked: str | None = None, code: str = "safety") -> None:
        self.blocked, self.code = blocked, code
        self.asked: list[list[str]] = []
        self.questions: dict[str, str] = {}

    def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
        lines = [json.loads(line) for line in input_text.splitlines() if line.startswith("{")]
        texts = {f"r{line['review']}": line["text"] for line in lines}
        self.asked.append(list(texts.values()))
        self.questions = dict(questions)
        if self.blocked in texts.values():
            raise DecisionError(400, "refused", code=self.code)
        # What each answer is worth says which review it is about.
        return DecisionAnswer({k: int(texts[k.split("_")[0]]) / 100 for k in questions}, 10)


def several(together: int = 5) -> DecisionPrompt:
    questions = {"p1": 'Does the review make this complaint: "Fix the review page."', "p2": "?"}
    return DecisionPrompt("count", "Rules.\n", questions, "digest", together)


def test_several_reviews_share_a_request_and_keep_their_own_answers(store: ScoreStore) -> None:
    client = Several()

    run = score_reviews([client], store, reviews(*map(str, range(1, 13))), several(), model="m")

    assert (run.scored, run.remaining) == (12, 0)
    assert [len(texts) for texts in client.asked] == [5, 5, 2]
    kept = store.get_many(range(1, 13), model="m", digest="digest")
    assert kept == {n: {"p1": n / 100, "p2": n / 100} for n in range(1, 13)}
    # The question names its review; the complaint's own words stay as they are.
    assert client.questions["r2_p1"] == (
        'Does review 2 make this complaint: "Fix the review page."'
    )


def test_a_refused_request_is_asked_again_one_review_at_a_time(store: ScoreStore) -> None:
    client = Several(blocked="3")

    run = score_reviews([client], store, reviews(*map(str, range(1, 11))), several(), model="m")

    assert (run.scored, run.remaining, run.refused) == (9, 1, {"safety": 1})
    assert client.asked[1:6] == [["1"], ["2"], ["3"], ["4"], ["5"]]
    assert 3 not in store.get_many(range(1, 11), model="m", digest="digest")


def test_a_key_that_only_refuses_stops_with_several_reviews_too(store: ScoreStore) -> None:
    class Refuses(Several):
        def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
            self.asked.append([])
            raise DecisionError(400, "API key not valid")

    client = Refuses()
    run = score_reviews([client], store, reviews(*map(str, range(1, 51))), several(), model="m")

    assert run.stopped == {"key 1": f"{REFUSALS_IN_A_ROW} refusals in a row"}
    assert (run.scored, run.remaining, len(client.asked)) == (0, 50, 1 + REFUSALS_IN_A_ROW)


def test_a_spent_key_hands_all_its_reviews_back(store: ScoreStore) -> None:
    spent = FakeDecider(after=0)

    run = score_reviews(
        [spent, Several()], store, reviews(*map(str, range(1, 11))), several(), model="m"
    )

    assert (run.scored, run.remaining) == (10, 0)


def test_ctrl_c_stops_every_key_after_its_request(
    store: ScoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()

    class Slow(FakeDecider):
        def decide(self, input_text: str, questions: Mapping[str, str]) -> DecisionAnswer:
            started.set()
            time.sleep(0.02)
            return super().decide(input_text, questions)

    def pressed(futures: object, timeout: float) -> object:
        assert started.wait(10)
        raise KeyboardInterrupt

    monkeypatch.setattr(decision_scores, "wait", pressed)
    clients = [Slow(), Slow()]

    with pytest.raises(KeyboardInterrupt):
        score_reviews(
            clients, store, reviews(*(f"r{i}" for i in range(500))), prompt_d2(), model="m"
        )

    asked = sum(len(client.texts) for client in clients)
    assert asked < 50  # not all 500
    kept = store.get_many(range(1, 501), model="m", digest=prompt_d2().digest)
    assert len(kept) == asked  # what was answered is stored


def test_the_teachers_rule_has_its_own_cutoffs_for_two_topics() -> None:
    scores = {"enjoyment": 0.15, "community": 0.19, "content": 0.44, "mods": 0.45}

    assert teacher_labels(scores) == {"enjoyment", "mods"}
    assert set(ASPECT_NAMES) == set(TOPICS)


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
    assert read_batch_labels(good, [1, 2], known=TOPICS) == {1: {"mods", "content"}, 2: frozenset()}

    with pytest.raises(ValueError, match="missing ids"):
        read_batch_labels(good, [1, 2, 3], known=TOPICS)
    with pytest.raises(ValueError, match="not in this batch"):
        read_batch_labels(good, [1], known=TOPICS)
    twice = write_labels(tmp_path / "b.csv", [(1, "none"), (1, "none")])
    with pytest.raises(ValueError, match="more than once"):
        read_batch_labels(twice, [1], known=TOPICS)
    old = write_labels(tmp_path / "c.csv", [(1, "story_world")])
    with pytest.raises(ValueError, match="review 1: unknown aspect"):
        read_batch_labels(old, [1], known=TOPICS)
    gone = write_labels(tmp_path / "d.csv", [(1, "off_topic")])
    with pytest.raises(ValueError, match="review 1: unknown aspect"):
        read_batch_labels(gone, [1], known=TOPICS)
    assert read_batch_labels(gone, [1], known=PILOT_ASKED) == {1: {"off_topic"}}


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


# --- the second round ---------------------------------------------------------------------------


def second_snapshot() -> Snapshot:
    texts = {1: "the servers are down again", 2: "best community around", 3: "short", 4: "  "}
    rows = [
        {"review_id": i, "appid": i % 3, "language": "english", "text": texts.get(i % 5, "plain")}
        for i in range(1, 3001)
    ]
    games = pd.DataFrame({"appid": [0, 1, 2], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


def test_the_second_round_draws_new_reviews_with_the_right_words() -> None:
    sample = draw_second(second_snapshot(), exclude_ids=set(range(1, 501)), seed=1)

    groups = sample["group"].value_counts().to_dict()
    assert groups == {"online_servers": 100, "community": 100, "random": 100}
    assert sample["review_id"].nunique() == 300
    assert sample["review_id"].min() > 500
    texts = second_snapshot().reviews.set_index("review_id")["text"]
    of = {name: [texts[i] for i in rows["review_id"]] for name, rows in sample.groupby("group")}
    assert all("servers" in text for text in of["online_servers"])
    assert all("community" in text for text in of["community"])
    assert all(text.strip() for text in of["random"])
    per_game = sample["appid"].value_counts()
    assert per_game.max() - per_game.min() <= 3
    assert draw_second(second_snapshot(), exclude_ids=set(range(1, 501)), seed=1).equals(sample)


@pytest.mark.parametrize(
    ("group", "text", "found"),
    [
        ("online_servers", "Servers down", True),
        ("online_servers", "full of cheaters", True),
        ("online_servers", "ALWAYS ONLINE", True),
        ("online_servers", "\u0441\u0435\u0440\u0432\u0435\u0440\u0430", True),  # Russian: servers
        ("online_servers", "\u0421\u0415\u0420\u0412\u0415\u0420\u0410", True),  # in capitals
        ("online_servers", "observers and shopping", False),
        ("community", "Best COMMUNITY ever", True),
        ("community", "toxic lobby", True),
        ("community", "great in co-op", True),
        (
            "community",
            "\u0441 \u0434\u0440\u0443\u0437\u044c\u044f\u043c\u0438",
            True,
        ),  # with friends
        ("community", "a friendly cooperative", False),
    ],
)
def test_word_groups(group: str, text: str, found: bool) -> None:
    assert mentions(group, text) is found
    if found:  # the quick first pass must let it through
        assert maybe_mentions(group, pd.Series([text], dtype="str")).all()


def test_the_second_cutoff_uses_the_topics_both_prompts_share() -> None:
    claude: dict[int, frozenset[str]] = {i: frozenset() for i in range(100)}
    claude |= {i: frozenset({"mods"}) for i in range(20)}
    claude |= {i: frozenset({"online_servers"}) for i in range(20, 25)}  # too few to count
    claude |= {i: frozenset({"off_topic"}) for i in range(30, 60)}  # not asked any more
    scores = {
        i: {
            "mods": 0.35 if i < 20 else 0.3 if i > 90 else 0.0,
            "online_servers": 0.9 if i > 90 else 0.0,
            "enjoyment": 0.9 if i > 60 else 0.0,  # the pilot has no labels for it
        }
        for i in range(100)
    }

    assert tune_topics_cutoff(claude, scores) == pytest.approx(0.35)
    sure = {i: {"mods": 1.0 if i < 20 else 0.0} for i in range(100)}
    assert tune_topics_cutoff(claude, sure) == pytest.approx(0.5)  # among equals, nearest 0.5


def test_agreement_on_reviews_with_no_topic() -> None:
    claude, model = labelled(60, wrong=10, code="mods")

    row = no_topic_row(claude, model)

    assert (row.claude, row.model) == (40, 50)
    assert row.f1 == pytest.approx(2 * 40 / 90)


def test_the_second_report_judges_three_topics_on_the_new_reviews() -> None:
    old_claude, old_model = labelled(30, wrong=0, code="mods")
    claude, model = labelled(30, wrong=20, code="online_servers")

    text = render_second(
        compare_topics(old_claude, old_model, TOPICS),
        compare_topics(claude, model, TOPICS),
        no_topic_row(claude, model),
        pilot_reviews=100,
        new_reviews=100,
        cutoff=0.4,
    )

    assert "| mods | 30 | 30 | 1.00 | pass |" in text
    assert "| online_servers | 30 | 10 | 0.50 | **fail** |" in text
    assert "| community | 0 | 0 | 0.00 | too rare to judge |" in text
    for code in TOPICS:
        assert text.count(f"| {code} |") == 1
    assert "| off_topic |" not in text
    assert "reviews: 0.4." in text
    assert "no topic: Claude 70, Decision 2 90" in text


# --- the third round ----------------------------------------------------------------------------


def test_the_third_round_draws_community_words_and_random_reviews() -> None:
    sample = draw_third(second_snapshot(), exclude_ids=set(range(1, 501)), seed=1)

    assert sample["group"].value_counts().to_dict() == {"community": 100, "random": 100}
    assert sample["review_id"].nunique() == 200
    assert sample["review_id"].min() > 500
    texts = second_snapshot().reviews.set_index("review_id")["text"]
    words = sample.loc[sample["group"] == "community", "review_id"]
    assert all("community" in texts[i] for i in words)
    assert draw_third(second_snapshot(), exclude_ids=set(range(1, 501)), seed=1).equals(sample)


def test_new_labels_replace_only_the_two_topics() -> None:
    old = {1: frozenset({"mods", "enjoyment"}), 2: frozenset({"community"}), 3: frozenset({"mods"})}
    again = {1: frozenset({"community"}), 2: frozenset[str](), 3: frozenset({"enjoyment"})}

    assert with_new_labels(old, again) == {
        1: {"mods", "community"},
        2: frozenset(),
        3: {"mods", "enjoyment"},
    }
    with pytest.raises(ValueError, match="same reviews"):
        with_new_labels(old, {1: frozenset()})


def test_one_topics_cutoff_ignores_a_lucky_peak() -> None:
    """One cut-off that scores best by chance loses to a stretch that scores well."""
    yes = frozenset({"community"})
    claude = {i: yes if i < 20 else frozenset[str]() for i in range(60)}
    scores = {i: {"community": 0.72 if i < 18 else 0.17 if i < 20 else 0.0} for i in range(60)}
    scores |= {i: {"community": 0.12} for i in range(20, 60)}
    # At 0.15 all is right, at 0.10 all is wrong; from 0.20 to 0.70 only two are missed.

    assert tune_one_cutoff("community", claude, scores) == pytest.approx(0.5)


def test_one_topics_cutoff_needs_examples() -> None:
    with pytest.raises(ValueError, match="community"):
        tune_one_cutoff("community", {1: frozenset({"community"})}, {1: {"community": 0.9}})


def third(
    claude: dict[int, frozenset[str]],
    model: dict[int, frozenset[str]],
    old: dict[int, frozenset[str]] | None = None,
) -> str:
    return render_third(
        tuning=(claude, old or model, model),
        new=(claude, model),
        cutoffs={"enjoyment": 0.35, "community": 0.6},
    )


def both(size: int, wrong: int) -> tuple[dict[int, frozenset[str]], dict[int, frozenset[str]]]:
    """100 reviews: `size` with both retried topics, of which the model misses `wrong`."""
    yes, none = frozenset(RETRIED), frozenset[str]()
    claude = {i: yes if i < size else none for i in range(100)}
    return claude, {i: yes if wrong <= i < size else none for i in range(100)}


def test_the_third_report_keeps_the_topics_that_pass() -> None:
    text = third(*both(30, wrong=5))

    assert "| enjoyment | 0.35 | 30 | 25 | 0.91 | pass |" in text
    assert "| community | 0.6 | 30 | 25 | 0.91 | pass |" in text
    assert "All 15 topics stay." in text
    assert f"yes at {THIRD_CUTOFF}" in text
    assert "no topic: Claude 70, Decision 2 75" in text


def test_the_third_report_drops_a_topic_that_fails_again() -> None:
    claude, model = both(30, wrong=5)
    model = {i: codes - {"community"} if i < 20 else codes for i, codes in model.items()}

    text = third(claude, model)

    assert "| community | 0.6 | 30 | 10 | 0.50 | **fail** |" in text
    assert "Dropped: `community`. 14 topics stay." in text


def test_a_topic_too_rare_to_judge_is_not_kept() -> None:
    text = third(*both(10, wrong=0))

    assert "Dropped: `enjoyment`, `community`. 13 topics stay." in text


def test_the_third_report_warns_when_the_new_prompt_hurts_the_others() -> None:
    claude, model = labelled(40, wrong=10, code="mods")

    better = labelled(40, wrong=9, code="mods")[1]  # 0.02 or less is noise
    assert "The other 13 topics hold" in third(claude, model, old=better)
    text = third(claude, model, old=claude)
    assert "**The other 13 topics got worse**" in text
    assert "0.86 with d4, 1.00 with d3" in text


# --- the Decision 2 test ------------------------------------------------------------------------


def probabilities(gold: Mapping[int, frozenset[str]], yes: float) -> dict[int, dict[str, float]]:
    return {i: {c: yes if c in codes else 0.1 for c in V1_ASPECTS} for i, codes in gold.items()}


def test_the_cutoff_is_tuned_on_topics_with_enough_examples() -> None:
    gold = {i: frozenset({"content"}) if i < 20 else frozenset() for i in range(60)}
    scores = probabilities(gold, 0.3)  # right at any cut-off above 0.1 and up to 0.3

    cutoff = tune_cutoff(gold, scores)

    assert 0.1 < cutoff <= 0.3
    assert cutoff == pytest.approx(0.3)  # among equals, the one nearest 0.5


def test_decision_2_is_judged_on_reviews_it_was_not_tuned_on() -> None:
    dev = {i: frozenset({"content"}) if i % 2 else frozenset() for i in range(60)}
    test = {i: frozenset({V1_ASPECTS[i % 9]}) for i in range(100, 280)}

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
