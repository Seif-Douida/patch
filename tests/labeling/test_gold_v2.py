"""Topics v2's test set: which reviews, in which group, and what each one weighs."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from patchpulse.labeling import gold_v2
from patchpulse.labeling.gold_v2 import (
    NEITHER,
    RARE,
    Sizes,
    choose_audit,
    draw_test_set,
    group_of,
    pick_from_scan,
    weigh,
    word_group,
)
from patchpulse.models.snapshot import Snapshot

SMALL = Sizes(
    per_game=6,
    frame={"english": 1200, "french": 600},
    words={"access_drm": 10, "online_servers": 10, "mods": 10, "community": 10},
    scan=300,
    teacher_picks=5,
)
OLD_GAMES, NEW_GAMES = (1, 2), (3,)


def review_text(i: int) -> str:
    """One review in ten uses a rare topic's word; the others name none."""
    words = {0: "needs a psn account", 10: "servers down", 20: "love the mods", 30: "toxic"}
    return words.get(i % 40, "a lovely game")


def snapshot() -> Snapshot:
    rows = [
        {
            "review_id": i,
            "appid": 1 + i % 3,
            "language": ("english", "english", "french", "german")[i // 3 % 4],
            "voted_up": i % 2 == 0,
            "text": review_text(i // 12),
        }
        for i in range(1, 12001)
    ]
    games = pd.DataFrame({"appid": [1, 2, 3], "name": ["A", "B", "C"]})
    return Snapshot(reviews=pd.DataFrame(rows), games=games, patches=pd.DataFrame())


def gold() -> pd.DataFrame:
    reviews = snapshot().reviews
    old = reviews[reviews["appid"].isin(OLD_GAMES) & reviews["language"].ne("german")]
    return old.groupby("appid").head(6)[["review_id", "appid", "language"]].assign(split="test")


def test_a_review_belongs_to_the_rarest_topic_its_words_name() -> None:
    assert word_group("The mods need a PSN account") == "words:access_drm"
    assert word_group("Great community, awful servers") == "words:online_servers"
    assert word_group("A lovely game") is None
    assert RARE == ("access_drm", "online_servers", "mods", "community")


def test_a_review_without_the_words_goes_by_the_teacher() -> None:
    assert group_of("A lovely game", frozenset({"community", "mods"})) == "teacher:mods"
    assert group_of("A lovely game", frozenset({"content"})) == NEITHER
    assert group_of("Love the mods", frozenset({"access_drm"})) == "words:mods"


def test_the_draw_covers_new_games_words_and_the_scan_without_overlap() -> None:
    excluded = set(range(1000, 2000))

    drawn = draw_test_set(snapshot(), gold(), exclude_ids=excluded, seed=1, sizes=SMALL)

    parts = [drawn.ordinary, drawn.words, drawn.scan]
    ids = [i for part in parts for i in part]
    assert len(ids) == len(set(ids)) == 6 + 40 + 300
    assert not set(ids) & (excluded | set(gold()["review_id"]))
    reviews = snapshot().reviews.set_index("review_id")
    ordinary = reviews.loc[list(drawn.ordinary)]
    assert set(ordinary["appid"]) == set(NEW_GAMES)  # the old games have their gold reviews
    assert Counter(ordinary["language"]) == {"english": 4, "french": 2}
    assert set(reviews.loc[ids, "language"]) == {"english", "french"}
    groups = Counter(word_group(text) for text in reviews.loc[list(drawn.words), "text"])
    assert groups == {f"words:{code}": 10 for code in RARE}
    assert {word_group(text) for text in reviews.loc[list(drawn.scan), "text"]} == {None}


def test_the_frame_counts_every_group_once_and_a_seed_repeats_the_draw() -> None:
    first = draw_test_set(snapshot(), gold(), exclude_ids=(), seed=7, sizes=SMALL)
    again = draw_test_set(snapshot(), gold(), exclude_ids=(), seed=7, sizes=SMALL)

    assert first == again
    assert sum(first.frame.values()) == 1800
    assert set(first.frame) == {None, *(f"words:{code}" for code in RARE)}
    assert first.frame[None] == pytest.approx(1800 * 0.9, rel=0.05)


def test_too_few_reviews_with_a_topics_words_is_an_error() -> None:
    greedy = Sizes(SMALL.per_game, SMALL.frame, {**SMALL.words, "mods": 5000}, 300, 5)

    with pytest.raises(ValueError, match="mods"):
        draw_test_set(snapshot(), gold(), exclude_ids=(), seed=1, sizes=greedy)


def test_the_scan_gives_up_to_a_few_reviews_per_topic() -> None:
    scan = {i: frozenset({"mods"}) if i <= 9 else frozenset[str]() for i in range(1, 101)}
    scan |= {50: frozenset({"community", "content"}), 51: frozenset({"content"})}

    picked = pick_from_scan(scan, seed=3, per_topic=5)

    assert len(picked) == 6
    assert set(picked) - {50} <= set(range(1, 10))
    assert picked == pick_from_scan(scan, seed=3, per_topic=5)


def test_weights_bring_each_group_back_to_its_share() -> None:
    # Of 1,000 frame reviews 100 use mod words; of 90 scanned ones, 9 are the teacher's community.
    frame: dict[str | None, int] = {None: 900, "words:mods": 100}
    scan = {i: frozenset({"community"}) if i < 9 else frozenset[str]() for i in range(90)}
    ordinary = {
        **{f"o{n}": NEITHER for n in range(8)},
        "o8": "words:mods",
        "o9": "teacher:community",
    }
    extra = {
        **{f"w{n}": "words:mods" for n in range(19)},
        **{f"t{n}": "teacher:community" for n in range(4)},
    }

    weights = weigh(ordinary, extra, frame=frame, scan=scan)

    total = sum(weights.values())
    assert total == pytest.approx(len(ordinary) + len(extra))
    share = {
        group: sum(weights[i] for i, g in {**ordinary, **extra}.items() if g == group) / total
        for group in (NEITHER, "words:mods", "teacher:community")
    }
    words = 101 / 1010  # the ordinary reviews are a random draw too, so they count in the shares
    community = 10 / 99
    assert share["words:mods"] == pytest.approx(words)
    assert share["teacher:community"] == pytest.approx((1 - words) * community)
    assert share[NEITHER] == pytest.approx((1 - words) * (1 - community))
    assert len({round(weights[i], 9) for i in ("o8", "w0", "w18")}) == 1  # one weight per group


def test_weighted_counts_match_the_population_they_describe() -> None:
    """Oversampling a rare topic must not make it look common."""
    rng = np.random.default_rng(0)
    reviews = {i: "words:mods" if rng.random() < 0.03 else NEITHER for i in range(20_000)}
    ids = list(reviews)
    ordinary = {i: reviews[i] for i in ids[:700]}
    rest = ids[700:]
    frame: dict[str | None, int] = {
        None: sum(reviews[i] == NEITHER for i in rest),
        "words:mods": sum(reviews[i] == "words:mods" for i in rest),
    }
    extra = {i: "words:mods" for i in [i for i in rest if reviews[i] == "words:mods"][:100]}

    weights = weigh(ordinary, extra, frame=frame, scan={-1: frozenset()})

    estimate = sum(w for i, w in weights.items() if reviews[i] == "words:mods")
    truth = sum(g == "words:mods" for g in reviews.values()) / len(reviews)
    assert estimate / sum(weights.values()) == pytest.approx(truth, rel=1e-6)


def audit_pool() -> tuple[pd.DataFrame, dict[int, frozenset[str]]]:
    rows = [
        {
            "review_id": i,
            "language": "french" if i % 3 == 0 else "english",
            "source": "gold" if i <= 600 else "words",
        }
        for i in range(1, 1001)
    ]
    teacher = {
        i: frozenset({RARE[i % 4]}) if i > 600 or i % 50 == 0 else frozenset({"content"})
        for i in range(1, 1001)
    }
    return pd.DataFrame(rows), teacher


def test_the_audit_mixes_ordinary_reviews_and_every_rare_topic() -> None:
    sample, teacher = audit_pool()
    seen = set(range(1, 151))  # October's audit

    audit = choose_audit(sample, teacher, exclude_ids=seen, seed=5)

    assert len(audit) == len(set(audit)) == 150
    assert audit == sorted(audit)  # by id, so nothing tells him which group a review is from
    assert not set(audit) & seen
    language = sample.set_index("review_id")["language"]
    assert Counter(language.loc[audit]) == {"english": 100, "french": 50}
    for code in RARE:
        assert sum(code in teacher[i] for i in audit) >= 15


def test_english_fills_in_when_a_rare_topic_has_no_french_reviews() -> None:
    sample, teacher = audit_pool()
    french = set(sample.loc[sample["language"] == "french", "review_id"])
    teacher = {i: codes - {"access_drm"} if i in french else codes for i, codes in teacher.items()}

    audit = choose_audit(sample, teacher, exclude_ids=(), seed=5)

    assert len(audit) == 150
    assert sum("access_drm" in teacher[i] for i in audit) >= 15


def test_the_real_sizes_add_up_to_the_plan() -> None:
    sizes = gold_v2.SIZES

    assert sizes.per_game * 15 == 750
    assert sum(sizes.words.values()) == 400
    assert sum(sizes.frame.values()) == 60_000
    assert sizes.frame["english"] == 2 * sizes.frame["french"]
