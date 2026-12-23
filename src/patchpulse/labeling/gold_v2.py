"""Topics v2's test set. Every rule here was fixed before a review was drawn (22 Dec 2026).

It describes ordinary English and French reviews (the two languages Seif can audit), with the same
number from each game and two English for one French, like October's gold set. Four topics are too
rare to judge there (`RARE`), so more of their reviews are added and weighted back down:

- **Ordinary:** October's 600 gold reviews, relabelled, and as many per game for the new games.
- **Frame:** 60,000 random reviews in the same mix. Each is in one group: the first rare topic whose
  words it uses, or none.
- **Words:** some reviews from each of those groups.
- **Teacher:** 6,000 of the frame's other reviews are scored by Decision 2. Those it gives a rare
  topic form a second kind of group, and up to 40 of each are taken. Without them the test would
  only hold reviews that name the topic outright, which are the easy ones.
- **Neither:** everything else; the ordinary reviews cover it.

A review weighs its group's share of all reviews, divided by the group's reviews in the test set.
Within a group every review was equally likely to be drawn, so a weighted score estimates the score
on ordinary reviews. The ordinary reviews are a random draw as well, so they count in the shares.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from patchpulse.labeling.agreement import (
    ASPECT_PASS,
    MACRO_PASS,
    MIN_POSITIVES,
    AgreementReport,
)
from patchpulse.labeling.gold import EN, FR, _equal_allocation
from patchpulse.labeling.topics_pilot import KEYWORDS, WORDS
from patchpulse.labeling.topics_v2 import TOPIC_NAMES, TOPICS
from patchpulse.models.metrics import stratified_bootstrap_ci, weighted_f1
from patchpulse.models.snapshot import Snapshot

# The rarest words first: a review with several goes to the first.
RARE: tuple[str, ...] = ("access_drm", "online_servers", "mods", "community")
RARE_WORDS = {code: (KEYWORDS | WORDS)[code] for code in RARE}
NEITHER = "neither"
REPORT_SEED = 20261226
REPORT_SAMPLES = 2000

NOT_AUDITED = (
    "## No person has checked these labels",
    "",
    "The plan had a blind audit: Seif labels 150 of these reviews without seeing Claude's labels, "
    "and the two are compared. It was dropped on 23 December 2026, after 18 reviews and before "
    "any comparison.",
    "",
    "So the scores below say how closely two AI models agree. They can't show a mistake that both "
    "models make.",
)

AUDIT_ORDINARY = {EN: 60, FR: 30}
AUDIT_PER_TOPIC = {EN: 10, FR: 5}

ORDINARY_SOURCES = ("gold", "new_game")

Labels = Mapping[int, frozenset[str]]


@dataclass(frozen=True)
class Sizes:
    per_game: int  # ordinary reviews
    frame: Mapping[str, int]  # per language
    words: Mapping[str, int]  # per rare topic
    scan: int
    teacher_picks: int  # at most, per rare topic


SIZES = Sizes(
    per_game=50,
    frame={EN: 40_000, FR: 20_000},
    # Server and community words point to their topic about one time in three (the pilot).
    words={"access_drm": 75, "online_servers": 125, "mods": 75, "community": 125},
    scan=6_000,
    teacher_picks=40,
)


def word_group(text: str) -> str | None:
    return next((f"words:{code}" for code in RARE if RARE_WORDS[code].search(text)), None)


def _teacher_group(labels: frozenset[str]) -> str:
    return next((f"teacher:{code}" for code in RARE if code in labels), NEITHER)


def group_of(text: str, teacher: frozenset[str]) -> str:
    """The one group a review belongs to: by its words, else by the teacher's labels."""
    return word_group(text) or _teacher_group(teacher)


@dataclass(frozen=True)
class DrawnTestSet:
    ordinary: tuple[int, ...]  # of the games October's gold set doesn't have
    words: tuple[int, ...]
    scan: tuple[int, ...]  # for the teacher; only the picked ones join the test set
    frame: dict[str | None, int]  # reviews per word group; None: no word


def _per_game(reviews: pd.DataFrame, n: int, rng: np.random.Generator) -> list[int]:
    """`n` reviews, an equal share per game."""
    games = {int(str(appid)): rows for appid, rows in reviews.groupby("appid", sort=True)}
    share = _equal_allocation(n, {appid: len(rows) for appid, rows in games.items()})
    chosen: list[int] = []
    for appid, count in sorted(share.items()):
        ids = np.sort(games[appid]["review_id"].to_numpy())
        chosen += [int(i) for i in rng.choice(ids, size=count, replace=False)]
    return chosen


def draw_test_set(
    snapshot: Snapshot,
    gold: pd.DataFrame,
    *,
    exclude_ids: Iterable[int],
    seed: int,
    sizes: Sizes = SIZES,
) -> DrawnTestSet:
    """`gold` is October's sample; `exclude_ids` the reviews any model or rule was built on."""
    reviews = snapshot.reviews
    known = set(exclude_ids) | {int(i) for i in gold["review_id"]}
    usable = reviews[
        reviews["language"].isin([EN, FR])
        & (reviews["text"].str.strip() != "")
        & ~reviews["review_id"].isin(known)
    ]
    rng = np.random.default_rng(seed)
    new_games = usable[~usable["appid"].isin(set(gold["appid"]))]
    total = sizes.per_game * new_games["appid"].nunique()
    english = round(total * sizes.frame[EN] / sum(sizes.frame.values()))
    ordinary: list[int] = []
    for language, n in ((EN, english), (FR, total - english)):
        ordinary += _per_game(new_games[new_games["language"] == language], n, rng)

    left = usable[~usable["review_id"].isin(set(ordinary))]
    frame_ids: list[int] = []
    for language, n in sorted(sizes.frame.items()):
        frame_ids += _per_game(left[left["language"] == language], n, rng)
    framed = left[left["review_id"].isin(set(frame_ids))].sort_values("review_id")
    members: dict[str | None, list[int]] = {None: [], **{f"words:{code}": [] for code in RARE}}
    for review_id, text in zip(framed["review_id"], framed["text"], strict=True):
        members[word_group(str(text))].append(int(review_id))

    def take(group: str | None, n: int) -> list[int]:
        if len(members[group]) < n:
            raise ValueError(f"{group or 'no word'}: only {len(members[group])} reviews, not {n}")
        return [int(i) for i in rng.choice(members[group], size=n, replace=False)]

    words = [i for code in RARE for i in take(f"words:{code}", sizes.words[code])]
    scan = take(None, sizes.scan)
    return DrawnTestSet(
        ordinary=tuple(sorted(ordinary)),
        words=tuple(sorted(words)),
        scan=tuple(sorted(scan)),
        frame={group: len(ids) for group, ids in members.items()},
    )


def pick_from_scan(
    scan: Labels, *, seed: int, per_topic: int = SIZES.teacher_picks
) -> tuple[int, ...]:
    """Up to `per_topic` reviews of each group the teacher's labels form in the scan."""
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for code in RARE:
        ids = sorted(i for i, codes in scan.items() if _teacher_group(codes) == f"teacher:{code}")
        size = min(per_topic, len(ids))
        picked += [int(i) for i in rng.choice(ids, size=size, replace=False)] if ids else []
    return tuple(sorted(picked))


def weigh[K: Hashable](
    ordinary: Mapping[K, str],
    extra: Mapping[K, str],
    *,
    frame: Mapping[str | None, int],
    scan: Labels,
) -> dict[K, float]:
    """Each test review's weight, 1 on average. `ordinary` and `extra` map a review to its group;
    `scan` holds the teacher's labels of the whole scan."""
    usual = Counter(ordinary.values())
    reviews = sum(frame.values()) + len(ordinary)
    share = {g: (n + usual[g]) / reviews for g, n in frame.items() if g is not None}
    without = 1 - sum(share.values())
    scanned = Counter(_teacher_group(codes) for codes in scan.values())
    others = [NEITHER, *(f"teacher:{code}" for code in RARE)]
    seen = sum(scanned[g] + usual[g] for g in others)
    share |= {g: without * (scanned[g] + usual[g]) / seen for g in others}

    groups = {**ordinary, **extra}
    counts = Counter(groups.values())
    if empty := sorted(g for g, s in share.items() if s > 0 and not counts[g]):
        raise ValueError(f"no test review stands for {', '.join(empty)}")
    return {i: share[g] / counts[g] * len(groups) for i, g in groups.items()}


def choose_audit(
    sample: pd.DataFrame, teacher: Labels, *, exclude_ids: Iterable[int], seed: int
) -> list[int]:
    """Seif's blind audit, sorted by id so that nothing shows a review's group: ordinary reviews,
    and for each rare topic some that the teacher gave it (Claude's labels never choose). English
    fills in when a topic has too few French ones."""
    seen = set(exclude_ids)
    pool = sample[~sample["review_id"].isin(seen)].sort_values("review_id")
    language = {
        int(i): str(lang) for i, lang in zip(pool["review_id"], pool["language"], strict=True)
    }
    usual = [int(i) for i in pool.loc[pool["source"].isin(ORDINARY_SOURCES), "review_id"]]
    rng = np.random.default_rng(seed)
    chosen: set[int] = set()

    def take(ids: Sequence[int], n: int) -> int:
        free = [i for i in ids if i not in chosen]
        size = min(n, len(free))
        if size:
            chosen.update(int(i) for i in rng.choice(free, size=size, replace=False))
        return size

    for code in RARE:
        given = [i for i in language if code in teacher.get(i, frozenset())]
        french = take([i for i in given if language[i] == FR], AUDIT_PER_TOPIC[FR])
        wanted = sum(AUDIT_PER_TOPIC.values()) - french
        if take([i for i in given if language[i] == EN], wanted) < wanted:
            raise ValueError(f"too few reviews with {code} for the audit")
    size = sum(AUDIT_ORDINARY.values()) + len(RARE) * sum(AUDIT_PER_TOPIC.values())
    french = AUDIT_ORDINARY[FR] + len(RARE) * AUDIT_PER_TOPIC[FR]
    for lang, total in ((FR, french), (EN, size - french)):
        have = sum(language[i] == lang for i in chosen)
        if take([i for i in usual if language[i] == lang], total - have) < total - have:
            raise ValueError(f"too few ordinary {lang} reviews for the audit")
    return sorted(chosen)


def _matrix(labels: Labels, ids: Sequence[int]) -> NDArray[np.bool_]:
    return np.array([[code in labels.get(i, frozenset()) for code in TOPICS] for i in ids])


@dataclass(frozen=True)
class TopicScores:
    """Per topic, in `TOPICS` order, weighted back to ordinary reviews."""

    support: NDArray[np.int64]  # test reviews Claude gave the topic
    share: NDArray[np.float64]  # of ordinary reviews
    f1: NDArray[np.float64]
    low: NDArray[np.float64]  # the 95% interval, resampled within each group
    high: NDArray[np.float64]


def score_topics(sample: pd.DataFrame, claude: Labels, given: Labels) -> TopicScores:
    """How well the `given` labels match Claude's on the test set."""
    ids = [int(i) for i in sample["review_id"]]
    weights = sample["weight"].to_numpy(dtype=np.float64)
    truth, other = _matrix(claude, ids), _matrix(given, ids)

    def interval(column: int) -> tuple[float, float]:
        def one(rows: NDArray[np.intp]) -> float:
            picked = truth[rows, column, None], other[rows, column, None]
            return float(weighted_f1(*picked, weights[rows])[0])

        groups = sample["group"].to_numpy()
        return stratified_bootstrap_ci(one, groups, samples=REPORT_SAMPLES, seed=REPORT_SEED)

    ends = np.array([interval(column) for column in range(len(TOPICS))])
    return TopicScores(
        support=truth.sum(axis=0),
        share=weights @ truth / weights.sum(),
        f1=weighted_f1(truth, other, weights),
        low=ends[:, 0],
        high=ends[:, 1],
    )


def no_topic_share(sample: pd.DataFrame, labels: Labels) -> float:
    """The share of ordinary reviews that these labels give none of the topics."""
    weights = sample["weight"].to_numpy(dtype=np.float64)
    none = ~_matrix(labels, [int(i) for i in sample["review_id"]]).any(axis=1)
    return float(weights @ none / weights.sum())


def render_test_set(
    sample: pd.DataFrame, claude: Labels, teacher: Labels, *, audit: AgreementReport | None
) -> str:
    """The committed report: what the test set holds, Seif's audit and the teacher's scores. Counts
    and scores only."""
    ids = [int(i) for i in sample["review_id"]]
    weights = sample["weight"].to_numpy(dtype=np.float64)
    groups = sample["group"].to_numpy()
    scores = score_topics(sample, claude, teacher)
    sources = sample["source"].value_counts()
    lines = [
        f"# Topics v2: the test set ({len(ids)} reviews)",
        "",
        "Claude labelled every review with the 15 topics (guidelines v5.4). They are English and "
        "French, two for one, with the same number of ordinary reviews per game: "
        f"{sources.get('gold', 0)} from October's gold set, relabelled, and "
        f"{sources.get('new_game', 0)} from the games added in December.",
        "",
        "Four topics are too rare to judge on those, so more of their reviews were added: "
        f"{sources.get('words', 0)} that use a topic's words, and {sources.get('teacher', 0)} "
        "without such words that Gemini Decision 2 gave the topic. Each review is weighted back "
        "to its group's share, so the scores describe ordinary reviews.",
        "",
        "| Group | Reviews | Share of ordinary reviews |",
        "|---|---|---|",
    ]
    for group in [NEITHER, *(f"{kind}:{code}" for kind in ("words", "teacher") for code in RARE)]:
        inside = groups == group
        lines.append(f"| {group} | {inside.sum()} | {weights[inside].sum() / weights.sum():.1%} |")
    lines += ["", *(NOT_AUDITED if audit is None else _audit_lines(audit))]
    lines += [
        "",
        "## Decision 2 on the test set",
        "",
        "Decision 2 (prompt d4) labels the new training set, so this is how good its labels are, "
        "with Claude's as the truth. The 95% intervals come from resampling within each group.",
        "",
        "| Topic | Test reviews | Share of ordinary reviews | F1 | 95% interval |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {TOPIC_NAMES[code]} | {scores.support[n]} | {scores.share[n]:.1%} | "
        f"{scores.f1[n]:.2f} | {scores.low[n]:.2f} to {scores.high[n]:.2f} |"
        for n, code in enumerate(TOPICS)
    ]
    lines += [
        "",
        f"Mean F1 over the {len(TOPICS)} topics: {scores.f1.mean():.2f}. Ordinary reviews that "
        f"name none of the topics: {no_topic_share(sample, claude):.0%}.",
        "",
    ]
    return "\n".join(lines)


def _audit_lines(report: AgreementReport) -> list[str]:
    def kappa(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    verdicts = {True: "pass", False: "**fail**", None: "too rare to judge"}
    return [
        "## Does Claude label like Seif?",
        "",
        f"Seif labelled {report.n_reviews} of the reviews without seeing Claude's labels: 90 "
        "ordinary ones, and 15 for each rare topic. Rule fixed before the comparison: mean kappa "
        f"at least {MACRO_PASS:.2f}, and {ASPECT_PASS:.2f} for every topic that either of them "
        f"gave {MIN_POSITIVES} reviews.",
        "",
        f"Result: {'**passed**' if report.passed else '**failed**'}. Mean kappa "
        f"{kappa(report.macro_kappa)}.",
        "",
        "| Topic | Claude | Seif | Kappa | Verdict |",
        "|---|---|---|---|---|",
        *(
            f"| {TOPIC_NAMES[r.code]} | {r.positives_claude} | {r.positives_seif} | "
            f"{kappa(r.kappa)} | {verdicts[r.passes]} |"
            for r in report.aspects
        ),
    ]
