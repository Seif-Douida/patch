"""The topics v2 pilot and the Decision 2 test. Every rule here was fixed before the first request.

**Pilot.** 500 reviews, labelled apart by Claude (guidelines v5) and by Decision 2 (prompt d2):

- 350 drawn at random, with an equal share per game, and 50 more for each of the three new topics
  that are rare in a random draw (`access_drm`, `developer_trust`, `mods`), found by keyword. The
  keyword ones name their topic outright, so agreement on those three reads a little high.
- A topic passes when the two labellers agree at an F1 of 0.80 or more. When both give it
  to fewer than 15 reviews it's too rare to judge.
- Gameplay stays split only if both halves pass.

**Decision 2 test** (ADR-025's rule, for the next model): both models answer prompt d1. Google says
Decision 2 needs its own cut-off, so one is tuned on gold dev, over the aspects with at least 8
examples there. Decision 2 then replaces Decision 1 unless the paired 95% interval of (Decision 2
minus Decision 1) in macro-F1 lies entirely below 0. That is measured on gold test, which the
cut-off never saw, with Decision 1 as the nightly uses it (0.5).

The reports hold counts and scores only: no ids, no text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from patchpulse.labeling.bakeoff import BAKEOFF_SEED, aspect_matrix, macro_f1_scorer
from patchpulse.labeling.decision_labeller import YES_CUTOFF
from patchpulse.labeling.gold import _equal_allocation
from patchpulse.labeling.taxonomy import ASPECTS, parse_aspects
from patchpulse.labeling.topics_v2 import ASKED, HALVES, JOINED, labels_at
from patchpulse.models.metrics import macro_f1, paired_bootstrap_ci, prf
from patchpulse.models.snapshot import Snapshot

DECISION_1 = "gemini-decision-1"
DECISION_2 = "gemini-decision-2"

RANDOM_REVIEWS = 350
PICKED_REVIEWS = 50  # per keyword group
BATCH_SIZE = 100
PASS_F1 = 0.80
MIN_POSITIVES = 15
TUNING_POSITIVES = 8  # an aspect with fewer gold dev examples has no say in the cut-off
CUTOFFS = tuple(round(step * 0.05, 2) for step in range(1, 20))

_KEYWORDS = {
    "access_drm": re.compile(
        r"\bpsn\b|\bdrm\b|denuvo|\blaunchers?\b|\beula\b|anti[- ]?cheat|secure boot|"
        r"region[- ]?lock|delisted|\b(?:psn|ea|ubisoft|rockstar|sony|microsoft) account",
        re.IGNORECASE,
    ),
    "developer_trust": re.compile(
        r"\bdevs?\b|\bdevelopers?\b|\bd[ée]veloppeurs?\b|\bentwickler|\bdesarrollador|разработчик|"
        r"开发者|制作组|\bstudio\b|\bpublisher\b",
        re.IGNORECASE,
    ),
    "mods": re.compile(  # the escapes are Russian "mod", "mods" and two of its cases
        r"\bmods?\b|\bmodd(?:ing|ed|ers?|able)\b|\bworkshop\b|"
        r"\b\u043c\u043e\u0434(?:\u044b|\u043e\u0432|\u0430\u043c\u0438)?\b|模组",
        re.IGNORECASE,
    ),
}


def keyword_groups(text: str) -> set[str]:
    return {group for group, pattern in _KEYWORDS.items() if pattern.search(text)}


def _draw(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> list[int]:
    """`n` reviews (or all there are), an equal share per game."""
    games = {int(str(appid)): rows for appid, rows in pool.groupby("appid", sort=True)}
    share = _equal_allocation(min(n, len(pool)), {a: len(rows) for a, rows in games.items()})
    chosen: list[int] = []
    for appid, count in sorted(share.items()):
        ids = np.sort(games[appid]["review_id"].to_numpy())
        chosen += [int(i) for i in rng.choice(ids, size=count, replace=False)]
    return chosen


def draw_pilot(snapshot: Snapshot, *, exclude_ids: Iterable[int], seed: int) -> pd.DataFrame:
    """review_id, appid, language and group ("random", or the topic its keyword points to)."""
    reviews = snapshot.reviews
    usable = reviews[
        ~reviews["review_id"].isin(set(exclude_ids)) & (reviews["text"].str.strip() != "")
    ]
    rng = np.random.default_rng(seed)
    groups = dict.fromkeys(_draw(usable, RANDOM_REVIEWS, rng), "random")
    for group, pattern in _KEYWORDS.items():
        left = usable[~usable["review_id"].isin(set(groups))]
        # Python's regex engine: pandas' own (Arrow) knows no word boundary outside ASCII.
        matches = left[[pattern.search(str(text)) is not None for text in left["text"]]]
        groups |= dict.fromkeys(_draw(matches, PICKED_REVIEWS, rng), group)
    sample = usable[usable["review_id"].isin(set(groups))][["review_id", "appid", "language"]]
    sample = sample.sort_values("review_id").reset_index(drop=True)
    return sample.assign(group=[groups[int(i)] for i in sample["review_id"]])


def pilot_batches(sample: pd.DataFrame) -> list[list[int]]:
    """Batches of 100 for the annotators, mixing the groups (a seeded shuffle)."""
    ids = sorted(int(i) for i in sample["review_id"])
    order = [ids[i] for i in np.random.default_rng(BAKEOFF_SEED).permutation(len(ids))]
    return [sorted(order[i : i + BATCH_SIZE]) for i in range(0, len(order), BATCH_SIZE)]


def read_batch_labels(path: Path, expected_ids: Sequence[int]) -> dict[int, frozenset[str]]:
    """An annotator's `id,aspects,reason` file, refused unless it holds exactly its batch."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = [int(i) for i in rows["id"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: ids appear more than once")
    if extra := sorted(set(ids) - set(expected_ids)):
        raise ValueError(f"{path.name}: ids not in this batch: {extra[:10]}")
    if missing := sorted(set(expected_ids) - set(ids)):
        raise ValueError(f"{path.name}: missing ids: {missing[:10]}")
    labels: dict[int, frozenset[str]] = {}
    for review_id, cell in zip(ids, rows["aspects"], strict=True):
        try:
            labels[review_id] = parse_aspects(cell, known=ASKED)
        except ValueError as error:
            raise ValueError(f"{path.name}: review {review_id}: {error}") from None
    return labels


@dataclass(frozen=True)
class TopicRow:
    code: str
    claude: int  # reviews each labeller gave the topic
    model: int
    f1: float

    @property
    def passes(self) -> bool | None:
        """None when it's too rare to judge."""
        if max(self.claude, self.model) < MIN_POSITIVES:
            return None
        return self.f1 >= PASS_F1


def compare_topics(
    claude: Mapping[int, frozenset[str]], model: Mapping[int, frozenset[str]]
) -> list[TopicRow]:
    """One row per topic asked, then one per joined topic. A review the model has no answer for
    counts as no topic."""
    rows = []
    for code, parts in [*((c, (c,)) for c in ASKED), *JOINED.items()]:
        a = {i for i, codes in claude.items() if codes & set(parts)}
        b = {i for i in claude if model.get(i, frozenset()) & set(parts)}
        f1 = 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0
        rows.append(TopicRow(code, len(a), len(b), f1))
    return rows


def halves_stay(rows: Sequence[TopicRow]) -> bool:
    return all(row.passes is True for row in rows if row.code in HALVES)


def render_pilot(rows: Sequence[TopicRow], *, n: int, cutoff: float) -> str:
    verdicts = {True: "pass", False: "**fail**", None: "too rare to judge"}
    lines = [
        f"# Topics v2 pilot ({n} reviews)",
        "",
        "Claude (guidelines v5) and Gemini Decision 2 (prompt d2, yes at a probability of at least "
        f"{cutoff}) labelled the same reviews apart: {RANDOM_REVIEWS} random ones and up to "
        f"{PICKED_REVIEWS} found by keyword for each of access_drm, developer_trust and mods.",
        "",
        f"Rule fixed before the run: a topic passes at an F1 of {PASS_F1:.2f} or more between the "
        "two labellers.",
        "",
        "| Topic | Claude | Decision 2 | F1 | Verdict |",
        "|---|---|---|---|---|",
    ]
    asked = [row for row in rows if row.code not in JOINED]
    lines += [
        f"| {r.code} | {r.claude} | {r.model} | {r.f1:.2f} | {verdicts[r.passes]} |" for r in asked
    ]
    lines += ["", "Joined, for comparison:", "", "| Topic | Claude | Decision 2 | F1 |"]
    lines += ["|---|---|---|---|"]
    lines += [
        f"| {r.code} | {r.claude} | {r.model} | {r.f1:.2f} |" for r in rows if r.code in JOINED
    ]
    outcome = "is split in two" if halves_stay(rows) else "stays one topic"
    lines += ["", f"Gameplay and balance **{outcome}**: a split needs both halves to pass.", ""]
    return "\n".join(lines)


def _labels(
    ids: Sequence[int], scores: Mapping[int, Mapping[str, float]], cutoff: float
) -> NDArray[np.bool_]:
    return aspect_matrix([labels_at(scores.get(i, {}), cutoff) for i in ids])


def tune_cutoff(
    gold: Mapping[int, frozenset[str]], scores: Mapping[int, Mapping[str, float]]
) -> float:
    """The cut-off with the best mean F1 over the aspects with enough examples; among equals, the
    one nearest 0.5."""
    ids = sorted(gold)
    truth = aspect_matrix([gold[i] for i in ids])
    enough = truth.sum(axis=0) >= TUNING_POSITIVES
    if not enough.any():
        raise ValueError(f"no aspect has {TUNING_POSITIVES} gold dev examples")

    def score(cutoff: float) -> float:
        return float(prf(truth, _labels(ids, scores, cutoff)).f1[enough].mean())

    return max(CUTOFFS, key=lambda c: (round(score(c), 9), -abs(c - 0.5)))


@dataclass(frozen=True)
class Decision2Result:
    cutoff: float
    dev_reviews: int
    test_reviews: int
    new_macro: float
    old_macro: float
    low: float
    high: float
    new_f1: dict[str, float]
    old_f1: dict[str, float]
    support: dict[str, int]
    blocked: int  # gold test reviews Decision 2 has no answer for: counted as no aspect

    @property
    def difference(self) -> float:
        return self.new_macro - self.old_macro

    @property
    def switch(self) -> bool:
        return self.high >= 0


def decision_2_test(
    dev: Mapping[int, frozenset[str]],
    test: Mapping[int, frozenset[str]],
    *,
    new_dev: Mapping[int, Mapping[str, float]],
    new_test: Mapping[int, Mapping[str, float]],
    old_test: Mapping[int, Mapping[str, float]],
    samples: int = 2000,
) -> Decision2Result:
    cutoff = tune_cutoff(dev, new_dev)
    ids = sorted(test)
    truth = aspect_matrix([test[i] for i in ids])
    new, old = _labels(ids, new_test, cutoff), _labels(ids, old_test, YES_CUTOFF)
    low, high = paired_bootstrap_ci(
        macro_f1_scorer(truth, new),
        macro_f1_scorer(truth, old),
        len(ids),
        samples=samples,
        seed=BAKEOFF_SEED,
    )
    new_scores, old_scores = prf(truth, new), prf(truth, old)
    return Decision2Result(
        cutoff=cutoff,
        dev_reviews=len(dev),
        test_reviews=len(ids),
        new_macro=macro_f1(truth, new),
        old_macro=macro_f1(truth, old),
        low=low,
        high=high,
        new_f1={c: float(v) for c, v in zip(ASPECTS, new_scores.f1, strict=True)},
        old_f1={c: float(v) for c, v in zip(ASPECTS, old_scores.f1, strict=True)},
        support={c: int(v) for c, v in zip(ASPECTS, new_scores.support, strict=True)},
        blocked=len(set(ids) - set(new_test)),
    )


def render_decision_2(result: Decision2Result) -> str:
    verdict = (
        "**Switch**: the interval doesn't lie entirely below 0."
        if result.switch
        else "**Stay**: the interval lies entirely below 0."
    )
    lines = [
        f"# Decision 2 against Decision 1: gold test ({result.test_reviews} reviews)",
        "",
        "Both models answer prompt d1, one yes/no question per aspect. Decision 1 says yes at "
        f"{YES_CUTOFF}, as the nightly uses it. Decision 2 says yes at {result.cutoff}, tuned on "
        f"gold dev ({result.dev_reviews} reviews). Truth: Claude's gold labels.",
        "",
        "Rule fixed before the run (ADR-025's): Decision 2 replaces Decision 1 unless the paired "
        "95% interval of the difference in macro-F1 lies entirely below 0.",
        "",
        f"Macro-F1: Decision 2 {result.new_macro:.3f}, Decision 1 {result.old_macro:.3f}, "
        f"difference {result.difference:+.3f} ({result.low:+.3f} to {result.high:+.3f}). "
        f"Reviews Decision 2 didn't answer, counted as no aspect: {result.blocked}.",
        "",
        verdict,
        "",
        "| Aspect | Gold positives | Decision 2 F1 | Decision 1 F1 |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {c} | {result.support[c]} | {result.new_f1[c]:.2f} | {result.old_f1[c]:.2f} |"
        for c in ASPECTS
    ]
    return "\n".join([*lines, ""])
