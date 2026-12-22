"""Topics v2's training set: 30,000 reviews that Decision 2 labels and the new model learns from.

- **Random, 24,000:** the same number from every game, in any language, since the site scores them
  all. A part of each game's is held out: they measure the model on reviews it never saw.
- **Words, up to 6,000:** four topics are in 0.5% to 3% of reviews (the pilot), too few to learn
  from, so reviews that use their words are added (the test set's lists and order). They only
  train. The words decide who is asked about, never the label: Decision 2 reads every review.

The current model isn't used to find more of them: on 60,000 random reviews it gave
`online_servers` to 110 that use none of the words, 85 of them English (22 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from patchpulse.labeling.gold import _equal_allocation
from patchpulse.labeling.gold_v2 import word_group
from patchpulse.labeling.silver import HOLDOUT, TRAIN
from patchpulse.models.snapshot import Snapshot
from patchpulse.models.text import clean_text

RANDOM = "random"
COLUMNS = ["review_id", "appid", "language", "source", "split"]


@dataclass(frozen=True)
class Sizes:
    per_game: int  # random reviews, the held-out ones included
    holdout_per_game: int
    words: Mapping[str, int]  # at most, per rare topic
    search_per_game: int  # random reviews whose words are looked at


SIZES = Sizes(
    per_game=1_600,
    holdout_per_game=200,
    # The rarer the topic, the more: 24,000 random reviews hold about 800 with mods, 600 with
    # community and 120 with each of the other two.
    words={"access_drm": 1_500, "online_servers": 2_500, "mods": 750, "community": 1_250},
    search_per_game=40_000,
)


def draw_training_set(
    snapshot: Snapshot, *, exclude_ids: Iterable[int], seed: int, sizes: Sizes = SIZES
) -> pd.DataFrame:
    """review_id, appid, language, source and split, in a random order: a run that stops early has
    then labelled a fair part of everything."""
    reviews = snapshot.reviews
    usable = reviews[~reviews["review_id"].isin(set(exclude_ids))].sort_values("review_id")
    rng = np.random.default_rng(seed)
    chosen: dict[int, tuple[str, str]] = {}
    matches: dict[str, dict[int, list[int]]] = {f"words:{code}": {} for code in sizes.words}
    for appid, rows in usable.groupby("appid", sort=True):
        pool = rows.iloc[rng.permutation(len(rows))[: sizes.search_per_game]]
        texts = zip(pool["review_id"], pool["text"], strict=True)
        readable = [(int(i), str(text)) for i, text in texts if clean_text(str(text))]
        if len(readable) < sizes.per_game:
            raise ValueError(f"game {appid}: only {len(readable)} reviews, not {sizes.per_game}")
        for position, (review_id, _) in enumerate(readable[: sizes.per_game]):
            split = HOLDOUT if position < sizes.holdout_per_game else TRAIN
            chosen[review_id] = (RANDOM, split)
        for review_id, text in readable[sizes.per_game :]:
            if (group := word_group(text)) in matches:
                matches[group].setdefault(int(str(appid)), []).append(review_id)
    for code, wanted in sizes.words.items():
        found = matches[f"words:{code}"]
        have = {appid: len(ids) for appid, ids in found.items()}
        share = _equal_allocation(min(wanted, sum(have.values())), have)
        for appid, count in share.items():
            chosen |= dict.fromkeys(found[appid][:count], (f"words:{code}", TRAIN))

    sample = usable.loc[usable["review_id"].isin(set(chosen)), ["review_id", "appid", "language"]]
    sample = sample.assign(
        source=[chosen[int(i)][0] for i in sample["review_id"]],
        split=[chosen[int(i)][1] for i in sample["review_id"]],
    )
    return sample.iloc[rng.permutation(len(sample))][COLUMNS].reset_index(drop=True)
