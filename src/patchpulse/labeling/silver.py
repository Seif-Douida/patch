"""October's silver set (plan Task 10, spec §7.3): ~30k reviews Gemma labelled with taxonomy v1's
ten aspects, which the students were first trained on. Its successor is `silver_v2.py`.

- **Sample:** stratified by game, in proportion to each game's usable reviews but capped, so the
  biggest games can't crowd out the rest. Within a game the draw is uniform, so thumbs and language
  keep their real mix. Gold reviews and reviews with no text after cleaning are excluded.
- **Holdout:** a tenth is kept apart to measure how well the students agree with the teacher on
  reviews they never trained on.
- **Files (data/local, never committed):** `silver/ids.parquet` (review_id, split) and
  `silver/labels.parquet` (review_id, split, aspects, model, prompt_hash), exported from the label
  cache after every labeling run. Neither holds review text.
"""

from __future__ import annotations

import csv
import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from patchpulse.labeling.cache import LabelCache
from patchpulse.labeling.gold import _proportional_allocation
from patchpulse.labeling.taxonomy import V1_ASPECTS, format_aspects, parse_aspects
from patchpulse.labeling.teacher import (
    LabelRun,
    TextModel,
    label_reviews,
    prompt_hash,
    review_inputs,
)
from patchpulse.models.snapshot import Snapshot
from patchpulse.models.text import clean_text

SILVER_DIR = "silver"
IDS_FILE = "ids.parquet"
LABELS_FILE = "labels.parquet"
SILVER_LABELS = Path("data") / "silver" / "labels.csv"  # in git, without text
SILVER_COLUMNS = ("review_id", "aspects", "split", "model", "prompt_hash")
SILVER_SIZE = 30_000
HOLDOUT_FRACTION = 0.1
DEFAULT_CAP_SHARE = 0.2  # no game gets more than a fifth of the silver set, if it can be avoided
TRAIN, HOLDOUT = "train", "holdout"
# --keep-going: after an outage stop, wait this long and resume, for at most this long in all.
OUTAGE_PAUSE_S = 15 * 60
KEEP_GOING_MAX_S = 24 * 3600

log = logging.getLogger("patchpulse.labeling.silver")


@dataclass(frozen=True)
class Silver:
    train: pd.DataFrame  # review_id, then one bool column per aspect
    holdout: pd.DataFrame


def _feasible_cap(total: int, sizes: dict[int, int], floor_cap: int) -> int:
    """The smallest cap from `floor_cap` up at which the games can still supply `total` reviews."""
    cap = floor_cap
    while sum(min(size, cap) for size in sizes.values()) < total:
        small = [size for size in sizes.values() if size <= cap]
        if len(small) == len(sizes):
            raise ValueError(f"only {sum(sizes.values())} usable reviews for a sample of {total}")
        cap = math.ceil((total - sum(small)) / (len(sizes) - len(small)))
    return cap


def _capped_allocation(total: int, sizes: dict[int, int], cap: int) -> dict[int, int]:
    if sum(min(size, cap) for size in sizes.values()) < total:
        raise ValueError(f"a per-game cap of {cap} can't supply {total} reviews from these games")
    allocation: dict[int, int] = {}
    open_games = dict(sizes)
    remaining = total
    while True:
        share = _proportional_allocation(remaining, open_games)
        over = [game for game, count in share.items() if count > cap]
        if not over:
            allocation.update(share)
            return allocation
        for game in over:
            allocation[game] = cap
            remaining -= cap
            del open_games[game]


def sample_silver(
    snapshot: Snapshot,
    *,
    exclude_ids: Iterable[int],
    n: int = SILVER_SIZE,
    per_game_cap: int | None = None,
    seed: int,
) -> list[int]:
    reviews = snapshot.reviews
    usable = reviews[~reviews["review_id"].isin(set(exclude_ids))]
    usable = usable[usable["text"].map(lambda text: bool(clean_text(str(text))))]
    counts = usable["appid"].value_counts()
    sizes = {int(appid): int(count) for appid, count in zip(counts.index, counts, strict=True)}
    floor_cap = max(math.ceil(n / len(sizes)), math.ceil(DEFAULT_CAP_SHARE * n))
    cap = per_game_cap if per_game_cap is not None else _feasible_cap(n, sizes, floor_cap)
    allocation = _capped_allocation(n, sizes, cap)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for appid in sorted(allocation):
        pool = np.sort(usable.loc[usable["appid"] == appid, "review_id"].to_numpy())
        chosen += [int(i) for i in rng.choice(pool, size=allocation[appid], replace=False)]
    return sorted(chosen)


def split_holdout(
    ids: Sequence[int], *, fraction: float = HOLDOUT_FRACTION, seed: int
) -> tuple[list[int], list[int]]:
    """(train, holdout), each sorted; the holdout is `fraction` of the ids, rounded."""
    ordered = sorted(int(i) for i in ids)
    shuffled = np.random.default_rng(seed).permutation(ordered)
    size = round(len(ordered) * fraction)
    return sorted(int(i) for i in shuffled[size:]), sorted(int(i) for i in shuffled[:size])


def _silver_dir(data_dir: Path) -> Path:
    return data_dir / SILVER_DIR


def write_silver_ids(data_dir: Path, train: Sequence[int], holdout: Sequence[int]) -> Path:
    path = _silver_dir(data_dir) / IDS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "review_id": [*train, *holdout],
            "split": [TRAIN] * len(train) + [HOLDOUT] * len(holdout),
        }
    ).sort_values("review_id")
    frame.to_parquet(path, index=False)
    return path


def read_silver_ids(data_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(_silver_dir(data_dir) / IDS_FILE)


def export_silver_labels(cache: LabelCache, data_dir: Path, *, model: str) -> int:
    """Write labels.parquet from the cache for every silver review labeled so far."""
    frame = read_silver_ids(data_dir)
    digest = prompt_hash()
    labels = cache.get_many([int(i) for i in frame["review_id"]], model=model, prompt_hash=digest)
    frame = frame[frame["review_id"].isin(labels)].copy()
    frame["aspects"] = [format_aspects(labels[int(i)], V1_ASPECTS) for i in frame["review_id"]]
    frame["model"] = model
    frame["prompt_hash"] = digest
    frame.to_parquet(_silver_dir(data_dir) / LABELS_FILE, index=False)
    return len(frame)


def write_silver_csv(rows: Iterable[Mapping[str, object]], path: Path = SILVER_LABELS) -> int:
    """The silver labels as committed: one row per review, sorted by id."""
    ordered = sorted(rows, key=lambda row: int(str(row["review_id"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SILVER_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({column: row[column] for column in SILVER_COLUMNS} for row in ordered)
    return len(ordered)


def label_silver(
    client: TextModel,
    cache: LabelCache,
    snapshot: Snapshot,
    data_dir: Path,
    *,
    model: str,
    workers: int = 1,
) -> LabelRun:
    """Label the silver reviews not yet cached; resumable, and exported even after a quota stop."""
    ids = [int(i) for i in read_silver_ids(data_dir)["review_id"]]
    run = label_reviews(client, cache, review_inputs(snapshot, ids), model=model, workers=workers)
    export_silver_labels(cache, data_dir, model=model)
    return run


def _utc_now() -> datetime:
    return datetime.now(UTC)


def label_silver_until_done(
    client: TextModel,
    cache: LabelCache,
    snapshot: Snapshot,
    data_dir: Path,
    *,
    model: str,
    pause_s: float = OUTAGE_PAUSE_S,
    max_s: float = KEEP_GOING_MAX_S,
    clock: Callable[[], datetime] = _utc_now,
    sleep: Callable[[float], None] = time.sleep,
    workers: int = 1,
) -> LabelRun:
    """`label_silver`, resumed after each outage stop until done or until `max_s` has passed.

    A quota stop isn't retried: the quota resets at midnight Pacific time, not in minutes.
    """
    started = clock()
    first = run = label_silver(client, cache, snapshot, data_dir, model=model, workers=workers)
    labeled = run.labeled
    while run.stopped_for_outage:
        elapsed = (clock() - started).total_seconds()
        if elapsed + pause_s > max_s:
            log.warning("Google is still unavailable after %.1f h; giving up", elapsed / 3600)
            break
        log.warning("Google unavailable; resuming in %.0f minutes", pause_s / 60)
        sleep(pause_s)
        run = label_silver(client, cache, snapshot, data_dir, model=model, workers=workers)
        labeled += run.labeled
    return LabelRun(
        labeled=labeled,
        cached=first.cached,
        remaining=run.remaining,
        stopped_for_quota=run.stopped_for_quota,
        stopped_for_outage=run.stopped_for_outage,
    )


def _expand(frame: pd.DataFrame, known: Sequence[str]) -> pd.DataFrame:
    aspects = [parse_aspects(cell, known) for cell in frame["aspects"]]
    expanded = pd.DataFrame({"review_id": frame["review_id"].astype("int64").to_numpy()})
    for code in known:
        expanded[code] = [code in row for row in aspects]
    return expanded


def load_silver(data_dir: Path, known: Sequence[str] = V1_ASPECTS) -> Silver:
    labels = pd.read_parquet(_silver_dir(data_dir) / LABELS_FILE)
    return Silver(
        train=_expand(labels[labels["split"] == TRAIN], known),
        holdout=_expand(labels[labels["split"] == HOLDOUT], known),
    )


def prevalence_report(data_dir: Path, snapshot: Snapshot, *, top_languages: int = 6) -> str:
    """Positives per aspect, overall and for the most common languages (counts only)."""
    labels = pd.read_parquet(_silver_dir(data_dir) / LABELS_FILE)
    languages = snapshot.reviews.set_index("review_id")["language"]
    expanded = _expand(labels, V1_ASPECTS)
    expanded["language"] = [str(languages.get(i, "?")) for i in expanded["review_id"]]
    shown = list(expanded["language"].value_counts().index[:top_languages])
    header = ["aspect", "all", *shown]
    rows = [[f"reviews ({len(expanded):,})", f"{len(expanded):,}"]]
    rows[0] += [f"{(expanded['language'] == lang).sum():,}" for lang in shown]
    for code in V1_ASPECTS:
        row = [code, f"{int(expanded[code].sum()):,}"]
        row += [
            f"{int(expanded.loc[expanded['language'] == lang, code].sum()):,}" for lang in shown
        ]
        rows.append(row)
    lines = [" | ".join(header), " | ".join("---" for _ in header)]
    lines += [" | ".join(row) for row in rows]
    return "\n".join(lines)
