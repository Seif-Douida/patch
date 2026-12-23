"""Loading a collection from the laptop (plan Task 7, design D4), in batches Qdrant confirms
(`wait=True`), with vectors from the embedding cache that must be of each review's version.

- **The eval's local collections** take the whole index set, in id order. A progress file records
  the last confirmed id for this index set (a hash of its ids and versions), so a rerun after a
  stop resumes there and a new pull starts over.
- **The server's collection** takes what it lacks (`upload_collection`): the first upload, or a
  backlog the nights would need weeks for, at the ~12 reviews a second pp-nightly embeds. The
  collection itself says what's missing, so a stop at any point resumes. It works from the pulled
  snapshot and never wakes Azure SQL; the next night records the new points in its mirror
  (`sync.adopt`). A point already there at the snapshot's version or a newer one is left alone:
  the nights keep its fields.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

from patchpulse.models.snapshot import Snapshot
from patchpulse.models.text import clean_text
from patchpulse.retrieval.embed import EmbeddingCache, embed_index_set, version_seconds
from patchpulse.retrieval.embedders import MODEL_FILE, PassageEmbedder, read_manifest
from patchpulse.retrieval.points import to_point
from patchpulse.retrieval.qdrant import ensure_collection, point_alias

log = logging.getLogger("patchpulse.retrieval")

BATCH = 256
SCROLL_PAGE = 5_000


class Upserter(Protocol):
    def upsert(self, collection_name: str, points: Any, *, wait: bool) -> Any: ...


@dataclass(frozen=True)
class LoadStats:
    upserted: int
    skipped: int  # confirmed by an earlier, interrupted run
    seconds: float


def _confirmed(progress: Path | None, resume: dict[str, str]) -> int:
    """The last review id an earlier run of this upload confirmed: same collection, index set and
    encoder (its cache), or none."""
    if progress is None or not progress.is_file():
        return -1
    state = json.loads(progress.read_text(encoding="utf-8"))
    same = all(state.get(key) == value for key, value in resume.items())
    return int(state["confirmed_through"]) if same else -1


def load_collection(
    client: Upserter,
    collection: str,
    rows: pd.DataFrame,
    texts: Mapping[int, str],
    cache: EmbeddingCache,
    *,
    batch: int = BATCH,
    progress: Path | None = None,
) -> LoadStats:
    """Upsert `rows` (`core.review_index` columns) with their texts (cleaned here) and cached
    vectors. Refuses a review whose cached vector is of another version."""
    started = time.perf_counter()
    ordered = rows.sort_values("review_id").reset_index(drop=True)
    wanted = np.asarray(ordered["review_id"], dtype=np.int64)
    cached_ids, cached_versions, vectors = cache.load(wanted)
    position = {int(rid): i for i, rid in enumerate(cached_ids.tolist())}
    versions = version_seconds(ordered["version"])
    digest = hashlib.sha256(wanted.tobytes())
    digest.update(versions.tobytes())
    resume = {
        "collection": collection,
        "index_set": digest.hexdigest()[:16],
        "encoder": cache.directory.name,
    }
    after = _confirmed(progress, resume)
    records = cast(list[dict[str, Any]], ordered.to_dict("records"))
    todo = [i for i, row in enumerate(records) if int(row["review_id"]) > after]
    for start in range(0, len(todo), batch):
        points = []
        for i in todo[start : start + batch]:
            rid = int(records[i]["review_id"])
            at = position.get(rid)
            if at is None or int(cached_versions[at]) != int(versions[i]):
                raise ValueError(
                    f"no vector for review {rid} at its current version: run `retrieval embed`"
                )
            points.append(to_point(records[i], clean_text(str(texts[rid])), vectors[at]))
        client.upsert(collection, points, wait=True)
        if progress is not None:
            last = int(records[todo[min(start + batch, len(todo)) - 1]]["review_id"])
            state = {**resume, "confirmed_through": last}
            progress.write_text(json.dumps(state) + "\n", encoding="utf-8")
        if (start // batch) % 100 == 99:
            log.info("%s: %d of %d points", collection, start + len(points), len(todo))
    return LoadStats(
        upserted=len(todo),
        skipped=len(records) - len(todo),
        seconds=round(time.perf_counter() - started, 1),
    )


def _cache(model_dir: Path, data_dir: Path) -> tuple[EmbeddingCache, int]:
    """The embedding cache of this build, and its dimensions."""
    manifest = read_manifest(model_dir)
    spec = manifest["spec"]
    cache = EmbeddingCache(
        data_dir,
        name=spec["name"],
        model_sha256=manifest["files"][MODEL_FILE],
        cleaning_version=manifest["cleaning_version"],
        dims=spec["dims"],
    )
    return cache, int(spec["dims"])


def _texts(snapshot: Snapshot, ids: pd.Series) -> dict[int, str]:
    reviews = snapshot.reviews[snapshot.reviews["review_id"].isin(ids)]
    return dict(zip(reviews["review_id"].astype(int), reviews["text"], strict=True))


def lacking(
    client: QdrantClient, collection: str, index: pd.DataFrame, *, page: int = SCROLL_PAGE
) -> pd.DataFrame:
    """The index set's reviews the collection doesn't hold, or holds at an older version."""
    held: dict[int, str] = {}
    offset: Any = None
    while True:
        records, offset = client.scroll(
            collection, limit=page, offset=offset, with_payload=["version"], with_vectors=False
        )
        held.update((int(r.id), str((r.payload or {})["version"])) for r in records)
        if offset is None:
            break
    there = index["review_id"].astype(int).map(held)
    current = pd.to_datetime(there) >= pd.to_datetime(index["version"])  # False where it's missing
    return index[~current]


def upload_collection(
    client: QdrantClient,
    snapshot: Snapshot,
    embedder: PassageEmbedder,
    *,
    data_dir: Path,
    collection: str,
    batch: int = BATCH,
) -> LoadStats:
    """Embed and send the reviews `collection` lacks, creating it with the design's settings if
    it's missing."""
    ensure_collection(client, collection, embedder.spec.dims)
    todo = lacking(client, collection, snapshot.index)
    there = len(snapshot.index) - len(todo)
    log.info("%s: %d reviews to send, %d already there", collection, len(todo), there)
    if todo.empty:
        return LoadStats(upserted=0, skipped=there, seconds=0.0)
    cache = EmbeddingCache.for_embedder(data_dir, embedder)
    embed_index_set(replace(snapshot, index=todo), embedder, cache)
    stats = load_collection(
        client, collection, todo, _texts(snapshot, todo["review_id"]), cache, batch=batch
    )
    return replace(stats, skipped=there)


def publish_alias(client: Any, alias: str, collection: str) -> None:
    """Point the alias the job and the API search through at the collection."""
    point_alias(client, alias, collection)
    log.info("alias %s now points at %s", alias, collection)


def eval_collection(name: str) -> str:
    return f"eval_{name}"


def build_local_collections(
    client: Any,
    snapshot: Snapshot,
    embedder_dirs: Mapping[str, Path],
    *,
    data_dir: Path,
    names: Sequence[str],
) -> dict[str, LoadStats]:
    """One collection per candidate (`eval_<name>`) with identical settings, from the cache."""
    texts = dict(zip(snapshot.reviews["review_id"], snapshot.reviews["text"], strict=True))
    stats = {}
    for name in names:
        cache, dims = _cache(embedder_dirs[name], data_dir)
        ensure_collection(client, eval_collection(name), dims)
        stats[name] = load_collection(
            client,
            eval_collection(name),
            snapshot.index,
            texts,
            cache,
            progress=data_dir / f"load-{eval_collection(name)}.json",
        )
        log.info(
            "%s: %d points loaded, %d already there, in %.0f s",
            eval_collection(name),
            stats[name].upserted,
            stats[name].skipped,
            stats[name].seconds,
        )
    return stats
