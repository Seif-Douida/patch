"""The events stage: what else happened to the tracked games, read in their own Steam posts.

Tonight's posts are read again each night, because a studio edits them ("the free trial is
extended"); an older one is read once for each version of the finder's rules (ingest/events.py).
Posts only: nothing is asked of Steam here, and no review is read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sqlalchemy import Engine

from patchpulse.ingest.events import find_events
from patchpulse.ingest.load import news_without_events, upsert_events
from patchpulse.ingest.models import NewsItem
from patchpulse.ingest.patches import OFFICIAL_FEED


def read_events(
    engine: Engine, *, posts: Sequence[NewsItem], names: Mapping[int, str], run_id: int
) -> dict[str, int]:
    """Read tonight's `posts` and the older ones not read yet, of the games in `names`."""
    tonight = {p.gid: p for p in posts if p.appid in names and p.feedname == OFFICIAL_FEED}
    with engine.begin() as connection:
        older = [p for p in news_without_events(connection, list(names)) if p.gid not in tonight]
        found = {
            p.gid: find_events(
                p.title, p.contents, posted=p.published_at.date(), game=names[p.appid]
            )
            for p in [*older, *tonight.values()]
        }
        upsert_events(connection, found, run_id=run_id)
    return {"posts": len(found), "older": len(older), "with_events": sum(map(bool, found.values()))}
