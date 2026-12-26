"""The mentions stage (ADR-030): how many reviews mention an update, per tracked game and day.

A verdict is "established" only when the reviews that moved the share mention an update much more
than before (agent/rules.py). The words are those of labeling/update_words.py; the text stays here,
and only counts are stored.

One rule covers new days, a new game's history and a new list of words: count every complete day of
a game's coverage that has no settled count, newest first, until the time budget runs out. A day
settles SETTLED_AFTER days after it: a review counts as it was within EDIT_DAYS of being written,
since a later edit speaks of a later update. Days are read in blocks across games, because reviews
written together are stored together.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from sqlalchemy import Connection, Engine, bindparam, text

from patchpulse.ingest.coverage import Coverage, start_of_day
from patchpulse.ingest.load import aware_utc
from patchpulse.labeling.update_words import WORDS_VERSION, mentions_update

log = logging.getLogger("patchpulse.pipeline.mentions")

EDIT_DAYS = 2  # as in the measurement of 25 December 2026 that set the verdict's line
SETTLED_AFTER = timedelta(days=EDIT_DAYS + 1)
BLOCK_DAYS = 7
READ = 5_000  # reviews a round trip

_COVERAGE = """
SELECT s.appid, s.covered_from, s.covered_to FROM ops.ingest_state AS s
JOIN raw.game AS g ON g.appid = s.appid WHERE g.role <> 'donor'
"""
_COUNTED = "SELECT appid, day, words_version, counted_on FROM app.update_mentions"
# The last version of each review written within EDIT_DAYS of the review itself.
_REVIEWS = text("""
SELECT r.appid, CAST(r.timestamp_created AS DATE) AS day, r.language, r.voted_up, r.review_text
FROM raw.steam_review AS r
WHERE r.appid IN :appids
  AND r.timestamp_created >= :first AND r.timestamp_created < :past
  AND DATEDIFF(day, r.timestamp_created, r.timestamp_updated) <= :edit_days
  AND NOT EXISTS (
      SELECT 1 FROM raw.steam_review AS newer
      WHERE newer.recommendation_id = r.recommendation_id
        AND newer.timestamp_updated > r.timestamp_updated
        AND DATEDIFF(day, r.timestamp_created, newer.timestamp_updated) <= :edit_days)
""").bindparams(bindparam("appids", expanding=True))
_ROWS = """
OPENJSON(:rows) WITH (
    appid INT, day DATE, negative INT, negative_mentions INT, positive INT, positive_mentions INT)
"""
_CLEAR = f"""
DELETE m FROM app.update_mentions AS m JOIN {_ROWS} AS i ON i.appid = m.appid AND i.day = m.day
"""
_STORE = f"""
INSERT INTO app.update_mentions (appid, day, negative, negative_mentions, positive,
    positive_mentions, words_version, counted_on, run_id)
SELECT appid, day, negative, negative_mentions, positive, positive_mentions,
    :words, :today, :run_id
FROM {_ROWS}
"""  # noqa: S608


@dataclass(frozen=True)
class MentionsOutcome:
    days: int  # game-days counted tonight
    reviews: int  # their reviews
    remaining: int  # game-days left for the next night by the deadline


def days_to_count(
    coverage: Mapping[int, Coverage],
    counted: Mapping[tuple[int, date], tuple[str, date]],
    today: date,
) -> dict[date, set[int]]:
    """The games to count on each day. `counted` holds the words' version and the date of each
    stored count."""
    due: dict[date, set[int]] = defaultdict(set)
    for appid, covered in coverage.items():
        day = covered.covered_from.date()
        if covered.covered_from > start_of_day(day):  # its first hours aren't in yet
            day += timedelta(days=1)
        while day < min(today, covered.covered_to.date()):
            version, on = counted.get((appid, day), ("", date.min))
            if version != WORDS_VERSION or on < day + SETTLED_AFTER:
                due[day].add(appid)
            day += timedelta(days=1)
    return dict(due)


def in_blocks(due: Mapping[date, set[int]]) -> list[list[date]]:
    """The days, newest first, in stretches of at most BLOCK_DAYS from the first to the last."""
    blocks: list[list[date]] = []
    for day in sorted(due, reverse=True):
        if blocks and (blocks[-1][0] - day).days < BLOCK_DAYS:
            blocks[-1].append(day)
        else:
            blocks.append([day])
    return blocks


def _read(connection: Connection) -> tuple[dict[int, Coverage], dict[tuple[int, date], Any]]:
    coverage = {
        int(r.appid): Coverage(aware_utc(r.covered_from), aware_utc(r.covered_to))
        for r in connection.execute(text(_COVERAGE)).all()
    }
    counted = {
        (int(r.appid), r.day): (str(r.words_version), r.counted_on)
        for r in connection.execute(text(_COUNTED)).all()
    }
    return coverage, counted


def _count(
    connection: Connection, days: list[date], due: Mapping[date, set[int]]
) -> dict[tuple[int, date], list[int]]:
    """Negative reviews, those that mention an update, and the same for positive ones."""
    counts = {(appid, day): [0, 0, 0, 0] for day in days for appid in due[day]}
    result = connection.execute(
        _REVIEWS,
        {
            "appids": sorted({appid for appid, _ in counts}),
            "first": days[-1],
            "past": days[0] + timedelta(days=1),
            "edit_days": EDIT_DAYS,
        },
    )
    for part in result.partitions(READ):
        for r in part:
            found = counts.get((int(r.appid), r.day))
            if found is not None:
                side = 2 if r.voted_up else 0
                found[side] += 1
                found[side + 1] += mentions_update(r.review_text, r.language)
    return counts


def count_mentions(
    engine: Engine, *, run_id: int, today: date, clock: Callable[[], float], deadline: float
) -> MentionsOutcome:
    with engine.connect() as connection:
        coverage, counted = _read(connection)
    due = days_to_count(coverage, counted, today)
    days = reviews = 0
    for block in in_blocks(due):
        if clock() >= deadline:
            break
        with engine.begin() as connection:  # a block per transaction: a stop keeps what's counted
            counts = _count(connection, block, due)
            names = ("negative", "negative_mentions", "positive", "positive_mentions")
            rows = json.dumps(
                [
                    {"appid": appid, "day": day.isoformat(), **dict(zip(names, found, strict=True))}
                    for (appid, day), found in counts.items()
                ]
            )
            connection.execute(text(_CLEAR), {"rows": rows})
            connection.execute(
                text(_STORE),
                {"rows": rows, "words": WORDS_VERSION, "today": today, "run_id": run_id},
            )
        days += len(counts)
        reviews += sum(found[0] + found[2] for found in counts.values())
    remaining = sum(map(len, due.values())) - days
    log.info("mentions: %d game-days, %d reviews; %d left", days, reviews, remaining)
    return MentionsOutcome(days=days, reviews=reviews, remaining=remaining)
