"""How many reviews mention an update on chosen days of games the project doesn't follow.

The nightly stage (pipeline/mentions.py) counts the followed games from the database. To try a rule
on other games, `.github/workflows/mention-history.yml` reads the reviews of the days listed in
`evals/mentions/days.csv`, a game on each runner, and counts with the same words and the same limit
on edits. The text stays in the runner's memory: a file holds counts.
"""

from __future__ import annotations

import csv
import json
import secrets
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from patchpulse.ingest.http import SteamHttp
from patchpulse.ingest.models import ReviewRecord
from patchpulse.ingest.reviews import fetch_review_pages
from patchpulse.labeling.update_words import mentions_release, mentions_update
from patchpulse.pipeline.donor_history import each_day
from patchpulse.pipeline.mentions import EDIT_DAYS

SHORT = 0.95  # under this share of the reviews Steam counted that game's days, the game is refused


@dataclass(frozen=True)
class DayMentions:
    appid: int
    day: date
    negative: int
    negative_mentions: int
    negative_wide: int  # an update, or new content by its name (a season, an expansion)
    positive: int
    positive_mentions: int
    positive_wide: int
    reviews: int  # all those read, with the ones edited too late to count


HEADER = tuple(f.name for f in fields(DayMentions))
COLUMNS = ("appid", "date", *HEADER[2:])


def count_day(http: SteamHttp, appid: int, day: date) -> DayMentions:
    """Reads every review written on one UTC day."""
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    end = start + timedelta(days=1) - timedelta(seconds=1)
    seen: dict[int, ReviewRecord] = {}
    # The authors' hashes are never kept: a new salt each time.
    for page in fetch_review_pages(http, appid, start=start, end=end, salt=secrets.token_hex(16)):
        seen.update((r.recommendation_id, r) for r in page.records)
    sides = {False: [0, 0, 0], True: [0, 0, 0]}  # reviews, update words, either list
    for review in seen.values():
        if (review.timestamp_updated.date() - day).days <= EDIT_DAYS:
            update = mentions_update(review.review_text, review.language)
            wide = update or mentions_release(review.review_text, review.language)
            side = sides[review.voted_up]
            side[0] += 1
            side[1] += update
            side[2] += wide
    negative, positive = sides[False], sides[True]
    return DayMentions(
        appid,
        day,
        negative=negative[0],
        negative_mentions=negative[1],
        negative_wide=negative[2],
        positive=positive[0],
        positive_mentions=positive[1],
        positive_wide=positive[2],
        reviews=len(seen),
    )


def fetch_mentions(
    http: SteamHttp,
    appid: int,
    days: Sequence[date],
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> list[DayMentions]:
    return each_day(http, sorted(days), lambda day: count_day(http, appid, day), sleep=sleep)


def _days(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.assign(date=frame["date"].dt.date)


def read_days(path: Path, appid: int) -> list[date]:
    frame = _days(path)
    return sorted(frame.loc[frame["appid"] == appid, "date"])


def mention_plan(days: Path, *, done: bool) -> list[str]:
    """A GITHUB_OUTPUT line: one job a game, the most reviews first, so that the jobs GitHub runs at
    once end together. No job once the counts are there."""
    totals = _days(days).groupby("appid")["reviews"].sum().sort_values(ascending=False)
    matrix = [] if done else [{"appid": int(str(appid))} for appid in totals.index]
    return [f"matrix={json.dumps(matrix)}"]


def write_mentions_csv(rows: Sequence[DayMentions], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(astuple(row) for row in rows)


def merge_mentions(directory: Path, days: Path) -> pd.DataFrame:
    """Every listed day once, from the runners' files; raises naming each problem. Steam can end a
    day's pages early, so a game's reviews are compared with the number Steam gave for its days."""
    problems: list[str] = []
    parts: list[pd.DataFrame] = []
    for appid, wanted in _days(days).groupby("appid"):
        name = f"mentions-{appid}.csv"
        found = sorted(directory.rglob(name))
        if not found:
            problems.append(f"{appid}: no {name}")
            continue
        part = pd.read_csv(found[0], parse_dates=["day"])
        part = part.assign(day=part["day"].dt.date).rename(columns={"day": "date"})
        times = Counter(part["date"])
        problems += [f"{appid}: missing {day}" for day in wanted["date"] if day not in times]
        problems += [f"{appid}: duplicate {day}" for day, n in sorted(times.items()) if n > 1]
        read, counted = int(part["reviews"].sum()), int(wanted["reviews"].sum())
        if read < SHORT * counted:
            problems.append(f"{appid}: {read:,} of {counted:,} reviews")
        parts.append(part)
    if problems:
        raise ValueError("the mentions don't check out:\n" + "\n".join(problems))
    merged = pd.concat(parts, ignore_index=True)[list(COLUMNS)]
    return merged.sort_values(["appid", "date"], ignore_index=True)
