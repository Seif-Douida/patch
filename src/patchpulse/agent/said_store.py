"""app.said: the sections of "What players say" (said.py), and which are due.

A section belongs to an update's report: it reads the days the report shows, and only when tonight's
verdict on them is a clear fall. It is written once for the same days and the same method
(SAID_VERSION, which covers the prompts), so its sentences don't change from night to night. Rows
are append-only; readers take each (bundle, horizon)'s latest.

`said_json` is what the site shows. `evidence_json` stays in the database: which reviews were read,
counted and said to make each complaint, by id, never their text.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import Connection, func, insert, select

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.evidence import bundle_scope
from patchpulse.agent.said import SAID_VERSION, Days, Found, Said, period
from patchpulse.agent.store import Key, complete_horizons
from patchpulse.agent.verdict import Verdict, fell
from patchpulse.db import tables


@dataclass(frozen=True)
class Fall:
    """An update whose report shows a clear fall, with the days it compares."""

    bundle_id: str
    horizon: int
    appid: int
    game: str
    window: Days
    before: Days

    @property
    def key(self) -> Key:
        return (self.bundle_id, self.horizon)

    @property
    def days(self) -> tuple[date, date]:
        return (self.window.first, self.window.last)


@dataclass(frozen=True)
class StoredSaid:
    """One row of app.said."""

    bundle_id: str
    horizon: int
    run_id: int
    window: tuple[date, date]
    said: Said


def falls(bundle: Bundle, verdicts: Mapping[str, Verdict]) -> list[Fall]:
    """Tonight's clear falls, the latest first, at the horizon `bundle_verdicts` judged."""
    longest = {b: horizon for b, horizon, _ in sorted(complete_horizons(bundle))}
    games = {g.appid: g for g in bundle.games}
    found = []
    for bundle_id, horizon in longest.items():
        verdict = verdicts.get(bundle_id)
        if verdict is None or not fell(verdict):
            continue
        scope = bundle_scope(bundle, bundle_id, horizon)
        game = games[scope.appid]
        window = period(game.days, *scope.window)
        before = period(game.days, *scope.baseline, awards=False)
        found.append(Fall(bundle_id, horizon, game.appid, game.name, window, before))
    return sorted(found, key=lambda f: (-f.window.last.toordinal(), f.bundle_id))


def still_due(tonight: Iterable[Fall], stored: Mapping[Key, StoredSaid]) -> list[Fall]:
    """The falls with no section on their days by the current method, in order."""
    return [
        fall
        for fall in tonight
        if (row := stored.get(fall.key)) is None
        or row.window != fall.days
        or row.said.version != SAID_VERSION
    ]


def sections(tonight: Iterable[Fall], stored: Mapping[Key, StoredSaid]) -> dict[str, Said]:
    """What the site shows, by bundle: a section with something to say, on the report's own days.
    One by an older method stays until the new one's is written."""
    return {
        fall.bundle_id: row.said
        for fall in tonight
        if (row := stored.get(fall.key)) is not None and row.window == fall.days and row.said.points
    }


def evidence(found: Found) -> dict[str, Any]:
    """Which reviews are behind a section, by id."""
    return {
        "read": list(found.sample.read),
        "read_before": list(found.sample.read_before),
        "counted": sorted(found.answers),
        "counted_before": list(found.sample.before),
        "sentences": [
            {
                "text": c.text,
                "outcome": c.outcome,
                "share": round(c.share, 4),
                "before": None if c.before is None else round(c.before, 4),
                "reviews": list(c.yes),
            }
            for c in found.counted
        ],
    }


def latest_said(connection: Connection) -> dict[Key, StoredSaid]:
    """Each (bundle, horizon)'s latest section."""
    table = tables.said
    rank = (
        func.row_number()
        .over(partition_by=[table.c.bundle_id, table.c.horizon], order_by=table.c.run_id.desc())
        .label("rank")
    )
    ranked = select(table, rank).subquery()
    rows = connection.execute(select(ranked).where(ranked.c.rank == 1)).all()
    return {
        (r.bundle_id, r.horizon): StoredSaid(
            bundle_id=r.bundle_id,
            horizon=r.horizon,
            run_id=r.run_id,
            window=(r.window_start, r.window_end),
            said=Said.model_validate_json(r.said_json),
        )
        for r in rows
    }


def write_said(
    connection: Connection,
    fall: Fall,
    said: Said,
    *,
    behind: Mapping[str, Any],
    run_id: int,
    created_at: datetime | None = None,
) -> None:
    connection.execute(
        insert(tables.said),
        {
            "bundle_id": fall.bundle_id,
            "horizon": fall.horizon,
            "run_id": run_id,
            "version": said.version,
            "window_start": fall.window.first,
            "window_end": fall.window.last,
            "said_json": said.model_dump_json(),
            "evidence_json": json.dumps(behind, ensure_ascii=False, separators=(",", ":")),
            "created_at": (created_at or datetime.now(UTC)).astimezone(UTC).replace(tzinfo=None),
        },
    )
