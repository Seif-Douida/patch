"""The verdict check's dates and their replay (ADR-031).

A verdict that credits an update is wrong on a date without one. So `evals/dates/` freezes the
dates the levels were tested on, in four groups:
- `update`: every real update with four weeks of reviews before it and a week after;
- `quiet`: a pretend update on a day without a real one from a week before to six days after;
- `awards`: the same, in the four weeks after a Steam Awards week or during one;
- `late`: a real update hidden, and a pretend one 4 to 10 days before it.

Each goes through the product's own code (the estimate, the evidence, the rules, the verdict), read
from the checkout, so a change to any of them shows. Nothing here calls a model or a database.

The files are public and hold counts per game and day: no review text, author or review id. They
were counted from the reviews up to the last day they hold, and stay as they are: the dates are
spent, new proof needs new updates. Beside them, the free days, new prices and free-to-play launches
those games had, read by hand in the studios' own posts.

A folder with a games.yaml is the test on new games (`evals/new_games.py`): games the site doesn't
follow, with their reviews per day and nothing else. An update is named or not on the same dates
with or without the rest; which of the two levels names it needs what the reviews mention.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

import pandas as pd
import yaml

from patchpulse.agent.bundle import (
    AspectRow,
    BucketRow,
    Bundle,
    DayRow,
    GameData,
    MentionRow,
    PatchRow,
)
from patchpulse.agent.gate import causal_gate
from patchpulse.agent.store import bundle_verdicts
from patchpulse.agent.verdict import Level, Verdict
from patchpulse.causal.bundles import Patch, bundle_patches
from patchpulse.causal.config import CausalConfig, read_causal_config
from patchpulse.causal.estimate import EffectInputs, Estimate, GameInfo, estimate_bundle
from patchpulse.causal.its import POSITIVE_SHARE
from patchpulse.causal.seeds import CALENDAR_PATH, SEED_PATH, sale_days, series_from_seed
from patchpulse.causal.series import from_counts
from patchpulse.causal.store import StoredEstimate
from patchpulse.evals.frozen import DATES_DIR
from patchpulse.ingest.events import EventKind, GameEvent
from patchpulse.ingest.games import GAMES_FILE, Game, load_games
from patchpulse.labeling.taxonomy import ASPECTS, NO_REASON
from patchpulse.labeling.update_words import WORDS_VERSION

Group = Literal["update", "quiet", "awards", "late"]
GROUPS: tuple[Group, ...] = get_args(Group)
NO_UPDATE: tuple[Group, ...] = ("quiet", "awards", "late")  # any credit is wrong
PRETEND = "pretend"
GAMES_NAME = "games.yaml"  # in a folder with games of its own

_ABOUT = """\
# Dates the verdict rules are checked on, with and without an update (`patchpulse-evals
# verdict-dates`). Counts per game and day, from public Steam reviews: no text, author or review id.
#
# cases.csv         one date per row. Group `update`: a real update. `quiet`, `awards` and `late`: a
#                   pretend one, so a verdict that credits it is wrong. `hides`: the real update
#                   left out of a `late` case, which came out 4 to 10 days after the date.
# updates.csv       the days each game got an update, comparison games included
# events.csv        free days, new prices and going free to play, from the studios' own Steam posts
#                   (`gid`: Steam's id of the post). `last`: empty when no last day was given.
# daily.parquet     reviews, positive ones, and the discount in percent (empty: not recorded)
# playtime.parquet  the same by hours played when the review was written
# topics.parquet    reviews scored by the topic model, and how many mention each topic
# mentions.parquet  negative and positive reviews, and how many mention an update
"""


@dataclass(frozen=True)
class DateCase:
    group: Group
    appid: int
    start: date  # the update's day, real or pretend
    hides: date | None = None  # a late event's real update, left out: its bundle's first day


@dataclass(frozen=True)
class Dates:
    games: tuple[GameData, ...]  # counts only: their patches and estimates come with each case
    updates: Mapping[int, tuple[date, ...]]  # treatment candidates, comparison games' included
    cases: tuple[DateCase, ...]
    own: tuple[Game, ...] = ()  # the folder's own games; none: those of config/games.yaml


@dataclass(frozen=True)
class Outcome:
    case: DateCase
    level: Level | None  # None: it raised
    error: str | None = None
    verdict: Verdict | None = None
    old_rule: bool | None = None  # whether the rule before ADR-030 named the update


# The files.


def write_dates(folder: Path, dates: Dates) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    games = dates.games
    tables: dict[str, list[dict[str, Any]]] = {
        "daily": [
            {"appid": g.appid, "date": d.date, "positives": d.positives, "reviews": d.totals,
             "discount": d.discount}
            for g in games for d in g.days
        ],
        "playtime": [
            {"appid": g.appid, "date": b.date, "playtime": b.bucket, "positives": b.positives,
             "reviews": b.totals}
            for g in games for b in g.buckets
        ],
        "topics": [row for g in games for row in _topic_rows(g)],
        "mentions": [
            {"appid": g.appid, "date": m.date, "negative": m.negative,
             "negative_mentions": m.negative_mentions, "positive": m.positive,
             "positive_mentions": m.positive_mentions}
            for g in games for m in g.mentions
        ],
    }  # fmt: skip
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        whole = {
            column: "Int32" if column == "discount" else "int32"
            for column in frame.columns
            if column not in ("date", "playtime", "voted_up")
        }
        frame.astype(whole).to_parquet(folder / f"{name}.parquet", index=False, compression="zstd")
    updates = [(appid, day) for appid in sorted(dates.updates) for day in dates.updates[appid]]
    events = [(g.appid, e.kind, e.first, e.last, e.gid) for g in games for e in g.events]
    cases = [(c.group, c.appid, c.start, c.hides) for c in dates.cases]
    for name, columns, values in (
        ("updates", ["appid", "date"], updates),
        ("events", ["appid", "kind", "first", "last", "gid"], events),
        ("cases", ["group", "appid", "start", "hides"], cases),
    ):
        table = pd.DataFrame(values, columns=columns)
        table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
    (folder / "about.yaml").write_text(
        f"{_ABOUT}words_version: {WORDS_VERSION}\n", encoding="utf-8", newline="\n"
    )


def _topic_rows(game: GameData) -> Iterable[dict[str, Any]]:
    """The long rows as one a day and vote, a column per topic."""
    by_day: dict[date, list[AspectRow]] = {}
    for row in game.aspects:
        by_day.setdefault(row.date, []).append(row)
    for day, rows in by_day.items():
        for voted_up in (False, True):
            yield {
                "appid": game.appid,
                "date": day,
                "voted_up": voted_up,
                "scored": rows[0].pos_scored if voted_up else rows[0].neg_scored,
                **{r.aspect: r.pos_mentions if voted_up else r.neg_mentions for r in rows},
            }


def read_dates(folder: Path = DATES_DIR) -> Dates:
    """The frozen dates; raises when they were counted with other words or topics than the code's,
    since a verdict on them would then say nothing about today's rules."""
    if (folder / GAMES_NAME).is_file():
        return _own_games(folder)
    words = (yaml.safe_load((folder / "about.yaml").read_text(encoding="utf-8")) or {}).get(
        "words_version"
    )
    if words != WORDS_VERSION:
        raise ValueError(
            f"{folder} counts the words {words} and the code has {WORDS_VERSION}: count the "
            "reviews again, replay every date and choose the marks anew"
        )
    frames = {
        name: pd.read_parquet(folder / f"{name}.parquet")
        for name in ("daily", "playtime", "topics", "mentions")
    }
    codes = [*ASPECTS, NO_REASON]
    found = set(frames["topics"].columns) - {"appid", "date", "voted_up", "scored"}
    if found != set(codes):
        raise ValueError(f"{folder}: its topics aren't the code's: count the reviews again")
    sales = sale_days(CALENDAR_PATH)
    named = {g.appid: g for g in load_games(GAMES_FILE)}
    by_game: dict[str, dict[Any, pd.DataFrame]] = {
        name: dict(list(frame.groupby("appid"))) for name, frame in frames.items()
    }

    events = read_events(folder)

    def rows(name: str, appid: int) -> Iterable[Any]:
        table = by_game[name].get(appid)
        return () if table is None else table.itertuples(index=False)

    games = tuple(
        GameData(
            appid=appid,
            name=named[appid].name,
            genres=", ".join(named[appid].genres),
            days=tuple(
                DayRow(
                    date=r.date,
                    positives=int(r.positives),
                    totals=int(r.reviews),
                    sale=r.date in sales,
                    discount=None if pd.isna(r.discount) else int(r.discount),
                )
                for r in rows("daily", appid)
            ),
            aspects=_aspect_rows(rows("topics", appid), codes),
            buckets=tuple(
                BucketRow(r.date, str(r.playtime), int(r.positives), int(r.reviews))
                for r in rows("playtime", appid)
            ),
            patches=(),
            estimates=(),
            mentions=tuple(
                MentionRow(
                    date=r.date,
                    negative=int(r.negative),
                    negative_mentions=int(r.negative_mentions),
                    positive=int(r.positive),
                    positive_mentions=int(r.positive_mentions),
                )
                for r in rows("mentions", appid)
            ),
            events=events.get(appid, ()),
        )
        for appid in (int(a) for a in sorted(by_game["daily"]))
    )
    return Dates(games, read_updates(folder), read_cases(folder))


def _own_games(folder: Path) -> Dates:
    """Reviews per day alone. Every review is put in one group of hours played, so who reviewed
    never explains a change; topics, mentions and prices are unknown."""
    sales = sale_days(CALENDAR_PATH)
    events = read_events(folder)
    own = tuple(load_games(folder / GAMES_NAME))
    daily = dict(list(pd.read_parquet(folder / "daily.parquet").groupby("appid")))
    games = []
    for info in own:
        rows: list[Any] = list(daily[info.appid].itertuples(index=False))
        games.append(
            GameData(
                appid=info.appid,
                name=info.name,
                genres=", ".join(info.genres),
                days=tuple(
                    DayRow(r.date, int(r.positives), int(r.reviews), r.date in sales, None)
                    for r in rows
                ),
                aspects=(),
                buckets=tuple(
                    BucketRow(r.date, "lt_2h", int(r.positives), int(r.reviews))
                    for r in rows
                    if r.reviews
                ),
                patches=(),
                estimates=(),
                events=events.get(info.appid, ()),
            )
        )
    return Dates(tuple(games), read_updates(folder), read_cases(folder), own)


def read_events(folder: Path) -> dict[int, tuple[GameEvent, ...]]:
    events: dict[int, tuple[GameEvent, ...]] = {}
    for appid, kind, first, last, gid in _csv(folder / "events.csv"):
        event = GameEvent(EventKind(kind), date.fromisoformat(first), _day_or_none(last), gid)
        events[int(appid)] = (*events.get(int(appid), ()), event)
    return events


def read_updates(folder: Path) -> dict[int, tuple[date, ...]]:
    updates: dict[int, tuple[date, ...]] = {}
    for appid, day in _csv(folder / "updates.csv"):
        updates[int(appid)] = (*updates.get(int(appid), ()), date.fromisoformat(day))
    return updates


def read_cases(folder: Path) -> tuple[DateCase, ...]:
    return tuple(
        DateCase(group, int(appid), date.fromisoformat(start), _day_or_none(hides))
        for group, appid, start, hides in _csv(folder / "cases.csv")
    )


def _day_or_none(text: str) -> date | None:
    return date.fromisoformat(text) if text else None


def _csv(path: Path) -> Iterable[Any]:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table.itertuples(index=False, name=None)


def _aspect_rows(rows: Iterable[Any], codes: Sequence[str]) -> tuple[AspectRow, ...]:
    by_day: dict[date, dict[bool, Any]] = {}
    for row in rows:
        by_day.setdefault(row.date, {})[bool(row.voted_up)] = row
    return tuple(
        AspectRow(
            date=day,
            aspect=code,
            neg_mentions=int(getattr(votes[False], code)),
            neg_scored=int(votes[False].scored),
            pos_mentions=int(getattr(votes[True], code)),
            pos_scored=int(votes[True].scored),
        )
        for day, votes in sorted(by_day.items())
        for code in sorted(codes)
    )


# The replay.


class Replay:
    """The product's code on one date at a time."""

    def __init__(self, dates: Dates, config: CausalConfig) -> None:
        self._config = config
        self._games = {g.appid: g for g in dates.games}
        self._last = max(d.date for g in dates.games for d in g.days)
        self._updates = {
            appid: [Patch(f"{appid}-{day}", appid, day) for day in days]
            for appid, days in dates.updates.items()
        }
        priced = [d.date for g in dates.games for d in g.days if d.discount is not None]
        self._inputs = EffectInputs(
            series={
                g.appid: from_counts(
                    g.appid,
                    g.days[0].date,
                    self._last,
                    {d.date: (d.positives, d.totals) for d in g.days},
                    missing_is_zero=True,
                )
                for g in dates.games
            },
            established={},
            aspects={},
            donors=series_from_seed(SEED_PATH),
            games={
                g.appid: GameInfo(g.appid, tuple(g.genres), g.role.value)
                for g in (*load_games(GAMES_FILE), *dates.own)
            },
            patches=self._updates,
            sale_days=sale_days(CALENDAR_PATH),
            discounts={
                g.appid: frozenset(d.date for d in g.days if d.discount) for g in dates.games
            },
            discounts_known_from=min(priced, default=self._last + timedelta(days=1)),
            last_complete_day=self._last,
        )

    def verdict(self, case: DateCase) -> Verdict:
        """What the site would open the report with, had the case's update come out that day."""
        return self.judge(case)[0]

    def judge(self, case: DateCase) -> tuple[Verdict, bool]:
        """The verdict, and whether the rule before ADR-030 named the update: its gate on the
        estimate alone, at the longest horizon that has one."""
        updates = list(self._updates.get(case.appid, ()))
        if case.hides is not None:
            hidden = next(b for b in bundle_patches(updates) if b.start == case.hides)
            updates = [p for p in updates if p.patch_id not in hidden.patch_ids]
        if case.group != "update":
            updates.append(Patch(PRETEND, case.appid, case.start))
        bundles = bundle_patches(updates)
        bundle = next((b for b in bundles if b.start == case.start), None)
        if bundle is None:
            raise ValueError("no update starts on this date")
        rows = estimate_bundle(
            bundle,
            replace(self._inputs, patches={**self._inputs.patches, case.appid: updates}),
            outcomes={POSITIVE_SHARE},
        )
        if not rows:
            raise ValueError("the days after this date aren't in the data")
        bundle_of = {patch_id: b.bundle_id for b in bundles for patch_id in b.patch_ids}
        game = replace(
            self._games[case.appid],
            patches=tuple(_post(p, bundle_of[p.patch_id]) for p in updates),
            estimates=tuple(_stored(row) for row in rows),
        )
        tonight = Bundle(0, self._last + timedelta(days=1), self._config, (game,))
        return bundle_verdicts(tonight)[bundle.bundle_id], self._old_rule(rows)

    def _old_rule(self, rows: Sequence[Estimate]) -> bool:
        usable = [r for r in rows if r.method == self._config.default_method and r.sample == "all"
                  and r.effect is not None]  # fmt: skip
        if not usable:
            return False
        return causal_gate(_stored(max(usable, key=lambda r: r.horizon)), self._config).allowed


def _post(patch: Patch, bundle_id: str) -> PatchRow:
    return PatchRow(
        patch_id=patch.patch_id,
        gid=patch.patch_id,
        published_at=datetime.combine(patch.day, time(12), UTC),
        day=patch.day,
        title="Update",
        patch_type="patch",
        bundle_id=bundle_id,
    )


def _stored(row: Estimate) -> StoredEstimate:
    """As the nightly job stores and reads it back."""
    shared = StoredEstimate.__dataclass_fields__.keys() & Estimate.__dataclass_fields__.keys()
    return StoredEstimate(
        **{name: getattr(row, name) for name in shared},
        run_id=0,
        computed_at=datetime.combine(date.min, time(), UTC),
    )


def open_replay(folder: Path = DATES_DIR) -> Replay:
    return Replay(read_dates(folder), read_causal_config())


_replay: Replay | None = None  # each process's own


def _open(folder: Path) -> None:
    global _replay
    _replay = open_replay(folder)


def _outcome(case: DateCase) -> Outcome:
    if _replay is None:
        raise RuntimeError("the process has no dates loaded")
    try:
        verdict, old_rule = _replay.judge(case)
        return Outcome(case, verdict.level, verdict=verdict, old_rule=old_rule)
    except Exception as error:  # a broken date is a failed one, never a missing one
        return Outcome(case, None, f"{type(error).__name__}: {error}"[:200])


def levels_file(outcomes: Sequence[Outcome], *, commit: str) -> str:
    """Every date's level as JSON, to compare two versions or two machines date by date."""
    rows = [
        {
            "group": o.case.group,
            "appid": o.case.appid,
            "start": o.case.start.isoformat(),
            "hides": o.case.hides.isoformat() if o.case.hides else None,
            "level": o.level,
            "error": o.error,
        }
        for o in outcomes
    ]
    lines = ",\n".join(json.dumps(row) for row in rows)
    return f'{{"commit": {json.dumps(commit)}, "levels": [\n{lines}\n]}}\n'


def replay_all(
    folder: Path, cases: Sequence[DateCase] | None = None, *, workers: int
) -> list[Outcome]:
    """Every case's level, in order (`cases` defaults to all of the folder's)."""
    if cases is None:
        cases = read_dates(folder).cases
    if workers == 1:
        _open(folder)
        return [_outcome(case) for case in cases]
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(folder,)) as pool:
        return list(pool.map(_outcome, cases, chunksize=8))
