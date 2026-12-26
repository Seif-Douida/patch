"""`patchpulse-evals new-games STEP`: the test on new games, step by step.

Before the download: `posts FILE` (updates.csv and events.csv, read in the games' own Steam posts),
`draw` (cases.csv), then `lock`. On GitHub (.github/workflows/new-games.yml):
`plan`, one download a game, then `merge DIR`. After it: `run`, once, then `report`, again when the
causes have been read.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

from patchpulse.evals.new_games import (
    ANSWERS,
    CAUSE_LIST,
    COUNTS,
    FOLDER,
    LEVELS,
    busy_enough,
    download_plan,
    lock,
    require_locked,
    write_cases,
    write_counts,
    write_said,
)
from patchpulse.evals.new_games_marks import (
    Cause,
    cause,
    hidden_list,
    judge,
    levels_table,
    read_new_marks,
    render_report,
)
from patchpulse.evals.verdict_dates import GAMES_NAME, read_cases, replay_all
from patchpulse.ingest.games import load_games

REPORT = Path("reports/evals/new-games.md")
STEPS = ("posts", "draw", "lock", "plan", "merge", "run", "report")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("source", type=Path, nargs="?",
                        help="posts: the JSON file; merge: the files' folder")  # fmt: skip
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="run: processes (default: one a core, 4 at most)")  # fmt: skip


def run(args: argparse.Namespace) -> int:
    if args.step in ("posts", "merge") and args.source is None:
        raise ValueError(f"{args.step} needs the path to read")
    if args.step == "posts":
        updates, events = write_said(args.source)
        print(f"{updates:,} update days and {events} events in {FOLDER}")
    elif args.step == "draw":
        print(f"{write_cases():,} dates in {FOLDER / 'cases.csv'}")
    elif args.step == "lock":
        print(f"{lock()} files locked in {FOLDER}")
    elif args.step == "plan":
        if not (FOLDER / COUNTS).exists():
            require_locked()
        print("\n".join(download_plan()))
    elif args.step == "merge":
        print(f"{write_counts(args.source, FOLDER / COUNTS):,} days in {FOLDER / COUNTS}")
    elif args.step == "run":
        _run(args.workers)
    else:
        _report()
    return 0


def _names() -> dict[int, str]:
    return {g.appid: g.name for g in load_games(FOLDER / GAMES_NAME)}


def _kept() -> set[int]:
    """The games with enough reviews, decided on the number of reviews alone."""
    path = FOLDER / COUNTS
    if not path.is_file():
        raise ValueError(f"the reviews aren't counted yet: {path} is missing")
    return busy_enough(pd.read_parquet(path), read_new_marks().reviews_a_day)


def _run(workers: int) -> None:
    require_locked()
    if (FOLDER / LEVELS).exists():
        raise ValueError(f"the test is already read ({FOLDER / LEVELS}): these games are spent")
    kept = _kept()
    cases = [c for c in read_cases(FOLDER) if c.appid in kept]
    began = time.monotonic()
    levels = levels_table(replay_all(FOLDER, cases, workers=workers))
    levels.to_parquet(FOLDER / LEVELS, index=False, compression="zstd")
    hidden_list(levels, _names()).reader.to_csv(
        FOLDER / CAUSE_LIST, index=False, lineterminator="\n"
    )
    minutes = (time.monotonic() - began) / 60
    print(f"{len(levels):,} dates of {len(kept)} games in {minutes:.1f} min")
    for row in judge(levels, read_new_marks()):
        print(f"{'passed' if row.ok else 'FAILED'}: {row.label}: {row.found} ({row.limit})")


def _report() -> None:
    changed = require_locked()
    if not (FOLDER / LEVELS).is_file():
        raise ValueError(f"nothing to report: {FOLDER / LEVELS} is missing, `run` writes it")
    levels, names = pd.read_parquet(FOLDER / LEVELS), _names()
    read: Cause | None = None
    others: Cause | None = None
    if (FOLDER / ANSWERS).is_file():
        answers = pd.read_csv(FOLDER / ANSWERS, dtype=str, keep_default_na=False)
        answers["id"] = answers["id"].astype(int)
        key = hidden_list(levels, names).key
        read, others = cause(key, answers), cause(key, answers, of_named=False)
    kept = _kept()
    text = render_report(
        levels,
        read_new_marks(),
        names,
        read=read,
        others=others,
        dropped=[name for appid, name in names.items() if appid not in kept],
        changed=changed,
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{REPORT} written")
