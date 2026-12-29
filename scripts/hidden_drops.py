"""How often a report calls a clear change, by the size of a drop we hid in ordinary days.

Run from the repo root, with the levels `patchpulse-evals verdict-dates --out levels.json` wrote
(or the `verdict-levels` file of main's last eval-gate run on GitHub):

    uv run python scripts/hidden_drops.py levels.json

It draws days without an update from evals/dates/, turns positive reviews into negative ones from
that day on until the share is down by a known number of points, and puts each day through the
product's own code, as the verdict check does (ADR-031). Counts only: no review text, no model, no
database. It writes reports/evals/hidden-drops.md and the numbers the site's "How we know" page
shows, web/lib/hiddenDrops.json. Run it again when the verdict's rules or the dates change.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from patchpulse.agent.bundle import GameData
from patchpulse.agent.verdict import CLEAR_LEVELS, VERDICT_VERSION
from patchpulse.causal.config import read_causal_config
from patchpulse.evals.verdict_dates import DateCase, Dates, Replay, read_dates

SEED = 20261227
SIZES = (2, 5, 10, 20)  # points
DAYS = 14  # a drop lasts as long as the longest report looks
SAMPLE = 1_000  # days, of the 7,358 without an update; each takes every size
WORKERS = 4
RESAMPLES = 2_000
TYPICAL = 10  # points: the drop the site compares the games on
MIN_DAYS = 30  # of a game, for that
LEVELS = ("clear", "back", "none", "no_data")
REPORT = Path("reports/evals/hidden-drops.md")
SITE = Path("web/lib/hiddenDrops.json")


@dataclass(frozen=True)
class Found:
    appid: int
    day: date
    size: int
    level: str
    fell: bool
    dated: bool  # with the day it started
    off: int  # days between that and the real one

    @property
    def clear(self) -> bool:
        return self.level in CLEAR_LEVELS


def hide(game: GameData, first: date, size: int, rng: np.random.Generator) -> GameData:
    """The game with its share `size` points lower for DAYS days: each positive review turns
    negative with the same chance, whatever its author's playtime."""
    last = first + timedelta(days=DAYS - 1)
    chance = {
        d.date: min(1.0, size / 100 * d.totals / d.positives)
        for d in game.days
        if first <= d.date <= last and d.positives
    }
    lost: defaultdict[date, int] = defaultdict(int)
    buckets = []
    for bucket in game.buckets:
        if bucket.date in chance:
            turned = int(rng.binomial(bucket.positives, chance[bucket.date]))
            lost[bucket.date] += turned
            bucket = replace(bucket, positives=bucket.positives - turned)
        buckets.append(bucket)
    days = tuple(replace(d, positives=d.positives - lost[d.date]) for d in game.days)
    return replace(game, days=days, buckets=tuple(buckets))


_dates: Dates | None = None  # each process's own


def _open() -> None:
    global _dates
    _dates = read_dates()


def _look(job: tuple[int, DateCase, int]) -> Found:
    number, case, size = job
    if _dates is None:
        raise RuntimeError("the process has no dates loaded")
    game = next(g for g in _dates.games if g.appid == case.appid)
    hidden = hide(game, case.start, size, np.random.default_rng([SEED, number, size]))
    games = tuple(hidden if g is game else g for g in _dates.games)
    verdict = Replay(replace(_dates, games=games), read_causal_config()).verdict(case)
    before, after = verdict.before, verdict.after
    fell = before is not None and after is not None and after < before
    first, last = verdict.start_first, verdict.start_last
    dated = first is not None and last is not None
    off = 0
    if first is not None and last is not None:
        off = max(0, (first - case.start).days, (case.start - last).days)
    return Found(
        case.appid,
        case.start,
        size,
        verdict.level,
        fell,
        dated,
        off,
    )


def measure(sample: int) -> list[Found]:
    quiet = [c for c in read_dates().cases if c.group == "quiet"]
    drawn = sorted(np.random.default_rng(SEED).permutation(len(quiet))[:sample].tolist())
    jobs = [(number, quiet[number], size) for number in drawn for size in SIZES]
    with ProcessPoolExecutor(WORKERS, initializer=_open) as pool:
        return list(pool.map(_look, jobs, chunksize=8))


def share_range(found: Sequence[Found]) -> tuple[float, float]:
    """A 95% range of the share called clear. Days of one game and month move together, so it
    draws whole months again."""
    months: defaultdict[tuple[int, int, int], list[bool]] = defaultdict(list)
    for f in found:
        months[(f.appid, f.day.year, f.day.month)].append(f.clear)
    clear = np.array([sum(m) for m in months.values()])
    total = np.array([len(m) for m in months.values()])
    drawn = np.random.default_rng(SEED).integers(0, len(clear), (RESAMPLES, len(clear)))
    low, high = np.percentile(clear[drawn].sum(1) / total[drawn].sum(1), [2.5, 97.5])
    return float(low), float(high)


def levels_of(path: Path) -> dict[str, Counter[str]]:
    """How many dates of each group got each level, from the verdict check's own run."""
    groups: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in json.loads(path.read_text(encoding="utf-8"))["levels"]:
        groups[row["group"]][row["level"]] += 1
    return dict(groups)


def site_numbers(
    found: Sequence[Found], levels: dict[str, Counter[str]], names: Mapping[int, str]
) -> dict[str, Any]:
    """What the page shows. Its test compares the counts with evals/thresholds.yaml's."""
    quiet, updates = levels["quiet"], levels["update"]
    checked = Counter(f.appid for f in found if f.size == TYPICAL)
    clear = Counter(f.appid for f in found if f.size == TYPICAL and f.clear)
    games: list[dict[str, Any]] = [
        {"name": names[appid], "points": TYPICAL, "checked": days, "clear": clear[appid]}
        for appid, days in checked.items()
        if days >= MIN_DAYS
    ]
    return {
        "verdict_version": VERDICT_VERSION,
        "dates": sum(group.total() for group in levels.values()),
        "ordinary_days": {"checked": quiet.total(), "clear": sum(quiet[k] for k in CLEAR_LEVELS)},
        "drops": [
            {"points": size, "checked": len(mine), "clear": sum(f.clear for f in mine)}
            for size in SIZES
            if (mine := [f for f in found if f.size == size])
        ],
        "games": sorted(games, key=lambda g: -g["clear"] / g["checked"]),  # best seen first
        "updates": {"checked": updates.total(), **{level: updates[level] for level in LEVELS}},
    }


def _percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "none"


def report(found: Sequence[Found], numbers: dict[str, Any], names: Mapping[int, str]) -> str:
    ordinary, updates = numbers["ordinary_days"], numbers["updates"]
    by_size = {size: [f for f in found if f.size == size] for size in SIZES}
    lines = [
        "# How often a report sees a drop we hid",
        "",
        f"Made by `scripts/hidden_drops.py`, with the verdict rules {VERDICT_VERSION} and seed "
        f"{SEED}. We take days of our games on which nothing came out, turn positive reviews into "
        f"negative ones for {DAYS} days until the share is down by a known number of points, and "
        "see what a report would say.",
        "",
        "| Drop we hid | Days | Called a clear change | 95% range | Of these, a rise | "
        "With the day it started | That day right, within 3 days |",
        "|---|---|---|---|---|---|---|",
        f"| none | {ordinary['checked']:,} | "
        f"{100 * ordinary['clear'] / ordinary['checked']:.1f}% | | | | |",
    ]
    for size, mine in by_size.items():
        clear = [f for f in mine if f.clear]
        dated = [f for f in clear if f.fell and f.dated]
        low, high = share_range(mine)
        lines.append(
            f"| {size} points | {len(mine):,} | {_percent(len(clear), len(mine))} | "
            f"{100 * low:.0f}% to {100 * high:.0f}% | {sum(not f.fell for f in clear)} | "
            f"{_percent(len(dated), len(clear))} | "
            f"{_percent(sum(f.off <= 3 for f in dated), len(dated))} |"
        )
    big = SIZES[-1]
    lines += [
        "",
        "## Game by game",
        "",
        f"Why a drop of {big} points goes unseen: the report says it has too few past weeks to "
        "tell, or the game moves that much by itself.",
        "",
        "| Game | Days | " + " | ".join(f"{size} points" for size in SIZES) + " | "
        f"{big} points: not enough data | {big} points: no clear change |",
        "|---|---|" + "---|" * (len(SIZES) + 2),
    ]
    for appid, days in Counter(f.appid for f in by_size[big]).most_common():
        of_game = {size: [f for f in by_size[size] if f.appid == appid] for size in SIZES}
        cells = [_percent(sum(f.clear for f in of_game[size]), days) for size in SIZES]
        cells += [str(sum(f.level == level for f in of_game[big])) for level in ("no_data", "none")]
        lines.append(f"| {names[appid]} | {days} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"## The {updates['checked']} updates",
        "",
        "| Level | Updates |",
        "|---|---|",
        *(f"| {level} | {updates[level]} |" for level in LEVELS),
        "",
        "## What to know",
        "",
        "- **Not held out.** These are the 15 games the rules were chosen on.",
        "- Under 5 points nothing is called clear, by the rule itself. The game's own moves can "
        "still add to a small drop.",
        "- A clear change on an ordinary day isn't always wrong: something we don't follow can "
        "have happened. It still sets how much one change can be trusted.",
        "- A real drop can grow or fade, and brings its own topics and playtimes. These start in "
        "full and stay for two weeks, so they are easier to see.",
        "- Days with too few reviews or past weeks to tell count as not called clear.",
        "- The row without a drop and the updates come from the verdict check "
        "([dates](../../evals/dates/about.yaml)), which runs on every pull request that touches "
        "the rules.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=Path, help="what `patchpulse-evals verdict-dates` wrote")
    parser.add_argument("--sample", type=int, default=SAMPLE, help="ordinary days to draw")
    args = parser.parse_args(argv)
    found = measure(args.sample)
    names = {g.appid: g.name for g in read_dates().games}
    numbers = site_numbers(found, levels_of(args.levels), names)
    REPORT.write_text(report(found, numbers, names), encoding="utf-8", newline="\n")
    SITE.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{REPORT} and {SITE} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
