"""The test on new games: what is decided before their reviews are counted.

The verdict rules (ADR-030) were chosen on the 15 followed games and all their updates, so those
games can't say how the rules do elsewhere. Here the rules meet games they have never seen, once.

`evals/newgames/` is written in two commits. The first one, before any count is downloaded:
- games.yaml   the games: best-sellers of December 2026 that PatchPulse doesn't follow
- updates.csv  the days their own Steam posts name an update (`ingest/patches.py`), and those of the
               comparison games
- events.csv   their free days, new prices and free-to-play launches (`ingest/events.py`)
- cases.csv    the dates to judge, drawn here from the update list: nobody picks one
- marks.yaml   what the rules must reach, and what follows from each result
- lock.sha256  the SHA-256 of those files and of every rule
The second one adds what came after:
- daily.parquet      reviews per game and day, and the positive ones
- levels.parquet     every date's verdict
- cause-list.csv     the updates whose cause a reader looks up, without the verdicts
- cause-answers.csv  what they found, with links
The commits' order on GitHub shows that the rules and the marks came first; the lock, that neither
changed in between.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from patchpulse.causal.awards import after_awards, is_awards_day
from patchpulse.causal.bundles import Patch, bundle_patches
from patchpulse.causal.config import CAUSAL_CONFIG_PATH
from patchpulse.causal.seeds import CALENDAR_PATH, SEED_PATH
from patchpulse.evals.frozen import DATES_DIR
from patchpulse.evals.verdict_dates import GAMES_NAME, GROUPS, DateCase, read_updates
from patchpulse.ingest.events import Announcement, GameEvent, find_events, join_events
from patchpulse.ingest.games import GAMES_FILE, Game, load_games
from patchpulse.ingest.models import NewsItem
from patchpulse.ingest.patches import OFFICIAL_FEED, classify
from patchpulse.pipeline.donor_history import merge_files

FOLDER = Path("evals") / "newgames"
COUNTS, LOCK = "daily.parquet", "lock.sha256"
LEVELS, CAUSE_LIST, ANSWERS = "levels.parquet", "cause-list.csv", "cause-answers.csv"
BEFORE_COUNTS = (GAMES_NAME, "updates.csv", "events.csv", "cases.csv", "marks.yaml")
# The code that runs the test. A bug in it may be fixed after the lock: the report names the file.
HARNESS = tuple(
    Path("src/patchpulse/evals") / name
    for name in ("verdict_dates.py", "new_games.py", "new_games_marks.py", "new_games_cli.py")
)

LAST_DAY = date(2026, 12, 25)
WEEKS_BEFORE, DAYS_AFTER = timedelta(days=28), timedelta(days=6)  # what an update's estimate needs
CLEAR_BEFORE = timedelta(days=7)  # no real update this long before a pretend one
QUIET_A_GAME, AWARDS_A_GAME = 200, 40
LATE_DAYS = (4, 6, 8, 10)  # how long before a hidden update the pretend one is put
SEED = 20261226
ONE_DAY = timedelta(days=1)


# From the studios' posts.


def updates_said(appid: int, posts: Iterable[NewsItem]) -> tuple[date, ...]:
    """The days an update came out, as the nightly job reads them."""
    found = set()
    for post in posts:
        result = classify(post)
        if post.appid == appid and result.is_treatment_candidate:
            found.add(result.release_day or post.published_at.date())
    return tuple(sorted(found))


def events_said(name: str, posts: Iterable[NewsItem]) -> tuple[GameEvent, ...]:
    """What else happened to the game, as its posts say together."""
    said = []
    for post in sorted(posts, key=lambda p: (p.published_at, p.gid)):
        day = post.published_at.date()
        events = find_events(post.title, post.contents, posted=day, game=name)
        if post.feedname == OFFICIAL_FEED and events:
            said.append(Announcement(day, events, post.gid))
    return join_events(said)


def write_said(posts_file: Path, folder: Path = FOLDER, known: Path = DATES_DIR) -> tuple[int, int]:
    """updates.csv and events.csv from the games' posts: a JSON object with, per appid, the items
    of Steam's GetNewsForApp. The comparison games' updates are those of the frozen dates."""
    _refuse_once_counted(folder)
    raw = json.loads(posts_file.read_text(encoding="utf-8"))
    days = read_updates(known)
    updates = {
        g.appid: days[g.appid] for g in load_games(GAMES_FILE) if g.donor and g.appid in days
    }
    events: dict[int, tuple[GameEvent, ...]] = {}
    for game in load_games(folder / GAMES_NAME):
        posts = [NewsItem.from_steam(item) for item in raw[str(game.appid)]]
        updates[game.appid] = updates_said(game.appid, posts)
        events[game.appid] = events_said(game.name, posts)
    said = [(appid, day) for appid in sorted(updates) for day in updates[appid]]
    beside = [(a, e.kind.value, e.first, e.last, e.gid) for a in sorted(events) for e in events[a]]
    for name, columns, rows in (
        ("updates.csv", ["appid", "date"], said),
        ("events.csv", ["appid", "kind", "first", "last", "gid"], beside),
    ):
        table = pd.DataFrame(rows, columns=columns)
        table.to_csv(folder / name, index=False, lineterminator="\n")
    return len(said), len(beside)


# The dates.


def draw(game: Game, updates: Sequence[date]) -> list[DateCase]:
    """A game's dates: every real update with enough days around it, and pretend ones where none
    should be named. Drawn from the update list alone, with a seed of the game's own."""
    rng = np.random.default_rng([SEED, game.appid])
    first, last = game.backfill_start + WEEKS_BEFORE, LAST_DAY - DAYS_AFTER
    patches = [Patch(day.isoformat(), game.appid, day) for day in updates]
    bundles = [b for b in bundle_patches(patches) if first <= b.start <= last]
    cases = [DateCase("update", game.appid, b.start) for b in bundles]

    days = [first + ONE_DAY * k for k in range((last - first).days + 1)]
    free = [d for d in days if not any(d - CLEAR_BEFORE <= u <= d + DAYS_AFTER for u in updates)]
    quiet = _sample(rng, free, QUIET_A_GAME)
    near = [d for d in free if d not in quiet and (is_awards_day(d) or after_awards(d))]
    cases += [DateCase("quiet", game.appid, d) for d in sorted(quiet)]
    cases += [DateCase("awards", game.appid, d) for d in sorted(_sample(rng, near, AWARDS_A_GAME))]

    for bundle in bundles:
        others = [p.day for p in patches if p.patch_id not in bundle.patch_ids]
        for shift in LATE_DAYS:
            start = bundle.start - ONE_DAY * shift
            crossed = any(start - CLEAR_BEFORE <= day < bundle.start for day in others)
            if bundle.start - ONE_DAY * max(LATE_DAYS) >= first and not crossed:
                cases.append(DateCase("late", game.appid, start, hides=bundle.start))
    return cases


def _sample(rng: np.random.Generator, days: Sequence[date], most: int) -> set[date]:
    return {days[i] for i in rng.permutation(len(days))[:most]}


def draw_folder(folder: Path = FOLDER) -> list[DateCase]:
    """Every game's dates, in the order of cases.csv."""
    updates = read_updates(folder)
    cases = [
        case
        for game in load_games(folder / GAMES_NAME)
        for case in draw(game, updates.get(game.appid, ()))
    ]

    def order(case: DateCase) -> tuple[int, int, date, date]:
        return GROUPS.index(case.group), case.appid, case.start, case.hides or case.start

    return sorted(cases, key=order)


def write_cases(folder: Path = FOLDER) -> int:
    _refuse_once_counted(folder)
    cases = draw_folder(folder)
    table = pd.DataFrame(
        [(c.group, c.appid, c.start, c.hides) for c in cases],
        columns=["group", "appid", "start", "hides"],
    )
    table.to_csv(folder / "cases.csv", index=False, lineterminator="\n")
    return len(cases)


def _refuse_once_counted(folder: Path) -> None:
    if (folder / COUNTS).exists():
        raise ValueError(f"the reviews are already counted ({folder / COUNTS}): the games, the "
                         "dates and the marks stay as they are")  # fmt: skip


# The lock.


def rule_paths() -> list[Path]:
    source = Path("src") / "patchpulse"
    return [
        *sorted((source / "agent").glob("*.py")),
        *sorted((source / "causal").glob("*.py")),
        source / "ingest" / "events.py",
        source / "ingest" / "patches.py",
        CAUSAL_CONFIG_PATH,
        GAMES_FILE,  # which games are compared with
        CALENDAR_PATH,
        SEED_PATH,
        *(FOLDER / name for name in BEFORE_COUNTS),
    ]


def locked_paths() -> list[Path]:
    return [*rule_paths(), *HARNESS]


def _digests(paths: Iterable[Path]) -> dict[str, str]:
    return {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"
        for p in paths
    }


def lock() -> int:
    """Writes the lock; returns how many files it covers."""
    _refuse_once_counted(FOLDER)
    digests = _digests(locked_paths())
    missing = [name for name, digest in digests.items() if digest == "missing"]
    if missing:
        raise ValueError(f"can't lock: missing {', '.join(missing)}")
    text = "".join(f"{digest}  {name}\n" for name, digest in digests.items())
    (FOLDER / LOCK).write_text(text, encoding="utf-8", newline="\n")
    return len(digests)


def require_locked() -> list[str]:
    """Raises when a rule, a date or a mark changed since the lock. Returns the files that run the
    test and did change, for the report to name."""
    path = FOLDER / LOCK
    if not path.is_file():
        raise ValueError(f"nothing is locked: {path} is missing")
    then: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        then[name] = digest
    now = _digests(locked_paths())
    changed = sorted(name for name in then.keys() | now.keys() if then.get(name) != now.get(name))
    harness = {p.as_posix() for p in HARNESS}
    rules = [name for name in changed if name not in harness]
    if rules:
        raise ValueError(f"changed since the lock, so this test can't be run: {', '.join(rules)}")
    return changed


# The counts.


def download_plan() -> list[str]:
    """GITHUB_OUTPUT lines: the last day and one job a game, the longest history first, so that the
    20 jobs GitHub runs at once end together. No job once the counts are there: a rebase pushes the
    games' file again."""
    games = sorted(load_games(FOLDER / GAMES_NAME), key=lambda g: (g.backfill_start, g.appid))
    counted = (FOLDER / COUNTS).exists()
    matrix = [
        {"appid": g.appid, "first": g.backfill_start.isoformat()} for g in games if not counted
    ]
    return [f"last_day={LAST_DAY.isoformat()}", f"matrix={json.dumps(matrix)}"]


def merge_counts(directory: Path, games: Sequence[Game], last: date) -> pd.DataFrame:
    """Every game's day once, from the download's files; raises naming every gap."""
    rows = merge_files(directory, games, last, prefix="counts")
    return pd.DataFrame(
        [(r.appid, r.day, r.positive, r.positive + r.negative) for r in rows],
        columns=["appid", "date", "positives", "reviews"],
    )


def write_counts(directory: Path, out: Path) -> int:
    daily = merge_counts(directory, load_games(FOLDER / GAMES_NAME), LAST_DAY)
    whole = {"appid": "int32", "positives": "int32", "reviews": "int32"}
    daily.astype(whole).to_parquet(out, index=False, compression="zstd")
    return len(daily)


def busy_enough(daily: pd.DataFrame, least: int) -> set[int]:
    """The games whose median day has at least `least` reviews."""
    median = daily.groupby("appid")["reviews"].median()
    return {int(appid) for appid in median.index[median >= least]}
