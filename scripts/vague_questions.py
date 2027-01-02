"""How often Ask finds a clear change inside a vague question's days, with real and pretend updates.

Run from the repo root (about a minute):

    uv run python scripts/vague_questions.py

"Why did reviews drop in October?" names a month. When the month shows no clear change and an update
inside it does, Ask answers for that update's days (agent/focus.py). Looking at several updates
gives chance more tries, so this asks about every month of our games, its first two weeks and its
last, through the product's own code: with the updates that came out, and with pretend ones on days
without any (evals/dates/). Counts only: no review text, no model, no database. It writes
reports/evals/vague-questions.md. Run it again when the rule, the verdict's rules or the dates
change.
"""

from __future__ import annotations

import sys
from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from patchpulse.agent.bundle import Bundle
from patchpulse.agent.evidence import BASELINE_DAYS, Scope
from patchpulse.agent.focus import WEEK_DAYS, focused
from patchpulse.agent.store import scope_verdict, shown_scopes
from patchpulse.agent.tools import Tools, Trace
from patchpulse.agent.verdict import VERDICT_VERSION
from patchpulse.causal.awards import first_day_before
from patchpulse.causal.config import read_causal_config
from patchpulse.evals.verdict_dates import Dates, Replay, read_dates

SEED = 20270101
# What the scope step took for "in October", "early" and "late" in the golden incidents.
KINDS = {"the whole month": (1, 31), "day 1 to 14": (1, 14), "day 17 to the end": (17, 31)}
DRAWS = 4  # sets of pretend updates a question without an update is asked with
WORKERS = 4
RESAMPLES = 2_000
MOST_PRETEND = 0.10  # the marks, written down before the first measurement
LEAST_RATIO = 2.0
REPORT = Path("reports/evals/vague-questions.md")


@dataclass(frozen=True)
class Question:
    appid: int
    kind: str
    first: date
    last: date


@dataclass(frozen=True)
class Found:
    question: Question
    pretend: bool
    moved: bool  # answered for an update's days, with a clear change


def questions(appid: int, first: date, last: date) -> Iterator[Question]:
    """Every month of the data, in each of the ways to ask about it, with a week before it."""
    year, month = first.year, first.month
    while date(year, month, 1) <= last:
        end = monthrange(year, month)[1]
        for kind, (start, stop) in KINDS.items():
            days = date(year, month, start), date(year, month, min(stop, end))
            if (days[0] - first).days >= WEEK_DAYS and days[1] <= last:
                yield Question(appid, kind, *days)
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)


def scope_of(question: Question, bundle: Bundle) -> Scope:
    """The question's days as the agent takes them, no update named."""
    start = question.first
    earliest = bundle.games[0].days[0].date
    return Scope(
        appid=question.appid,
        window=(start, question.last),
        baseline=(
            max(earliest, first_day_before(start, BASELINE_DAYS)),
            start - timedelta(days=1),
        ),
        start=start,
        bundle_id=None,
        horizon=None,
        patch=None,
    )


def updates_in(question: Question, bundle: Bundle) -> int:
    pages = shown_scopes(bundle).values()
    return sum(question.first <= page.start <= question.last for page in pages)


def draw(days: Sequence[date], wanted: int, rng: np.random.Generator) -> list[date]:
    """Up to `wanted` of the days, a week apart or more."""
    kept: list[date] = []
    for i in rng.permutation(len(days)):
        if len(kept) < wanted and all(abs((days[i] - k).days) >= WEEK_DAYS for k in kept):
            kept.append(days[i])
    return sorted(kept)


_dates: Dates | None = None  # each process's own


def _open() -> None:
    global _dates
    _dates = read_dates()


def _counts(appid: int) -> list[tuple[str, int]]:
    """How many updates each question that has any has."""
    if _dates is None:
        raise RuntimeError("the process has no dates loaded")
    bundle = Replay(_dates, read_causal_config()).game(appid)
    days = bundle.games[0].days
    asked = questions(appid, days[0].date, days[-1].date)
    return [(q.kind, n) for q in asked if (n := updates_in(q, bundle))]


def _ask(job: tuple[int, int, int, Mapping[str, Sequence[int]]]) -> list[Found]:
    """Part `part` of `parts` of a game's questions that show no clear change themselves."""
    appid, part, parts, counts = job
    if _dates is None:
        raise RuntimeError("the process has no dates loaded")
    replay = Replay(_dates, read_causal_config())
    bundle = replay.game(appid)
    days = bundle.games[0].days
    quiet = [c.start for c in _dates.cases if c.group == "quiet" and c.appid == appid]
    tools = Tools(bundle, Trace(run="vague"))
    found = []
    for number, question in enumerate(questions(appid, days[0].date, days[-1].date)):
        if number % parts != part:
            continue
        scope = scope_of(question, bundle)
        if scope_verdict(tools, scope).level != "none":
            continue
        if updates_in(question, bundle):
            found.append(Found(question, False, focused(bundle, scope).asked is not None))
            continue
        free = [d for d in quiet if question.first <= d <= question.last]
        rng = np.random.default_rng([SEED, appid, number])
        for _ in range(DRAWS if free else 0):
            pretend = draw(free, int(rng.choice(counts[question.kind])), rng)
            moved = focused(replay.game(appid, pretend), scope).asked is not None
            found.append(Found(question, True, moved))
    return found


def measure() -> list[Found]:
    appids = [g.appid for g in read_dates().games]
    parts = 3
    with ProcessPoolExecutor(WORKERS, initializer=_open) as pool:
        counts: defaultdict[str, list[int]] = defaultdict(list)
        for game in pool.map(_counts, appids):
            for kind, n in game:
                counts[kind].append(n)
        jobs = [(a, part, parts, dict(counts)) for a in appids for part in range(parts)]
        return [f for some in pool.map(_ask, jobs) for f in some]


def share(found: Sequence[Found]) -> float:
    return sum(f.moved for f in found) / len(found) if found else 0.0


def same_games(real: Sequence[Found], pretend: Sequence[Found]) -> tuple[float, float]:
    """Both shares over the games that have both kinds of question, each game counting in the
    second as much as it does in the first."""
    asked, chance = Counter(f.question.appid for f in real), defaultdict(list)
    for f in pretend:
        chance[f.question.appid].append(f)
    both = [appid for appid in asked if appid in chance]
    total = sum(asked[a] for a in both)
    if not total:
        return 0.0, 0.0
    mine = [f for f in real if f.question.appid in both]
    return share(mine), sum(asked[a] * share(chance[a]) for a in both) / total


def share_range(found: Sequence[Found]) -> tuple[float, float]:
    """A 95% range. Questions about one game and month move together, so it draws whole months
    again."""
    months: defaultdict[tuple[int, int, int], list[bool]] = defaultdict(list)
    for f in found:
        months[(f.question.appid, f.question.first.year, f.question.first.month)].append(f.moved)
    moved = np.array([sum(m) for m in months.values()])
    total = np.array([len(m) for m in months.values()])
    drawn = np.random.default_rng(SEED).integers(0, len(moved), (RESAMPLES, len(moved)))
    low, high = np.percentile(moved[drawn].sum(1) / total[drawn].sum(1), [2.5, 97.5])
    return float(low), float(high)


def _row(name: str, real: Sequence[Found], pretend: Sequence[Found]) -> str:
    cells = []
    for mine in (real, pretend):
        cells += [f"{len(mine):,}", f"{100 * share(mine):.1f}%" if mine else ""]
    return f"| {name} | " + " | ".join(cells) + " |"


def report(found: Sequence[Found], names: Mapping[int, str]) -> str:
    real, pretend = ([f for f in found if f.pretend is p] for p in (False, True))
    alike = same_games(real, pretend)
    ranges = [share_range(real), share_range(pretend)]
    times = [a / b if b else float("inf") for a, b in ((share(real), share(pretend)), alike)]
    head = "| | With its updates | Moved | With pretend ones | Moved |"
    marks = [
        (f"Pretend updates move at most {MOST_PRETEND:.0%}", share(pretend) <= MOST_PRETEND,
         f"{share(pretend):.1%}"),
        (f"Real ones move at least {LEAST_RATIO:.0f} times as many", times[0] >= LEAST_RATIO,
         f"{times[0]:.1f} times"),
    ]  # fmt: skip
    lines = [
        "# How often Ask finds a change inside a vague question's days",
        "",
        f"Made by `scripts/vague_questions.py`, with the verdict rules {VERDICT_VERSION} and seed "
        f'{SEED}. "Why did reviews drop in October?" names a month. When the month shows no clear '
        "change and the page of an update inside it does, Ask answers for that update's days. "
        "Several updates give chance several tries, so we asked about every month of our 15 games "
        "that shows no clear change, once with the updates that came out and once with pretend "
        "updates on days when nothing did.",
        "",
        head,
        "|---|---|---|---|---|",
        *(
            _row(kind, *([f for f in some if f.question.kind == kind] for some in (real, pretend)))
            for kind in KINDS
        ),
        _row("All", real, pretend),
        "| 95% range | | "
        + " | | ".join(f"{100 * low:.1f}% to {100 * high:.1f}%" for low, high in ranges)
        + " |",
        "",
        "| Mark, written down before the first measurement | Result | |",
        "|---|---|---|",
        *(f"| {mark} | {result} | {'pass' if ok else 'FAIL'} |" for mark, ok, result in marks),
        "",
        f"The two groups don't hold the same games: one with an update every week has few days "
        f"without any. With each game weighing the same in both, it is {alike[0]:.1%} against "
        f"{alike[1]:.1%}, or {times[1]:.1f} times."
        + (
            " Counted that way the second mark is missed; it was written without saying how to "
            "weigh the games."
            if times[1] < LEAST_RATIO <= times[0]
            else ""
        ),
        "",
        "## Game by game",
        "",
        head,
        "|---|---|---|---|---|",
    ]
    asked = Counter(f.question.appid for f in real)
    for appid, _ in asked.most_common():
        some = [[f for f in group if f.question.appid == appid] for group in (real, pretend)]
        lines.append(_row(names[appid], *some))
    lines += [
        "",
        "## What to know",
        "",
        "- **Not held out.** These are the 15 games the verdict's rules were chosen on.",
        "- Every change Ask finds this way is one the update's own page already shows. The rule "
        "adds no verdict, it only points to one.",
        "- A change after a pretend update isn't always wrong: the share did move, and something "
        "we don't follow can have happened. An answer names no cause either way.",
        f"- Each question without an update was asked {DRAWS} times, with as many pretend updates "
        "as a question of its kind has real ones, at least a week apart.",
        "- A change that no update started, such as a sale's, is found only when the days asked "
        "about show it.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    found = measure()
    names = {g.appid: g.name for g in read_dates().games}
    REPORT.write_text(report(found, names), encoding="utf-8", newline="\n")
    print(f"{REPORT} written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
