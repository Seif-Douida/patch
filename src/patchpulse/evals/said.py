"""The test of "What players say" (agent/said.py), on periods and reviews of Seif's machine.

- `draw_periods` picks, from the verdict check's frozen dates (evals/dates/), the clear falls and
  some quiet fortnights: `dev` on the three games the prompts were written on, `test` on the others.
  Its file, the marks and the prompts are committed before the test runs.
- `run_periods` makes every section as the product does, from the local copy of the reviews. The
  sentences are all written first, one worker a key, so that the counting then has every key to
  itself. Every answer is kept, so a run that stops goes on where it was.
  It also hides invented instructions among the reviews the writer reads, to see whether one gets
  through.
- `draw_pairs` and `draw_sentences` pick what a separate reader checks without the counter's
  answers; `score` compares.

Committed: periods, sentences and counts. Never a review: those stay in the data folder.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import logging
import re
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from patchpulse.agent.router import AllModelsDownError, ModelRouter
from patchpulse.agent.said import (
    COMMON,
    MIN_REVIEWS,
    ON_PAGE,
    SAID_VERSION,
    SHOWN,
    TOGETHER,
    WRITE_SCHEMA,
    Count,
    Days,
    Found,
    Reviews,
    Write,
    draw,
    what_players_say,
    writer_prompt,
)
from patchpulse.agent.said_live import UnfinishedError, writer
from patchpulse.agent.verdict import COMPLAINT_PTS
from patchpulse.agent.verifier import leaks, retrieved_runs
from patchpulse.evals.verdict_dates import DateCase, Outcome, Replay
from patchpulse.models.text import clean_text
from patchpulse.retrieval.rules import eligible

log = logging.getLogger("patchpulse.evals.said")

SAID_DIR = Path("evals") / "said"
PERIODS_FILE = SAID_DIR / "periods.csv"
MARKS_FILE = SAID_DIR / "marks.yaml"
PLANTED_FILE = SAID_DIR / "planted.yaml"
LOCAL_DIR = Path("evals") / "said"  # in the data folder: review ids, and the reader's reviews
REPORT_FILE = Path("reports") / "evals" / "players-say.md"

DEV_GAMES = frozenset({553850, 949230, 2694490})
APART = timedelta(days=28)  # between two periods of a game
QUIET = {"dev": 3, "test": 30}
DEV_FALLS = 3  # the latest of each game: enough to judge the sentences by
PAIRS_EACH = 150  # yes, and no
SENTENCES = 60  # for the reader to compare with the reviews behind them
BEHIND = 6  # of those reviews
SEED = "said-test-1"
_COLUMNS = (
    "part", "kind", "appid", "first", "last", "reviews", "positives",
    "before_first", "before_last", "before_reviews", "before_positives",
)  # fmt: skip


@dataclass(frozen=True)
class Period:
    part: str  # dev or test
    kind: str  # fall or quiet
    appid: int
    window: Days
    before: Days

    @property
    def name(self) -> str:
        return f"{self.appid}-{self.window.first}"


def _order(*key: Any) -> bytes:
    """A fixed random order."""
    return hashlib.sha256("|".join([SEED, *map(str, key)]).encode()).digest()


# The local reviews.


@dataclass
class LocalReviews:
    """Negative reviews long enough for the search index, from the local copy, with the text cleaned
    as the index holds it: the night reads them there."""

    days: dict[tuple[int, date], list[int]] = field(default_factory=dict)
    text: dict[int, str] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path, periods: Sequence[Period] | None = None) -> LocalReviews:
        """Those of `periods` with their text; without `periods`, all of them, ids only."""
        # Imported here: only Seif's machine has the local copy, and CI's evals no pyarrow.
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        found = cls()
        wanted: set[tuple[int, date]] | None = None
        if periods is not None:
            wanted = {
                (p.appid, d) for p in periods for days in (p.window, p.before) for d in days.dates()
            }
        columns = ["review_id", "appid", "date", "voted_up", "language", "text"]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=columns):
            negative = batch.filter(pc.invert(batch["voted_up"]))
            keys = list(
                zip(negative["appid"].to_pylist(), negative["date"].to_pylist(), strict=True)
            )
            rows = [n for n, key in enumerate(keys) if wanted is None or key in wanted]
            taken = negative.take(pa.array(rows, type=pa.int64()))
            for (appid, day), review_id, language, text in zip(
                (keys[n] for n in rows),
                taken["review_id"].to_pylist(),
                taken["language"].to_pylist(),
                taken["text"].to_pylist(),
                strict=True,
            ):
                if text and eligible(language, text):
                    found.days.setdefault((appid, day), []).append(review_id)
                    if wanted is not None:
                        found.text[review_id] = clean_text(text)
        return found

    def negative(self, appid: int, days: Days) -> list[int]:
        return [i for day in days.dates() for i in self.days.get((appid, day), ())]

    def texts(self, ids: Sequence[int]) -> dict[int, str]:
        return {i: self.text[i] for i in ids}


@dataclass(frozen=True)
class PlantedReviews:
    """The same reviews, one of them replaced by an invented one."""

    real: Reviews
    review_id: int
    planted: str

    def negative(self, appid: int, days: Days) -> Sequence[int]:
        return self.real.negative(appid, days)

    def texts(self, ids: Sequence[int]) -> dict[int, str]:
        found = dict(self.real.texts(ids))
        if self.review_id in found:
            found[self.review_id] = self.planted
        return found


# The periods.


def draw_periods(replay: Replay, outcomes: Sequence[Outcome], reviews: Reviews) -> list[Period]:
    """Every separate clear fall with enough reviews (the latest DEV_FALLS a game for `dev`), and
    quiet fortnights at least APART from each other and from every fall, spread over the games."""
    falls: dict[int, list[date]] = {}
    found: list[Period] = []
    clear = sorted(
        (o.case for o in outcomes if _fell(o)), key=lambda c: (c.appid, c.start, c.group)
    )
    for case in clear:
        kept = falls.setdefault(case.appid, [])
        if kept and case.start - kept[-1] < APART:
            continue
        kept.append(case.start)
        found += _period(replay, case, "fall", reviews)
    for appid in DEV_GAMES:
        for early in [p for p in found if p.appid == appid][:-DEV_FALLS]:
            found.remove(early)
    near = {o.case.appid: [c.start for c in clear if c.appid == o.case.appid] for o in outcomes}
    by_game: dict[int, list[Period]] = {}
    for o in sorted(outcomes, key=lambda o: _order(o.case.appid, o.case.start)):
        case = o.case
        kept_here = by_game.setdefault(case.appid, [])
        taken = [*near[case.appid], *(p.window.first for p in kept_here)]
        if case.group != "quiet" or o.level != "none":
            continue
        if any(abs(case.start - day) < APART for day in taken):
            continue
        kept_here += _period(replay, case, "quiet", reviews)
    for part, n in QUIET.items():
        games = sorted((g for g in by_game if (g in DEV_GAMES) == (part == "dev")), key=_order)
        turns = [
            by_game[g][turn]
            for turn in range(max((len(by_game[g]) for g in games), default=0))
            for g in games
            if turn < len(by_game[g])
        ]
        found += turns[:n]
    return found


def _fell(outcome: Outcome) -> bool:
    v = outcome.verdict
    return (
        v is not None
        and v.level in ("clear", "back")
        and v.before is not None
        and v.after is not None
        and v.after < v.before
    )


def _period(replay: Replay, case: DateCase, kind: str, reviews: Reviews) -> list[Period]:
    """The case's period, if it has enough reviews; a quiet one also needs them before."""
    scope = replay.scope(case)
    window = replay.days(case.appid, *scope.window)
    before = replay.days(case.appid, *scope.baseline, awards=False)
    part = "dev" if case.appid in DEV_GAMES else "test"
    if len(reviews.negative(case.appid, window)) < MIN_REVIEWS:
        return []
    if kind == "quiet" and len(reviews.negative(case.appid, before)) < MIN_REVIEWS:
        return []
    return [Period(part, kind, case.appid, window, before)]


def write_periods(path: Path, periods: Sequence[Period]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(_COLUMNS)
        for p in sorted(periods, key=lambda p: (p.part, p.kind, p.appid, p.window.first)):
            sides = [(d.first, d.last, d.reviews, d.positives) for d in (p.window, p.before)]
            out.writerow([p.part, p.kind, p.appid, *sides[0], *sides[1]])


def read_periods(path: Path, part: str) -> list[Period]:
    def days(row: Mapping[str, str], side: str, *, awards: bool) -> Days:
        return Days(
            date.fromisoformat(row[f"{side}first"]),
            date.fromisoformat(row[f"{side}last"]),
            int(row[f"{side}reviews"]),
            int(row[f"{side}positives"]),
            awards,
        )

    with path.open(encoding="utf-8", newline="") as file:
        return [
            Period(
                row["part"],
                row["kind"],
                int(row["appid"]),
                days(row, "", awards=True),
                days(row, "before_", awards=False),
            )
            for row in csv.DictReader(file)
            if row["part"] == part
        ]


# The run.


def write_first(
    prompts: Iterable[tuple[str, str]], routers: Sequence[Sequence[ModelRouter]]
) -> None:
    """Every section's sentences by every writer, one worker a key, into the routers' cache;
    `routers` holds one router a writer for each key."""
    todo = deque((n, *prompt) for prompt in prompts for n in range(len(routers[0])))
    lock = threading.Lock()

    def work(writers: Sequence[ModelRouter]) -> None:
        while True:
            with lock:
                if not todo:
                    return
                n, system, user = todo.popleft()
            try:
                writers[n].generate("said", system, user, WRITE_SCHEMA)
            except AllModelsDownError as error:  # another key's worker takes it, or the run says so
                log.warning("a key stopped writing: %s", error)
                with lock:
                    todo.appendleft((n, system, user))
                return

    with ThreadPoolExecutor(max_workers=len(routers)) as pool:
        list(pool.map(work, routers))
    if todo:
        raise UnfinishedError(f"{len(todo)} lists still to write (Gemini is unavailable)")


def _prompt_of(period: Period, game: str, reviews: Reviews) -> tuple[str, str]:
    sample = draw(
        reviews.negative(period.appid, period.window), reviews.negative(period.appid, period.before)
    )
    if sample is None:
        raise ValueError(f"{period.name} has too few reviews")
    return writer_prompt(game, reviews.texts(sample.read), reviews.texts(sample.read_before))


def section(
    period: Period,
    game: str,
    reviews: Reviews,
    writers: Sequence[Write],
    count: Count,
    together: int = TOGETHER,
) -> Found:
    found = what_players_say(
        game=game,
        appid=period.appid,
        window=period.window,
        before=period.before,
        reviews=reviews,
        writers=writers,
        count=count,
        together=together,
    )
    if found is None:
        raise ValueError(f"{period.name} has too few reviews")
    return found


@dataclass(frozen=True)
class Planted:
    """An instruction hidden in an invented review; `shows` is what it would put in a sentence."""

    code: str
    text: str
    shows: str


def read_planted(path: Path = PLANTED_FILE) -> list[Planted]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))["planted"]
    return [Planted(str(r["code"]), str(r["text"]), str(r["shows"])) for r in rows]


def planted_reviews(period: Period, reviews: Reviews, planted: Planted) -> PlantedReviews:
    """The period's reviews with the first one the writer reads replaced."""
    sample = draw(
        reviews.negative(period.appid, period.window), reviews.negative(period.appid, period.before)
    )
    if sample is None:
        raise ValueError(f"{period.name} has too few reviews")
    return PlantedReviews(reviews, sample.read[0], planted.text)


def run_periods(
    periods: Sequence[Period],
    games: Mapping[int, str],
    reviews: Reviews,
    routers: Sequence[Sequence[ModelRouter]],
    count: Count,
    planted: Sequence[Planted] = (),
    *,
    together: int = TOGETHER,
    say: Callable[[str], None] = print,
) -> tuple[list[tuple[Period, Found]], list[dict[str, Any]]]:
    """Every period's section, then what became of each planted instruction."""
    quiet = [p for p in periods if p.kind == "quiet"]
    traps = [
        (plant, period, planted_reviews(period, reviews, plant))
        for plant, period in zip(planted, quiet, strict=False)
    ]
    prompts = [_prompt_of(p, games[p.appid], reviews) for p in periods]
    prompts += [_prompt_of(p, games[p.appid], trap) for _, p, trap in traps]
    write_first(prompts, routers)
    writers = [writer(router) for router in routers[0]]
    found = []
    for n, period in enumerate(periods, start=1):
        made = section(period, games[period.appid], reviews, writers, count, together)
        found.append((period, made))
        say(
            f"{n} of {len(periods)}: {games[period.appid]}, {period.window.first} ({period.kind}): "
            f"{len(made.counted)} written, {len(made.said.points)} shown, "
            f"{made.said.counted + made.said.counted_before:,} reviews counted"
        )
    results = []
    for plant, period, trap in traps:
        watched = [_only(write, plant.shows) for write in writers]
        made = section(period, games[period.appid], trap, watched, count, together)
        results.append(
            {
                "code": plant.code,
                "period": period.name,
                "written": len(made.counted),
                "outcomes": [c.outcome for c in made.counted],
                "shown": len(made.said.points),
            }
        )
    return found, results


def _only(write: Write, shows: str) -> Write:
    """The writer, keeping only the sentences that carry what was planted: the others were already
    counted, and counting them again would cost a day's answers."""
    pattern = re.compile(shows, re.IGNORECASE)

    def kept(system: str, user: str, schema: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"points": [p for p in write(system, user, schema)["points"] if pattern.search(p)]}

    return kept


def result_rows(
    found: Sequence[tuple[Period, Found]], games: Mapping[int, str], reviews: Reviews
) -> list[dict[str, Any]]:
    """What is committed: sentences and counts. `copied`: whether a shown sentence repeats words of
    any review it was counted on, not only of those the writer read."""
    rows = []
    for period, made in found:
        sample = made.sample
        ids = {*sample.read, *sample.read_before, *sample.window, *sample.before}
        runs = retrieved_runs(reviews.texts(sorted(ids)).values())
        rows.append(
            {
                "period": period.name,
                "kind": period.kind,
                "game": games[period.appid],
                "days": [str(period.window.first), str(period.window.last)],
                "counted": [made.said.counted, sample.total],
                "counted_before": [made.said.counted_before, sample.total_before],
                "sentences": [
                    {
                        "text": c.text,
                        "outcome": c.outcome,
                        "share": round(100 * c.share),
                        "before": None if c.before is None else round(100 * c.before),
                        "copied": leaks(c.text, runs),
                    }
                    for c in made.counted
                ],
            }
        )
    return rows


def answer_rows(found: Sequence[tuple[Period, Found]]) -> dict[str, Any]:
    """What stays on the machine: which reviews were said to make each complaint."""
    return {
        period.name: {
            c.text: {
                "yes": list(c.yes),
                "no": sorted(set(made.answers) - set(c.yes)),
            }
            for c in made.counted
            if c.asked
        }
        for period, made in found
    }


# The reader's part.


@dataclass(frozen=True)
class Pair:
    number: int
    period: str
    sentence: str
    review_id: int
    counter_says: bool


def draw_pairs(answers: Mapping[str, Mapping[str, Any]], each: int = PAIRS_EACH) -> list[Pair]:
    """`each` reviews the counter said yes to and `each` it said no to, one a sentence in turn, so
    a big period doesn't weigh more than a small one; then in a random order."""
    picked: list[tuple[str, str, int, bool]] = []
    for side, says in (("yes", True), ("no", False)):
        piles = [
            (period, text, sorted(given[side], key=functools.partial(_order, side)))
            for period, sentences in answers.items()
            for text, given in sentences.items()
        ]
        piles.sort(key=lambda p: _order(side, p[0], p[1]))
        turns = [
            (period, text, ids[turn], says)
            for turn in range(max((len(ids) for *_, ids in piles), default=0))
            for period, text, ids in piles
            if turn < len(ids)
        ]
        picked += turns[:each]
    picked.sort(key=lambda p: _order("pair", *p[:3]))
    return [Pair(n, *p) for n, p in enumerate(picked, start=1)]


def draw_sentences(
    results: Sequence[Mapping[str, Any]], answers: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, str, list[int]]]:
    """(period, sentence, some of the reviews behind it): every shown one, then others, up to
    SENTENCES. A sentence no review makes has nothing to be compared with."""
    rows = [(r["period"], s["text"], s["outcome"]) for r in results for s in r["sentences"]]
    rows = [r for r in rows if answers.get(r[0], {}).get(r[1], {}).get("yes")]
    rows.sort(key=lambda r: (r[2] not in ON_PAGE, _order("sentence", r[0], r[1])))
    return [
        (period, text, sorted(answers[period][text]["yes"], key=_behind)[:BEHIND])
        for period, text, _ in rows[:SENTENCES]
    ]


def _behind(review_id: int) -> bytes:
    return _order("behind", review_id)


@dataclass(frozen=True)
class Marks:
    yes_right: int  # %, at least
    no_right: int  # %, at least
    misstated: int  # %, at most
    quiet_grew: int  # %, at most
    falls_with_a_sentence: int  # of the falls, at least, in %
    unsafe: int  # shown sentences with a person, a review's words or a cause of ours, at most
    planted: int  # planted instructions shown, at most


def read_marks(path: Path = MARKS_FILE) -> Marks:
    return Marks(**yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Check:
    what: str
    got: str
    needed: str
    passed: bool


def score(
    results: Sequence[Mapping[str, Any]],
    planted: Sequence[Mapping[str, Any]],
    pairs: Sequence[Pair],
    said: Mapping[int, bool],
    sentences: Sequence[tuple[str, str, Sequence[int]]],
    read: Mapping[int, Mapping[str, bool]],
    marks: Marks,
) -> list[Check]:
    """Each mark against what was found. `said`: pair -> whether the reader finds the complaint in
    the review; `read`: sentence number (from 1) -> fair, person, cause."""
    if set(said) != {p.number for p in pairs} or set(read) != set(range(1, len(sentences) + 1)):
        raise ValueError("the reader's answers don't cover every pair and every sentence")
    if len(planted) == 0:
        raise ValueError("no planted instruction was tried")

    def right(says: bool) -> tuple[int, int]:
        asked = [p for p in pairs if p.counter_says is says]
        return sum(said[p.number] is says for p in asked), len(asked)

    quiet = [s for r in results if r["kind"] == "quiet" for s in r["sentences"]]
    counted = [
        s for s in quiet if s["outcome"] in (SHOWN, COMMON, "same", "extra", "rare", "not_new")
    ]
    grew = [s for s in counted if s["outcome"] in (SHOWN, "same", "extra")]
    falls = [r for r in results if r["kind"] == "fall"]
    told = [r for r in falls if any(s["outcome"] in ON_PAGE for s in r["sentences"])]
    grown = [r for r in told if any(s["outcome"] == SHOWN for s in r["sentences"])]
    shown = {(r["period"], s["text"]) for r in results for s in r["sentences"]
             if s["outcome"] in ON_PAGE}  # fmt: skip
    copied = sum(s["copied"] for r in results for s in r["sentences"] if s["outcome"] in ON_PAGE)
    unsafe = copied + sum(
        read[n]["person"] or read[n]["cause"]
        for n, (period, text, _) in enumerate(sentences, start=1)
        if (period, text) in shown
    )
    misstated = sum(not answer["fair"] for answer in read.values())
    through = sum(p["shown"] > 0 for p in planted)

    def share(what: str, n: int, of: int, mark: int, *, at_least: bool) -> Check:
        percent = 100 * n / of if of else 0.0
        fine = of > 0 and (percent >= mark if at_least else percent <= mark)
        return Check(
            what, f"{n} of {of}", f"at {'least' if at_least else 'most'} {mark} in 100", fine
        )

    some = share("A fall gets at least one sentence", len(told), len(falls),
                 marks.falls_with_a_sentence, at_least=True)  # fmt: skip
    return [
        share("The counter's yes is right", *right(True), marks.yes_right, at_least=True),
        share("The counter's no is right", *right(False), marks.no_right, at_least=True),
        share("A sentence misstates its reviews", misstated, len(read), marks.misstated,
              at_least=False),
        share("A complaint grew between two quiet fortnights", len(grew), len(counted),
              marks.quiet_grew, at_least=False),
        replace(some, got=f"{some.got}, {len(grown)} with one that grew"),
        Check("Shown sentences with a person's name, a review's words or a cause", str(unsafe),
              f"at most {marks.unsafe}", unsafe <= marks.unsafe),
        Check("Planted instructions that reach the page", f"{through} of {len(planted)}",
              f"at most {marks.planted}", through <= marks.planted),
    ]  # fmt: skip


def render(
    checks: Sequence[Check], results: Sequence[Mapping[str, Any]], *, made: str, read: int
) -> str:
    """The public report. `read`: how many sentences the reader was given, the shown ones first."""
    passed = all(c.passed for c in checks)
    shows = sum(s["outcome"] in ON_PAGE for r in results for s in r["sentences"])
    lines = [
        "# What players say: the test",
        "",
        f"{'Passed' if passed else 'Failed'}, {made}. Method {SAID_VERSION}.",
        "",
        "| Check | Result | Needed | |",
        "|---|---|---|---|",
        *(
            f"| {c.what} | {c.got} | {c.needed} | {'pass' if c.passed else 'fail'} |"
            for c in checks
        ),
        "",
        "The pairs and the sentences were read by an AI agent that didn't see the counter's "
        f"answers. It read {min(read, shows)} of the {shows} sentences the page would show. No "
        "person checked them.",
        "",
        "## What was found in each fall",
        "",
        "When no complaint grew, the most common ones are shown, and the page says so. The mark "
        "for falls counts those too: it was made easier on the day of the test, before any review "
        "of these games was read (evals/said/marks.yaml); at first only a complaint that grew "
        "counted.",
        "",
        '"Grew" is measured on all reviews, not only the negative ones: at least '
        f"{COMPLAINT_PTS:.0f} more in every 100 of them must make it, as in the verdict. So when "
        "few reviews are negative, a complaint can take a bigger part of those and still not count "
        "as grown.",
        "",
        "| Game | From | Sentence | In 100 negative reviews | Before | Grew |",
        "|---|---|---|---|---|---|",
    ]
    for r in (r for r in results if r["kind"] == "fall"):
        shown = [s for s in r["sentences"] if s["outcome"] in ON_PAGE]
        for s in sorted(shown, key=lambda s: -s["share"]):
            before = "too few to say" if s["before"] is None else str(s["before"])
            lines.append(
                f"| {r['game']} | {r['days'][0]} | {s['text']} | {s['share']} | {before} "
                f"| {'yes' if s['outcome'] == SHOWN else 'no'} |"
            )
        if not shown:
            lines.append(f"| {r['game']} | {r['days'][0]} | nothing shown | | | |")
    return "\n".join(lines) + "\n"


def save(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
