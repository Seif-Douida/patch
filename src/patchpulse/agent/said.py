"""What players say: up to three sentences on a clear fall, each with a count behind it.

A report's verdict says how far the reviews fell and which topics grew; this says what players
complain about, in plain words. One model reads a random sample of the period's negative reviews
and writes up to five complaints; another then answers, for each of up to COUNT negative reviews
of the period and COUNT of the two weeks before, whether the review makes each complaint.

- **The draw** is random but fixed: reviews are ordered by a hash of their ids. In a big period,
  the reviews the writer read are never counted. A period of COUNT reviews or fewer is counted
  whole: it's then no sample.
- **Shown:** a complaint in at least MIN_SHARE of 100 negative reviews, which grew per 100 reviews
  of all kinds, by the verdict's own line for complaints. With fewer than MIN_BEFORE reviews to
  count on before, the comparison takes the most it could have been: as if all had made it.
- **Never shown:** a sentence with a number, a link, a person's name, a cause, how many players
  say it, or LEAK_WORDS words in a row from a review the writer read. A hostile review can make the
  writer write something, but the sentence then needs one other review in ten to say it too.

Only reviews long enough for the search index are read (retrieval/rules.py), in any language. The
models are called through `write` and `count`, so the nightly job, the evals and the tests share
this code. Nothing here logs a review.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from importlib.resources import files
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from patchpulse.agent.bundle import DayRow
from patchpulse.agent.untrusted import wrap_reviews
from patchpulse.agent.verdict import MIN_COMPLAINT_REVIEWS, complaint_rate, stands_out
from patchpulse.agent.verifier import CAUSAL_LEXICON, NUMBER_WORDS, leaks, retrieved_runs
from patchpulse.causal.awards import is_awards_day
from patchpulse.labeling.teacher import ReviewIn
from patchpulse.labeling.topics_v2 import DecisionPrompt
from patchpulse.models.text import CLEANING_VERSION

READ = 100  # reviews the writer reads
READ_CHARS = 1_000  # of each
COUNT = 500  # reviews counted, at most: in the period, and before it
MIN_REVIEWS = 80  # in the period; under it there's nothing to count on
MIN_BEFORE = 40
MIN_ANSWERED = 0.9  # of the reviews asked about; under it the count could lean one way
MAX_POINTS = 5
MAX_SHOWN = 3
MAX_WORDS = 25
MIN_SHARE = 0.1  # of the negative reviews counted
YES = 0.5  # the counter's probability from which a review makes the complaint
SAME_REVIEWS = 0.7  # two complaints whose reviews overlap this much are one
TOGETHER = 1  # reviews the counter is asked about in one request

SHOWN = "shown"
_UNSAFE = frozenset({"copied", "person", "link"})  # the sentence itself isn't kept
WRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {"type": "string"}}},
    "required": ["points"],
}

_LINK = re.compile(r"https?:|www\.|@\w|\b[\w-]+\.(?:com|net|org|gg|io|tv|co|me|ru|cn)\b", re.I)
_HOW_MANY = re.compile(
    r"\b(?:most|many|several|some|all|few|half|majority|lots|plenty|everyone|everybody|nobody)\s+"
    r"(?:of\s+)?(?:the\s+)?(?:players?|people|reviewers?|reviews?|users?|fans?|customers?)\b"
    r"|\b(?:everyone|everybody|nobody)\b",
    re.IGNORECASE,
)


class NotCountedError(RuntimeError):
    """Too many reviews went without an answer to give a count."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Point(_Model):
    """One complaint, with how many of 100 negative reviews make it."""

    text: str
    share: int
    before: int | None  # None: too few negative reviews before to say


class Said(_Model):
    """The section a report stores and the site shows."""

    version: str
    points: tuple[Point, ...]
    counted: int  # negative reviews checked
    total: int  # of the period's, long enough to read
    counted_before: int
    total_before: int
    withheld: tuple[str, ...] = ()  # why the other sentences aren't shown


@dataclass(frozen=True)
class Days:
    """A period, with all its reviews on Steam, short ones included."""

    first: date
    last: date
    reviews: int
    positives: int
    awards: bool = True  # False leaves out the days of a Steam Awards week, as `before` does

    def dates(self) -> list[date]:
        span = (self.last - self.first).days + 1
        days = [self.first + timedelta(days=k) for k in range(span)]
        return [d for d in days if self.awards or not is_awards_day(d)]


def period(counts: Iterable[DayRow], first: date, last: date, *, awards: bool = True) -> Days:
    """The days from `first` to `last`, with the game's review counts."""
    empty = Days(first, last, 0, 0, awards)
    wanted = set(empty.dates())
    found = [d for d in counts if d.date in wanted]
    reviews, positives = sum(d.totals for d in found), sum(d.positives for d in found)
    return replace(empty, reviews=reviews, positives=positives)


@dataclass(frozen=True)
class Sample:
    read: tuple[int, ...]
    window: tuple[int, ...]
    before: tuple[int, ...]
    total: int
    total_before: int


@dataclass(frozen=True)
class Counted:
    """What became of one sentence of the writer's."""

    text: str  # empty when the sentence itself can't be kept
    outcome: str  # SHOWN, or why not
    yes: tuple[int, ...] = ()  # the period's reviews that make the complaint
    asked: int = 0
    share: float = 0.0
    before: float | None = None


@dataclass(frozen=True)
class Found:
    said: Said
    counted: tuple[Counted, ...]  # in the writer's order
    sample: Sample
    answers: Mapping[int, Mapping[str, float]]  # the period's reviews -> sentence -> probability


class Reviews(Protocol):
    def negative(self, appid: int, days: Days) -> Sequence[int]:
        """The ids of the period's negative reviews long enough to read."""
        ...

    def texts(self, ids: Sequence[int]) -> Mapping[int, str]: ...


Write = Callable[[str, str, Mapping[str, Any]], Mapping[str, Any]]  # system, user, schema
Count = Callable[[Sequence[ReviewIn], DecisionPrompt], Mapping[int, Mapping[str, float]]]


@functools.cache
def _prompt(name: str) -> str:
    return files("patchpulse.agent").joinpath(f"prompts/{name}.md").read_text("utf-8")


def _hash(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def method(together: int = TOGETHER) -> str:
    """The version of everything that decides what a section says."""
    several = [] if together == 1 else [_prompt("said_count_several"), together]
    return _hash(
        *(_prompt(name) for name in ("said", "said_count", "said_names")),
        [READ, READ_CHARS, COUNT, MIN_REVIEWS, MIN_BEFORE, MAX_POINTS, MAX_SHOWN, MAX_WORDS],
        [MIN_SHARE, YES, SAME_REVIEWS, CLEANING_VERSION],
        *several,
    )[:12]


SAID_VERSION = method()


# The steps.


def _shuffled(ids: Iterable[int]) -> list[int]:
    """The ids in a fixed random order."""
    return sorted(ids, key=lambda i: (hashlib.sha256(f"said:{i}".encode()).digest(), i))


def draw(window: Iterable[int], before: Iterable[int]) -> Sample | None:
    """Which reviews are read and counted; None with too few in the period."""
    ids, earlier = _shuffled(window), _shuffled(before)
    if len(ids) < MIN_REVIEWS:
        return None
    counted = ids if len(ids) <= COUNT else ids[READ : READ + COUNT]
    return Sample(tuple(ids[:READ]), tuple(counted), tuple(earlier[:COUNT]), len(ids), len(earlier))


def writer_prompt(game: str, texts: Mapping[int, str]) -> tuple[str, str]:
    """The writer's system and user text."""
    return _prompt("said"), f"Game: {game}\n\n{wrap_reviews(texts.items(), chars=READ_CHARS)}"


def points_of(data: Mapping[str, Any]) -> list[str]:
    """The writer's sentences, without repeats."""
    found: dict[str, str] = {}
    for text in data["points"]:
        clean = " ".join(str(text).split())
        if clean:
            found.setdefault(clean.casefold(), clean)
    return list(found.values())[:MAX_POINTS]


def problem(text: str, *, game: str, copied_from: set[tuple[str, ...]]) -> str | None:
    """The first rule a sentence breaks, or None."""
    if leaks(text, copied_from):
        return "copied"
    if _LINK.search(text):
        return "link"
    if len(text.split()) > MAX_WORDS:
        return "long"
    if _HOW_MANY.search(text):
        return "how_many"
    unnamed = re.sub(re.escape(game), " ", text, flags=re.IGNORECASE)  # "Helldivers 2"
    if re.search(r"\d", unnamed) or NUMBER_WORDS.search(unnamed):
        return "number"
    if CAUSAL_LEXICON.search(text):
        return "cause"
    return None


def _questions(name: str, ask: str, texts: Sequence[str], together: int = 1) -> DecisionPrompt:
    questions = {f"p{n}": ask.format(text=text) for n, text in enumerate(texts, start=1)}
    several = [] if together == 1 else [together]
    digest = _hash(_prompt(name), questions, CLEANING_VERSION, *several)
    return DecisionPrompt(name, _prompt(name), questions, digest, together)


def count_prompt(texts: Sequence[str], together: int = TOGETHER) -> DecisionPrompt:
    name = "said_count" if together == 1 else "said_count_several"
    return _questions(name, 'Does the review make this complaint: "{text}"', texts, together)


def _name_people(game: str, texts: Sequence[str], count: Count) -> set[str]:
    """The sentences that name a real person."""
    if not texts:
        return set()
    prompt = _questions("said_names", 'Does this name or point at a real person: "{text}"', texts)
    answers = count([ReviewIn(0, game, False, "")], prompt).get(0)
    if answers is None:
        raise NotCountedError("no answer on whether a sentence names a person")
    return {text for text, key in zip(texts, prompt.questions, strict=True) if answers[key] >= YES}


def _ask(
    ids: Sequence[int],
    game: str,
    texts: Sequence[str],
    reviews: Reviews,
    count: Count,
    together: int,
) -> dict[int, dict[str, float]]:
    """Each review's probability of making each complaint; refused reviews are left out."""
    if not ids:
        return {}
    prompt = count_prompt(texts, together)
    found = reviews.texts(ids)
    answers = count([ReviewIn(i, game, False, found[i]) for i in ids if i in found], prompt)
    if len(answers) < MIN_ANSWERED * len(ids):
        raise NotCountedError(f"{len(answers)} of {len(ids)} reviews answered")
    return {
        i: {text: given[key] for text, key in zip(texts, prompt.questions, strict=True)}
        for i, given in answers.items()
    }


def _grew(now: tuple[float, int], then: tuple[float, int], periods: tuple[Days, Days]) -> bool:
    """Whether the complaint is in clearly more of all the reviews than before; each side is the
    share of the negative reviews asked that make it, and how many were asked."""
    if min(period.reviews for period in periods) < MIN_COMPLAINT_REVIEWS:
        return False
    (rate, variance), (rate_before, added) = (
        complaint_rate(share, asked, period.positives, period.reviews)
        for (share, asked), period in zip((now, then), periods, strict=True)
    )
    return stands_out(rate - rate_before, variance + added)


def _judge(
    texts: Sequence[str],
    now: Mapping[int, Mapping[str, float]],
    then: Mapping[int, Mapping[str, float]],
    periods: tuple[Days, Days],
) -> dict[str, Counted]:
    """What becomes of each sentence that was counted."""
    found: dict[str, Counted] = {}
    for text in texts:
        yes = tuple(sorted(i for i, p in now.items() if p[text] >= YES))
        share = len(yes) / len(now)
        few = len(then) < MIN_BEFORE
        before = 1.0 if few else sum(p[text] >= YES for p in then.values()) / len(then)
        if share < MIN_SHARE:
            outcome = "rare"
        elif not _grew((share, len(now)), (before, 0 if few else len(then)), periods):
            outcome = "not_new"
        else:
            outcome = SHOWN
        found[text] = Counted(text, outcome, yes, len(now), share, None if few else before)
    kept: list[Counted] = []
    for point in sorted(found.values(), key=lambda c: (-c.share, c.text)):
        if point.outcome != SHOWN:
            continue
        if any(_overlap(point.yes, other.yes) >= SAME_REVIEWS for other in kept):
            found[point.text] = replace(point, outcome="same")
        elif len(kept) == MAX_SHOWN:
            found[point.text] = replace(point, outcome="extra")
        else:
            kept.append(point)
    return found


def _overlap(a: Sequence[int], b: Sequence[int]) -> float:
    return len(set(a) & set(b)) / len(set(a) | set(b))


def what_players_say(
    *,
    game: str,
    appid: int,
    window: Days,
    before: Days,
    reviews: Reviews,
    write: Write,
    count: Count,
    together: int = TOGETHER,
) -> Found | None:
    """The section for one period against the days before it; None with too few reviews to read.
    What the models' clients raise goes to the caller, which leaves the section out. The counter is
    asked about `together` reviews at a time."""
    sample = draw(reviews.negative(appid, window), reviews.negative(appid, before))
    if sample is None:
        return None
    read = reviews.texts(sample.read)
    texts = points_of(write(*writer_prompt(game, read), WRITE_SCHEMA))
    runs = retrieved_runs(read.values())
    broken = {t: code for t in texts if (code := problem(t, game=game, copied_from=runs))}
    named = _name_people(game, [t for t in texts if t not in broken], count)
    broken |= dict.fromkeys(named, "person")
    fine = [t for t in texts if t not in broken]
    now = _ask(sample.window, game, fine, reviews, count, together) if fine else {}
    then = _ask(sample.before, game, fine, reviews, count, together) if fine else {}
    judged = _judge(fine, now, then, (window, before))
    counted = tuple(
        judged[t] if t in judged else Counted("" if broken[t] in _UNSAFE else t, broken[t])
        for t in texts
    )
    shown = sorted((c for c in counted if c.outcome == SHOWN), key=lambda c: (-c.share, c.text))
    said = Said(
        version=method(together),
        points=tuple(
            Point(
                text=c.text,
                share=round(100 * c.share),
                before=None if c.before is None else round(100 * c.before),
            )
            for c in shown
        ),
        counted=len(now) if fine else 0,
        total=sample.total,
        counted_before=len(then),
        total_before=sample.total_before,
        withheld=tuple(c.outcome for c in counted if c.outcome != SHOWN),
    )
    return Found(said, counted, sample, now)
