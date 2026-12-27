"""What else happened to a game, read in its own Steam posts. Version `events-v1` (25 Dec 2026).

Three things bring other players, or change what a buyer pays, and often come on an update's day:

- `free_days`: anyone can play for a few days (a free weekend, a free trial);
- `free_to_play`: the game stops being sold and is free from then on;
- `new_price`: the game's normal price changes. A sale isn't one: the discounts have their own rule.

A sentence (a title and a heading are sentences too) tells of one when it says one of the three, is
about this game on Steam, and gives a day or says that it is on now. It is about this game when the
title, the sentence or an earlier one names it: studios announce their other games on every page of
theirs. The rules prefer missing an event to inventing one: a report never says that nothing else
happened, only what it found.

What doesn't count: another game, or another shop or machine; a mode, an item, a demo or a test; a
prize or a friend's pass; a sale, or a price in some countries only; an update that costs nothing;
free days of more than a month, which are a misreading.

Changing a rule changes the version: the nightly run then reads every stored post again, once.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from enum import StrEnum
from functools import cache

EVENTS_VERSION = "events-v1"
LONGEST_FREE_DAYS = timedelta(days=31)
# Two posts tell of the same free days when their days touch; of the same new price within a season.
_TOUCHING, _SAME_PRICE = timedelta(days=1), timedelta(days=90)
# How long free days without a known end may last, to join the post that gives the end.
_A_WEEK = timedelta(days=7)


class EventKind(StrEnum):
    FREE_DAYS = "free_days"
    FREE_TO_PLAY = "free_to_play"
    NEW_PRICE = "new_price"


@dataclass(frozen=True)
class Event:
    """What one post says: a day it doesn't give is None."""

    kind: EventKind
    first: date | None
    last: date | None
    titled: bool = False  # the post's title says it


@dataclass(frozen=True)
class Announcement:
    posted: date
    events: tuple[Event, ...]
    gid: str  # Steam's id of the post


@dataclass(frozen=True)
class GameEvent:
    """What a game's posts say together, with the one to link to. `last` is None when no post gives
    it, and always for a new price or going free to play."""

    kind: EventKind
    first: date
    last: date | None
    gid: str  # Steam's id of the post


# Games sold beside this one under its whole name, which the series rule below can't tell apart.
_SPIN_OFFS: Mapping[str, str] = {"Deep Rock Galactic": r"rogue core|survivor"}

_MONTHS = (
    *("January", "February", "March", "April", "May", "June"),
    *("July", "August", "September", "October", "November", "December"),
)
_MONTH_NUMBER = {m[:3].lower(): i for i, m in enumerate(_MONTHS, start=1)}
# Capitalised only: "may" and "march" are verbs too.
_MONTH = "|".join(
    sorted(
        {w for m in [*_MONTHS, *(m[:3] for m in _MONTHS), "Sept"] for w in (m, m.upper())},
        key=len,
        reverse=True,
    )
)
_NTH = r"(?i:st|nd|rd|th)?"
_WEEKDAY = r"(?i:mon|tues|wednes|thurs|fri|satur|sun)(?i:day)"
_DAY = re.compile(
    rf"(?:\b{_WEEKDAY},?\s+)?(?:\b(?P<m>{_MONTH})\s+(?P<d>\d{{1,2}}){_NTH}"
    rf"|(?:\bthe\s+)?\b(?P<d2>\d{{1,2}}){_NTH}\s+(?:of\s+)?(?P<m2>{_MONTH}))(?![\w:])"
    r"(?:,?\s+(?P<y>20\d\d)\b)?"
)
# An hour, a time zone, a weekday: what stands between a day and the word that gives its role.
_FILL = (
    r"(?:[\s,()/:.\d]|(?i:am|pm)\b|\b(?i:at|on|the|noon|midnight|utc|gmt|bst|jst|kst|[cemp][esd]?t|cest)\b"
    rf"|\b{_WEEKDAY}\b)*"
)
_TO = r"(?:-|\b(?i:to|until|till|through|thru)\b)"
_BETWEEN = re.compile(rf"{_FILL}{_TO}{_FILL}")
_BETWEEN_AND = re.compile(rf"{_FILL}\band\b{_FILL}")
_THEN_A_NUMBER = re.compile(rf"\s*{_TO}\s*(\d{{1,2}}){_NTH}(?![\w:%/])(?!\s*(?i:am|pm)\b)")
_AFTER_A_NUMBER = re.compile(rf"\b(\d{{1,2}}){_NTH}\s*{_TO}\s*$")
_LAST_DAY = re.compile(rf"\b(?i:until|till|to|through|thru|ends?|ending|by){_FILL}$")
_NOT_ITS_DAY = re.compile(rf"\b(?i:before|since|after){_FILL}(?i:its\s+)?$")
_NOW = re.compile(r"\b(?:now|today|tonight|(?:is|are) live|has begun|has started)\b", re.IGNORECASE)
_TOMORROW = re.compile(r"\btomorrow\b", re.IGNORECASE)
_THIS_WEEKEND = re.compile(r"\bthis weekend\b", re.IGNORECASE)
_LIMITED = re.compile(
    r"\bfor (?:a|the|one|this) (?:limited (?:time|period)|few days|week|(?:\w+ )?weekend)\b"
    r"|\bfor (?:\w+ )?days\b|\bthis weekend\b",
    re.IGNORECASE,
)

_FREE_TO_PLAY = r"free[- ]to[- ]play"
_FREE_DAYS = re.compile(
    rf"\bfree[- ](?:play )?weekend\b|\bfree[- ]trial\b(?! version)"
    rf"|\b{_FREE_TO_PLAY} (?:weekend|period|days)\b|\bfree play (?:days|period)\b",
    re.IGNORECASE,
)
_GOES_FREE = re.compile(
    r"\b(?:becom(?:e|es|ing)|go(?:es|ing)?|launch(?:es|ing)?|releas(?:es|ing)|turn(?:s|ing)?"
    r"|(?:is|are) now)"
    r"(?:\s+(?:as|an?|to|be|become|into|the|fully|completely|entirely|officially)){0,4}"
    rf"\s+{_FREE_TO_PLAY}\b",
    re.IGNORECASE,
)
_SALE = re.compile(r"\bsales?\b|\bdiscount|%|\boff\b|\bdeal\b", re.IGNORECASE)
_NEGATED = re.compile(r"(?:\b(?:no|not|never|without)|n't)(?:\s+[\w'-]+){0,3}\s*$", re.IGNORECASE)
_OTHER_SHOP = re.compile(
    r"\b(?:iphone|ipad|ios|app store|android|google play|xbox|game pass|playstation|ps[45]|switch"
    r"|epic games store)\b",
    re.IGNORECASE,
)
_STEAM = re.compile(r"\bsteam\b|\bpc\b|\ball (?:\w+ )?platforms\b", re.IGNORECASE)
_PART = re.compile(
    r"\b(?:demo|prologue|next fest|beta|playtest|stress test|mystery box|voucher|giveaway)\b"
    r"|\bchance to win\b|\b(?:friend|guest)(?:'?s)? pass\b",
    re.IGNORECASE,
)
# What a price can be of, other than the game, and where a new one isn't the game's price at large.
_NOT_THE_GAMES_PRICE = re.compile(
    r"\b(?:skins?|capes?|cosmetics?|armou?rs?|weapons?|items?|bundles?|packs?|dlcs?|expansions?"
    r"|editions?|points|supporter)\b"
    r"|\bregional\b|\b(?:some|certain|several|select(?:ed)?|specific) (?:\w+ )?"
    r"(?:regions?|countries|currencies)\b",
    re.IGNORECASE,
)
# "a free trial of Discord Nitro": the name that follows is another's, unless it is this game's.
_OF_A_NAME = re.compile(
    r"\s+(?i:of|for) (?i:the )?(?=[A-Z])(?!(?i:steam|pc|all|every|new|players|existing)\b)"
)
# "The Tenants' Free Trial": whose it is, once this game's own name is taken out.
_ANOTHERS = re.compile(r"[A-Z][\w-]*(?:'s|s')\s+$")
_NOT_YET = re.compile(r"\bsoon\b", re.IGNORECASE)

_PICTURE = re.compile(
    r"\[img[^\]]*\].*?\[/img\]|\[previewyoutube[^\]]*\].*?\[/previewyoutube\]", re.S
)
_BLOCK_TAG = re.compile(
    r"\[/?(?:p|h\d|list|olist|\*|hr|table|tr|td|th|quote|carousel)\b[^\]]*\]|\[/?\*\]"
    r"|</?(?:p|h\d|ul|ol|li|br|hr|div|table|tr|td|th)\b[^>]*>",
    re.IGNORECASE,
)
_INLINE_TAG = re.compile(r"\[/?[a-z][^\]\n]*\]|</?[a-z][^>\n]*>", re.IGNORECASE)
_LINK = re.compile(r"\{STEAM_CLAN_IMAGE\}\S*|https?://\S+")
_PLAIN = str.maketrans(
    {**dict.fromkeys("\u2018\u2019\u02bc", "'"), **dict.fromkeys("\u201c\u201d", '"')}
    | {**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"), "\u2026": "..."}
    | {**dict.fromkeys("\u00a0\u202f\u2009", " "), **dict.fromkeys("\u2122\u00ae\u00a9*", "")}
)
_DOTTED = re.compile(rf"\b(a|p)\.m\.|\b({_MONTH})\.(?=\s*\d)", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[^a-z\s])")


# No sentence can tell of an event without one of these: most posts needn't be read further.
_WORTH_READING = re.compile(r"free|price|msrp", re.IGNORECASE)


def _sentences(text: str) -> Iterator[str]:
    text = _PICTURE.sub(" ", html.unescape(text))
    text = _INLINE_TAG.sub(" ", _BLOCK_TAG.sub("\n", text))
    text = _LINK.sub(" ", text).translate(_PLAIN)
    text = _DOTTED.sub(lambda m: f"{m[1]}m" if m[1] else m[2], text)
    for line in text.splitlines():
        for sentence in _SENTENCE_END.split(line):
            if words := " ".join(sentence.split()):
                yield words


@dataclass(frozen=True)
class _Game:
    """How to tell this game, and what it does, in a sentence."""

    names: re.Pattern[str]
    others: re.Pattern[str]
    subject: re.Pattern[str]
    free: re.Pattern[str]
    price: re.Pattern[str]

    @classmethod
    def of(cls, name: str) -> _Game:
        name = name.translate(_PLAIN)
        # A store's edition is the game, and its own posts say "Witcher 3" and "Expedition 33".
        whole = name.split(" - ")[0]
        parts = [part.strip() for part in whole.split(":")]
        names = list(dict.fromkeys([name, whole, *(p for p in parts if p[-1].isdigit())]))
        # The series is the name without its number, or without its last word. One word can also be
        # the players ("Attention, Helldivers!"): then a name or a number must follow it.
        numbered = next((n for n in names if re.search(r"\s(?:\d+|[IVX]+)$", n)), None)
        series = (numbered or name).rsplit(maxsplit=1)[0].rstrip(":").removeprefix("The ")
        series = series if numbered or len(name.split()) > 2 else ""
        follows = r"\b" if len(series.split()) > 1 else r"\s+(?-i:[A-Z\d])"
        any_name = "|".join(re.escape(n.removeprefix("The ")).replace(":", ":?") for n in names)
        sequel = r"\s+(?-i:\d(?![\d.])|[IVX]+\b)"
        named = rf"(?:the )?(?:{any_name})(?!{sequel})"
        others = [
            rf"(?:{any_name}){sequel}",
            *([re.escape(series).replace(":", ":?") + follows] if series else []),
            *([_SPIN_OFFS[name]] if name in _SPIN_OFFS else []),
        ]
        it = rf"(?:{named}|the (?:full |base |whole )?game)"
        # "is available in the game for free" tells of a thing in it.
        into = r"(?<!\bin )(?<!\bto )(?<!\bon )(?<!\bfor )(?<!\bwithin )(?<!\bpart of )"
        sold = rf"(?:{named}|(?:the|our|base|full) game)(?!'s)"
        price, change = r"(?:price|MSRP)", r"(?:increase|reduction|drop|change|adjustment|cut)"
        moves = r"(?:increas|rais|ris(?:e|ing)|go(?:es)? up|going up|lower|reduc|drop|chang)"
        will = rf"\s+(?:(?:will|is|are)\b[^.]{{0,30}}?\b)?{moves}"
        return cls(
            names=re.compile(named, re.IGNORECASE),
            others=re.compile(rf"\b(?:{'|'.join(others)})", re.IGNORECASE),
            subject=re.compile(rf"{it}|\bwe\b|\bweekend\b", re.IGNORECASE),
            free=re.compile(
                rf"\b{_FREE_TO_PLAY}\b|{into}{it} for free\b|\bfree {it}\b"
                rf"|\bfree (?:{named}) weekend\b"
                rf"|{it} (?:is|will be|will also be|goes|becomes) (?:\w+ )?free\b"
                r"(?! (?:update|dlc|content|to (?:claim|download|redeem)))",
                re.IGNORECASE,
            ),
            price=re.compile(
                rf"{sold}\b[^.]{{0,80}}\b(?:new {price}|{price} {change}|increase in price)\b"
                rf"|\b(?:new {price}|{price} {change})\b (?:of|for|to) (?:the )?{sold}"
                r"|\b(?:rais|increas|lower|reduc|chang)(?:e|es|ing) the (?:\w+ )?"
                rf"{price} (?:of|for) (?:the )?{sold}"
                rf"|\b{price} of (?:the )?{sold}{will}|{it}(?:'s)? (?:\w+ )?{price}{will}",
                re.IGNORECASE,
            ),
        )

    def is_another(self, sentence: str) -> bool:
        return bool(self.others.search(self.names.sub(" ", sentence)))


@cache
def _game(name: str) -> _Game:
    return _Game.of(name)


def _on(posted: date, month: str, day: str | int, year: str | None = None) -> date | None:
    """The day it names; without a year, the one nearest the post."""
    number = _MONTH_NUMBER[month[:3].lower()]
    years = [int(year)] if year else [posted.year + shift for shift in (-1, 0, 1)]
    days = []
    for y in years:
        try:
            days.append(date(y, number, int(day)))
        except ValueError:
            continue
    return min(days, key=lambda d: abs(d - posted), default=None)


@dataclass(frozen=True)
class _Days:
    first: date | None
    last: date | None
    start: int
    end: int

    def away_from(self, phrase: re.Match[str]) -> int:
        return max(self.start - phrase.end(), phrase.start() - self.end, 0)


def _named_days(sentence: str, posted: date) -> list[_Days]:
    """Every day or range of days the sentence names."""
    found: list[_Days] = []
    matches = [
        (m, day)
        for m in _DAY.finditer(sentence)
        if (day := _on(posted, m["m"] or m["m2"], m["d"] or m["d2"], m["y"]))
    ]
    skip = False
    for i, (match, day) in enumerate(matches):
        if skip:
            skip = False
            continue
        start, end, before = match.start(), match.end(), sentence[: match.start()]
        first, last = day, None
        if i + 1 < len(matches):
            following, until = matches[i + 1]
            gap = sentence[end : following.start()]
            both = re.search(r"\b(?i:between)\b\W*$", before) and _BETWEEN_AND.fullmatch(gap)
            if both or _BETWEEN.fullmatch(gap):
                found.append(_Days(day, until, start, following.end()))
                skip = True
                continue
        if match["m"] and (number := _THEN_A_NUMBER.match(sentence, end)):
            last, end = _on(posted, match["m"], number[1], match["y"]), number.end()
        elif match["m2"] and (number := _AFTER_A_NUMBER.search(before)):
            earlier = _on(posted, match["m2"], number[1], match["y"])
            first, last, start = earlier or day, day, number.start()
        elif _LAST_DAY.search(before):
            found.append(_Days(None, day, start, end))
            continue
        elif _NOT_ITS_DAY.search(before):
            continue
        found.append(_Days(first, last, start, end))
    return [d for d in found if not (d.first and d.last and d.last < d.first)]


def _days_of(phrase: re.Match[str], sentence: str, posted: date) -> tuple[date | None, date | None]:
    """The days nearest the phrase, or what "now", "tomorrow" and "this weekend" mean. A day after
    the word sale is the sale's."""
    named = sorted(
        (
            d
            for d in _named_days(sentence, posted)
            if d.start < phrase.start() or not _SALE.search(sentence[phrase.end() : d.start])
        ),
        key=lambda d: d.away_from(phrase),
    )
    first = last = None
    if named:
        first, last = named[0].first, named[0].last
        if last is None:
            last = next((d.last for d in named if d.last and not d.first), None)
        elif first is None:
            first = next((d.first for d in named if d.first and not d.last), None)
        if first and last and last < first:
            first, last = named[0].first, named[0].last
    if first is None:
        if _TOMORROW.search(sentence):
            first = posted + timedelta(days=1)
        elif _NOW.search(sentence):
            first = posted
        elif last is None and _THIS_WEEKEND.search(sentence):
            first = posted + timedelta(days=max(0, 4 - posted.weekday()))
    return (None, last) if first and last and last < first else (first, last)


def _read(sentence: str, posted: date, game: _Game) -> Iterator[Event]:
    if game.is_another(sentence) or _PART.search(sentence):
        return
    if _OTHER_SHOP.search(sentence) and not _STEAM.search(sentence):
        return
    price = game.price.search(sentence)
    if price and not (
        _SALE.search(sentence)
        or _NOT_THE_GAMES_PRICE.search(sentence)
        or _NEGATED.search(sentence[: price.end()])
    ):
        first, last = _days_of(price, sentence, posted)
        if first and last is None:
            yield Event(EventKind.NEW_PRICE, first, None)
    period = _FREE_DAYS.search(sentence)
    phrase = period or game.free.search(sentence)
    if not phrase or _NEGATED.search(sentence[: phrase.start()]):
        return
    if period:
        of = _OF_A_NAME.match(sentence, period.end())
        if of and not game.names.match(sentence, of.end()):
            return
        if _ANOTHERS.search(game.names.sub("", sentence[: period.start()])):
            return
    elif not game.subject.search(sentence):
        return
    first, last = _days_of(phrase, sentence, posted)
    if first is None and last is None:
        return
    if period or last or _LIMITED.search(sentence):
        if last is None or last - (first or min(posted, last)) <= LONGEST_FREE_DAYS:
            yield Event(EventKind.FREE_DAYS, first, last)
    elif _GOES_FREE.search(sentence) and not _NOT_YET.search(sentence):
        yield Event(EventKind.FREE_TO_PLAY, first, None)


def find_events(title: str, body: str, *, posted: date, game: str) -> tuple[Event, ...]:
    """What a post says, each thing once. `game` is the game's name in config/games.yaml."""
    if not (_WORTH_READING.search(title) or _WORTH_READING.search(body)):
        return ()
    this = _game(game)
    titles, lines = list(_sentences(title)), list(_sentences(body))
    in_title = any(this.names.search(line) for line in titles)
    if not in_title and any(this.is_another(line) for line in titles):
        return ()  # the whole post is about another game
    found: list[Event] = []
    if in_title or any(this.names.search(line) for line in lines):
        for line in titles:
            found += [replace(event, titled=True) for event in _read(line, posted, this)]
    named = in_title
    for line in lines:
        named = named or bool(this.names.search(line))
        if named:
            found += _read(line, posted, this)
    groups = _grouped([(event, posted) for event in found])
    return tuple(
        Event(
            group[0][0].kind,
            min((e.first for e, _ in group if e.first), default=None),
            max((e.last for e, _ in group if e.last), default=None),
            any(e.titled for e, _ in group),
        )
        for group in groups
    )


def _span(event: Event, posted: date) -> tuple[date, date]:
    """Its days; "until March 24" without a first day has begun by the day it was posted."""
    first = event.first or min(posted, event.last or posted)
    return first, event.last or first


def _grouped(said: Sequence[tuple[Event, date]]) -> list[list[tuple[Event, date]]]:
    """The things said that are one event. A game goes free to play once; two posts of a season
    that give a new price give the same one; free days are one event when their days touch."""
    groups: list[list[tuple[Event, date]]] = []
    reach: dict[EventKind, date] = {}
    for event, posted in sorted(said, key=lambda s: (s[0].kind, _span(*s))):
        first, last = _span(event, posted)
        kind = event.kind
        if kind in reach and (kind is EventKind.FREE_TO_PLAY or first <= reach[kind]):
            groups[-1].append((event, posted))
        else:
            groups.append([(event, posted)])
            reach.pop(kind, None)
        margin = _SAME_PRICE if kind is not EventKind.FREE_DAYS else _TOUCHING
        if kind is EventKind.FREE_DAYS and event.last is None:
            margin = _A_WEEK
        reach[kind] = max(reach.get(kind, date.min), last + margin)
    return groups


def _is_only_for_a_while(
    event: Event, post: Announcement, free: Sequence[Sequence[tuple[Event, date]]]
) -> bool:
    """Whether "now free to play" was said of a few free days that other posts give."""
    if event.kind is not EventKind.FREE_TO_PLAY:
        return False
    day, _ = _span(event, post.posted)
    return any(
        min(_span(*s)[0] for s in days) - _TOUCHING <= day <= max(_span(*s)[1] for s in days)
        for days in free
    )


def join_events(posts: Iterable[Announcement]) -> tuple[GameEvent, ...]:
    """A game's events, first to last. A day that a post names wins over one that is only implied by
    the day of a post; the link goes to the first post that says it in its title, or else the first
    that says it."""
    said = [(event, post) for post in posts for event in post.events]
    free = _grouped([(e, post.posted) for e, post in said if e.kind is EventKind.FREE_DAYS])
    said = [s for s in said if not _is_only_for_a_while(*s, free)]
    links = {(event, post.posted): post.gid for event, post in reversed(said)}
    joined = []
    for group in _grouped([(event, post.posted) for event, post in said]):
        event, posted = min(group, key=lambda s: (not s[0].titled, s[1]))
        joined.append(
            GameEvent(
                event.kind,
                min(
                    (e.first for e, _ in group if e.first),
                    default=min(_span(e, on)[0] for e, on in group),
                ),
                max((e.last for e, _ in group if e.last), default=None),
                links[event, posted],
            )
        )
    return tuple(sorted(joined, key=lambda e: (e.first, e.kind)))
