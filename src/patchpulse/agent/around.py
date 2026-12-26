"""What came out or changed around a day: the list a report shows beside a change.

- `update`, `hotfix`: a release the studio posted, on its release day (ingest/patches.py);
- `content`: a post whose title says that something new is out, such as a paid expansion;
- `sale`: a Steam sale starts; `discount`: the game's own price drops for a while;
- `free_days`, `free_to_play`, `new_price`: from the studio's posts (ingest/events.py);
- `awards_week`: Steam Awards week starts or ends, which moves almost every game's reviews.

Being on the list says nothing about a cause. So the list always comes with how often a day of this
game has something of the same kinds as close to it (`share_as_close`).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from patchpulse.agent.bundle import GameData
from patchpulse.causal.awards import AWARDS_WEEKS
from patchpulse.ingest.patches import TREATMENT_TYPES, PatchType, launches_content

UPDATE, HOTFIX, CONTENT = "update", "hotfix", "content"
SALE, DISCOUNT, AWARDS = "sale", "discount", "awards_week"
RELEASES = frozenset({UPDATE, HOTFIX, CONTENT})
BEFORE_DAYS, AFTER_DAYS = 3, 1  # how close to the first day of a change something is listed
YEAR_DAYS = 365  # how far back "how often" looks
MIN_HISTORY_DAYS = 90  # with less than that before it, we don't say how often
KNOWN_PRICES = 0.9
_PRICE_GAP = 3  # days without a price record, at most, before a discount seen for the first time


@dataclass(frozen=True)
class Happening:
    kind: str
    first: date
    last: date | None = None
    title: str | None = None  # the post's, for a release
    gid: str | None = None  # Steam's id of the post that tells of it
    percent: int | None = None  # a discount's

    @property
    def days(self) -> tuple[date, ...]:
        """The days it changes something on: an awards week also ends."""
        if self.kind == AWARDS and self.last is not None:
            return self.first, self.last + timedelta(days=1)
        return (self.first,)


def _releases(game: GameData) -> list[Happening]:
    found = []
    for post in game.patches:
        kind = PatchType(post.patch_type)
        if kind in TREATMENT_TYPES:
            name = UPDATE
        elif kind is PatchType.HOTFIX:
            name = HOTFIX
        elif launches_content(post.title):
            name = CONTENT
        else:
            continue
        found.append(Happening(name, post.day, title=post.title, gid=post.gid))
    return found


def _sales(game: GameData) -> list[Happening]:
    """The first day of each Steam sale and of each discount. A discount that starts with a sale is
    told with it, and one first seen after a gap in the price records isn't dated."""
    found: list[Happening] = []
    on_sale, price, price_day = False, None, date.min
    for day in game.days:
        off = day.discount
        known = price is not None and (day.date - price_day).days <= _PRICE_GAP
        starts = off is not None and off > 0 and known and price == 0
        if day.sale and not on_sale:
            found.append(Happening(SALE, day.date, percent=off or None))
        elif starts and not (day.sale and found and found[-1].kind == SALE):
            found.append(Happening(DISCOUNT, day.date, percent=off))
        elif starts:  # the game joins a sale already running
            found[-1] = Happening(SALE, found[-1].first, percent=off)
        on_sale = day.sale
        if off is not None:
            price, price_day = off, day.date
    return found


def happenings(game: GameData) -> tuple[Happening, ...]:
    """Everything we follow about a game, in order. One post per kind and day: studios announce an
    update in several languages, parts and places."""
    events = [Happening(e.kind.value, e.first, e.last, gid=e.gid) for e in game.events]
    weeks = [Happening(AWARDS, first, last) for first, last in AWARDS_WEEKS]
    found = [*_releases(game), *_sales(game), *events, *weeks]
    unique: dict[tuple[str, date], Happening] = {}
    for item in found:
        unique.setdefault((item.kind, item.first), item)
    return tuple(sorted(unique.values(), key=lambda h: (h.first, h.kind)))


def close_to(
    items: Sequence[Happening], first: date, last: date, kinds: Collection[str] | None = None
) -> tuple[Happening, ...]:
    """Those with a day from `first` to `last`, both included."""
    return tuple(
        h
        for h in items
        if (kinds is None or h.kind in kinds) and any(first <= d <= last for d in h.days)
    )


def prices_known(game: GameData, first: date, last: date) -> bool:
    """Whether we have the game's price for nearly all of those days: without it, a discount that
    ran then isn't on the list."""
    known = sum(first <= d.date <= last and d.discount is not None for d in game.days)
    return known >= KNOWN_PRICES * ((last - first).days + 1)


def share_as_close(
    items: Sequence[Happening], kinds: Collection[str], length: int, first: date, last: date
) -> float:
    """The share, in percent, of the periods of `length` days within `first` to `last` that have
    something of these kinds."""
    starts = (last - first).days + 2 - length
    hit: set[int] = set()
    for item in items:
        if item.kind in kinds:
            for day in item.days:
                at = (day - first).days
                hit.update(range(max(0, at - length + 1), min(starts, at + 1)))
    return 100 * len(hit) / starts
