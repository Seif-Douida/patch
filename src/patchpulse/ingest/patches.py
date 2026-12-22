"""Rules-first patch classifier (spec §6.1). Version `rules-v3` (22 Dec 2026).

A treatment candidate is a public release of a game update, on its release day. Rules, first
match wins; only the title, the tags, the feed and the game are read to decide what a post is:

0. Only official posts (`steam_community_announcements`) can be patches; GetNewsForApp mixes in
   press articles, which mention "hotfix" and "update" too.
1. Test builds are not public patches: beta, stress test, playtest, public test, a test server
   or branch, experimental.
2. "Hotfix" means `hotfix`.
3. Announcements are not releases: a post that something is coming, upcoming or incoming, an
   announcement, preview, showcase, maintenance notice, delay or postponement, a dev diary,
   livestream or "releasing", "an update on/regarding/about", plans, a roadmap, or a date it
   will be available, launch or arrive. Such posts made false patches or started real ones days
   early (Wilds' Title Update 3 showcase, six days before it shipped).
4. A studio's own release-title style, for the tracked games whose release posts no general
   rule recognises (STUDIO_RELEASE_TITLES), means `major_update`. For a studio whose other posts
   carry build numbers or the `patchnotes` tag too (STUDIO_PATCH_TITLES), rules 5 and 6 don't
   apply: only its own patch-notes titles mean `patch`.
5. Major-update signals: "major update", "remaster(ed)", an update "out now", or a version whose
   minor parts are all zero (7.0, 7.0.0).
6. The `patchnotes` tag, a version number, or the word "patch" means `patch`.
7. Sales, merchandise, awards and sales milestones mean `marketing`; anniversaries, festivals
   and events mean `event`.
8. Anything else is `other` and flagged ambiguous (the spec's LLM fallback isn't built).

A version number counts only when it reads as a build: three or more parts (6.0.3, 01.002.105),
a build suffix (1.5.4f1, 5.00c), or marked as a version (v, ver., version, update or patch just
before it; a colon, bracket or any dash just before it; or opening the title). A bare two-part
number after a word is a name ("Economy 2.0", "Photo Mode Challenge 3.0"), and a count is not a
build ("1.2M copies sold", "1.5x rewards", "1.5 million players").

A general "out now" or "Introducing" rule was tried and dropped: on the comparison games it
marked other games' launches, soundtracks, DLC and merchandise as patches (8 Nov 2026).

Two studios post before they ship: Battlefield 6's notes come out 1 to 5 days early. For them the
body is read once a post counts as a patch, for the day it names (`release_day`); a post that names
none ships on the day it was posted.

Only `major_update` and `patch` are treatment candidates for the causal analysis. Changing a
rule or a studio's style changes the version: the nightly reclassifies every stored post once.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from enum import StrEnum

from patchpulse.ingest.models import NewsItem

CLASSIFIER_VERSION = "rules-v3"
OFFICIAL_FEED = "steam_community_announcements"


class PatchType(StrEnum):
    MAJOR_UPDATE = "major_update"
    PATCH = "patch"
    HOTFIX = "hotfix"
    EVENT = "event"
    MARKETING = "marketing"
    OTHER = "other"


TREATMENT_TYPES = frozenset({PatchType.MAJOR_UPDATE, PatchType.PATCH})


@dataclass(frozen=True)
class Classification:
    patch_type: PatchType
    rule: str
    ambiguous: bool = False
    release_day: date | None = None  # the day the post says it ships; None: the day it was posted

    @property
    def is_treatment_candidate(self) -> bool:
        return self.patch_type in TREATMENT_TYPES


BATTLEFIELD_6, PATH_OF_EXILE_2 = 2807960, 2694490

# The tracked games whose studios title their release posts in a way no general rule can read
# (each checked on the post bodies, 8 Nov and 22 Dec 2026).
STUDIO_RELEASE_TITLES: Mapping[int, re.Pattern[str]] = {
    # No Man's Sky: "Introducing...No Man's Sky: RELICS" is "available to download free ... from
    # today"; an "Introducing..." Expedition is a timed event.
    275850: re.compile(r"^introducing\b(?!.*\bexpedition\b)", re.IGNORECASE),
    # Helldivers 2: "Into the Unjust - Out Now!" (2 Sep 2025); a Warbond is a paid pack.
    553850: re.compile(r"^(?!.*\bwarbond\b).*\bout now\b", re.IGNORECASE),
    # Deep Rock Galactic: "Season 06: 'Relics of Hoxxes' is NOW LIVE!".
    548430: re.compile(r"^season \d+\b.*\b(now live|is live|live now)\b", re.IGNORECASE),
    # Path of Exile 2: each big update gets a "... Launches Soon" post on its day ("Fully Releases
    # Soon" for 1.0). The two of 2025 without one are named by the post that gave their hour.
    PATH_OF_EXILE_2: re.compile(
        r"\blaunches\b.*\bsoon\b|\bfully releases soon\b"
        r"|^path of exile 2: dawn of the hunt twitch drops$|^the third edict launch twitch drops\b",
        re.IGNORECASE,
    ),
}

# The games whose patch notes have titles of their own, while their status reports, teasers and
# community posts name builds as well: "1.4.3.0 Known Issues", "Content Update 0.2.0 New Teasers".
STUDIO_PATCH_TITLES: Mapping[int, re.Pattern[str]] = {
    BATTLEFIELD_6: re.compile(r"^battlefield 6 (?:game )?update \d", re.IGNORECASE),
    PATH_OF_EXILE_2: re.compile(
        r"\bpatch (?:notes|summary)\b|\bpatch \d[\d.]*[a-z]? live now\b", re.IGNORECASE
    ),
}
# The games whose patches are posted before they ship, and how far ahead a day can be the patch's.
RELEASE_DAY_GAMES = frozenset({BATTLEFIELD_6, PATH_OF_EXILE_2})
RELEASE_DAY_WITHIN = timedelta(days=14)

_VERSION = re.compile(r"\b[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:[a-z]\d+)?\b")
# A build's suffix is lowercase: a letter and digits (1.5.4f1) or one letter (5.00c), never k, m or
# x, which make counts and multipliers (4.5k, 1.2M, 1.5x); a number before million, thousand or
# billion is a count too. Any dash marks a version: Steam titles often use en and em dashes.
_SUFFIX = r"(?:[a-z]\d+|[a-jln-wyz])"
_END = r"(?![\w%])(?!\s*(?i:million|thousand|billion)\b)"
_BUILD = re.compile(
    r"(?:^|[:(\[]\s*|[-\u2013\u2014]\s*|\b(?i:v|ver\.?|version|update|patch)\s*)"
    rf"(?i:v)?\d+\.\d+(?:\.\d+)*{_SUFFIX}?{_END}"
    rf"|\b\d+\.\d+\.\d+(?:\.\d+)*{_SUFFIX}?{_END}"
    rf"|\b\d+\.\d+{_SUFFIX}{_END}"
)
_TEST_BUILD = re.compile(
    r"\bbeta\b|\bstress test|\bplaytest|\bpublic test|\btest (?:server|branch)|\bexperimental\b",
    re.IGNORECASE,
)
_HOTFIX = re.compile(r"\bhot-?fix", re.IGNORECASE)
_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_MONTH = "|".join(sorted({*_MONTHS, *(m[:3] for m in _MONTHS)}, key=len, reverse=True))
# "January 20", "April 4th", "Dec 11", "11 November". Capitalised only: "may 5" is a verb.
_NAMED_DAY = re.compile(
    rf"\b(?P<month>{_MONTH})\.? (?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b"
    rf"|\b(?P<day_first>\d{{1,2}})(?:st|nd|rd|th)? (?P<month_last>{_MONTH})\b"
)
_TOMORROW = re.compile(r"\btomorrow\b", re.IGNORECASE)
_DAYS = (
    "monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may"
    "|june|july|august|september|october|november|december"
)
_ANNOUNCEMENT = re.compile(
    r"\bcoming\b|\bupcoming\b|\bincoming\b|\bannounc|\bpreview\b|\bshowcase\b|\bmaintenance\b"
    r"|\bdelay|\bpostpone|\bdev(?:eloper)? diary|\blivestream|\breleasing\b"
    r"|\ban update (?:on|regarding|about)\b|\bplans\b|\broadmap\b"
    rf"|\b(?:available|launches|arrives)\s+(?:on\s+)?(?:{_DAYS})\b",
    re.IGNORECASE,
)
_MAJOR = re.compile(r"\bmajor update\b|\bremaster", re.IGNORECASE)
_UPDATE_OUT_NOW = re.compile(
    r"\bupdate\b.*\b(out now|is live|now live|available now)\b", re.IGNORECASE
)
_PATCH_WORD = re.compile(r"\bpatch\b", re.IGNORECASE)
_MARKETING = re.compile(
    r"\bsale\b|\bsave \d+%|\d+% off|\bdiscount|\bmerch|\bawards?\b|\bvote\b|copies sold"
    r"|\btrailer\b|\bwishlist|\bpre-?order|\bbundle\b",
    re.IGNORECASE,
)
_EVENT = re.compile(
    r"\banniversary\b|\bfestival\b|\bevent\b|\bcelebrat|\bexpedition\b|\btournament\b",
    re.IGNORECASE,
)


def _is_major_version(title: str) -> bool:
    for build in _BUILD.finditer(title):
        match = _VERSION.search(build.group(0))
        if match is None:
            continue
        major, minor, patch = match.group(1), match.group(2), match.group(3)
        if int(major) >= 1 and int(minor) == 0 and (patch is None or int(patch) == 0):
            return True
    return False


def _named_release_day(body: str, posted: date) -> date | None:
    """The first day the notes name from the day of the post to RELEASE_DAY_WITHIN after it, else
    the day after the post if they say "tomorrow" (a named day is safer: "tomorrow" is written in
    the studio's own time zone)."""
    for match in _NAMED_DAY.finditer(body):
        name = match["month"] or match["month_last"]
        month = next(n for n, full in enumerate(_MONTHS, start=1) if full.startswith(name))
        for year in (posted.year, posted.year + 1):  # notes of late December name January days
            try:
                day = date(year, month, int(match["day"] or match["day_first"]))
            except ValueError:
                continue
            if posted <= day <= posted + RELEASE_DAY_WITHIN:
                return day
    return posted + timedelta(days=1) if _TOMORROW.search(body) else None


def classify(item: NewsItem) -> Classification:
    result = _classify(item)
    if result.is_treatment_candidate and item.appid in RELEASE_DAY_GAMES:
        day = _named_release_day(item.contents, item.published_at.date())
        return replace(result, release_day=day)
    return result


def _classify(item: NewsItem) -> Classification:
    title = item.title
    if item.feedname != OFFICIAL_FEED:
        return Classification(PatchType.OTHER, "not_official")
    if _TEST_BUILD.search(title):
        return Classification(PatchType.OTHER, "test_build")
    if _HOTFIX.search(title):
        return Classification(PatchType.HOTFIX, "hotfix_keyword")
    if _ANNOUNCEMENT.search(title):
        return Classification(PatchType.OTHER, "announcement")
    studio = STUDIO_RELEASE_TITLES.get(item.appid)
    if studio is not None and studio.search(title):
        return Classification(PatchType.MAJOR_UPDATE, "studio_release_title")
    own_notes = STUDIO_PATCH_TITLES.get(item.appid)
    if own_notes is not None:
        if own_notes.search(title):
            return Classification(PatchType.PATCH, "studio_patch_title")
    elif _MAJOR.search(title) or _UPDATE_OUT_NOW.search(title) or _is_major_version(title):
        return Classification(PatchType.MAJOR_UPDATE, "major_update_signal")
    elif "patchnotes" in item.tags or _BUILD.search(title) or _PATCH_WORD.search(title):
        return Classification(PatchType.PATCH, "patch_signal")
    if _MARKETING.search(title):
        return Classification(PatchType.MARKETING, "marketing_keyword")
    if _EVENT.search(title):
        return Classification(PatchType.EVENT, "event_keyword")
    return Classification(PatchType.OTHER, "no_rule", ambiguous=True)
