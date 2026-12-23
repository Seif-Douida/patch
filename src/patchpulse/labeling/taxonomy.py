"""The aspect taxonomy (spec §7.1): the one list the app, the teacher, the students and dbt share.

A review can mention zero or more aspects; one that mentions none gives no reason for its verdict.
The order is fixed: it is the column order of every label matrix and probability array, so
changing it is a new taxonomy version.

`ASPECTS` is version 2, agreed on 22 Dec 2026: gameplay, story and platform each split in two, mods,
community and enjoyment are new, and jokes no longer have an aspect of their own. `V1_ASPECTS` is
what October's gold and silver sets, Gemma and Gemini Decision 1 were asked: their files and
reports stay as they are.
"""

from __future__ import annotations

from collections.abc import Sequence

TAXONOMY_VERSION = "v2"

# As the site and the labelling app call them.
ASPECT_NAMES: dict[str, str] = {
    "performance": "Performance",
    "stability_bugs": "Stability and bugs",
    "balance_difficulty": "Balance and difficulty",
    "gameplay_design": "Gameplay and level design",
    "enjoyment": "Fun and enjoyment",
    "content": "Content",
    "mods": "Mods",
    "monetization": "Monetization",
    "online_servers": "Online and servers",
    "community": "Community and co-op",
    "story_characters": "Story and characters",
    "graphics_sound": "Graphics and sound",
    "ux_controls": "UX and controls",
    "access_drm": "Access and DRM",
    "developer_trust": "Developer trust",
}
ASPECTS: tuple[str, ...] = tuple(ASPECT_NAMES)

V1_ASPECTS: tuple[str, ...] = (
    "performance",
    "stability_bugs",
    "gameplay_balance",
    "content",
    "monetization",
    "online_servers",
    "story_world",
    "ux_controls",
    "platform_policy",
    "off_topic",
)

# An aspect only the current taxonomy has. In `raw.review_aspect_score` and `raw.teacher_label` its
# columns are NULL in the rows written under version 1, which is how the two are told apart.
NEW_ASPECT = "enjoyment"

NONE = "none"  # the label cell of a review with no aspect
# The name its share goes by beside the aspects' ("Gives no reason" on the site).
NO_REASON = "no_reason"


def parse_aspects(cell: str, known: Sequence[str] = ASPECTS) -> frozenset[str]:
    """`performance|content` or `none`; anything else is an error, never a guess. `known` is the
    list the labels were made under (`V1_ASPECTS` for October's)."""
    parts = [part.strip() for part in str(cell).split("|") if part.strip()]
    if parts == [NONE]:
        return frozenset()
    if NONE in parts:
        raise ValueError(f"'none' can't be combined with aspect codes: {cell!r}")
    unknown = [part for part in parts if part not in known]
    if unknown or not parts:
        raise ValueError(f"unknown aspect code(s) {unknown or [cell]}; known: {', '.join(known)}")
    return frozenset(parts)


def format_aspects(aspects: frozenset[str], known: Sequence[str] = ASPECTS) -> str:
    return "|".join(code for code in known if code in aspects) or NONE
