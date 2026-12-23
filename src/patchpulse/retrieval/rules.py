"""The index rules (design D1), as dbt's `core.review_index` applies them (`dbt_project.yml` vars),
for the loader and the reports. A test keeps the two equal."""

from __future__ import annotations

# Long enough to be useful: 20 words, or 40 characters in the languages that don't put spaces
# between words (a 20-word English review has a median of 107 characters).
MIN_WORDS = 20
CHAR_LANGUAGES = ("schinese", "tchinese", "japanese", "thai")
MIN_CHARS = 40
# r1 kept a game's 40,000 latest eligible reviews and those around its patches and its launch, to
# fit a 1 GB cluster. r2 (23 Dec 2026) keeps every eligible review of a tracked game.
INDEX_RULES_VERSION = "r2"

# core.review_index's columns (design D1/D2), in the order they're written.
INDEX_COLUMNS = (
    "review_id", "appid", "day", "created_ts", "language", "voted_up", "playtime_bucket",
    "first_seen_run_id", "version", "aspects", "aspect_model_version", "rules_version",
    "fingerprint",
)  # fmt: skip


def eligible(language: str, text: str) -> bool:
    """Long enough to index, as `core.review_index` decides it. Words are counted by Python's
    whitespace split, which differs slightly from SQL's count of spaces (runs of spaces, tabs):
    for estimates on the snapshot only; the index set itself comes from dbt."""
    if language in CHAR_LANGUAGES:
        return len(text.rstrip()) >= MIN_CHARS
    return len(text.split()) >= MIN_WORDS
