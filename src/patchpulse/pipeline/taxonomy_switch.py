"""A change of taxonomy, as the nightly run sees it: is the site still in the old one, and how many
reviews have no score in the new one yet? SQL only."""

from __future__ import annotations

from sqlalchemy import Connection, text

from patchpulse.labeling.taxonomy import ASPECTS, NEW_ASPECT

# The site's aspect table is built from the scores, so its aspects say which taxonomy it's in. A
# database dbt has never built has no such table.
_MART_IN_ANOTHER_TAXONOMY = f"""
IF OBJECT_ID('mart.daily_aspect_share') IS NULL
    SELECT 0
ELSE
    SELECT CASE WHEN EXISTS (
        SELECT 1 FROM mart.daily_aspect_share
        WHERE aspect_key NOT IN ({", ".join(f"'{code}'" for code in ASPECTS)})
    ) THEN 1 ELSE 0 END
"""  # noqa: S608 - SQL from constants
_OLD_TAXONOMY_ONLY = f"""
SELECT COUNT(*)
FROM raw.steam_review AS r
WHERE NOT EXISTS (
        SELECT 1 FROM raw.steam_review AS newer
        WHERE newer.recommendation_id = r.recommendation_id
          AND newer.timestamp_updated > r.timestamp_updated)
  AND EXISTS (
        SELECT 1 FROM raw.review_aspect_score AS s
        WHERE s.recommendation_id = r.recommendation_id
          AND s.timestamp_updated = r.timestamp_updated)
  AND NOT EXISTS (
        SELECT 1 FROM raw.review_aspect_score AS s
        WHERE s.recommendation_id = r.recommendation_id
          AND s.timestamp_updated = r.timestamp_updated
          AND s.p_{NEW_ASPECT} IS NOT NULL)
"""  # noqa: S608 - SQL from constants


def switch_pending(connection: Connection) -> bool:
    """Whether the site's aspect table still holds another taxonomy's aspects."""
    return bool(connection.execute(text(_MART_IN_ANOTHER_TAXONOMY)).scalar_one())


def scored_in_old_taxonomy_only(connection: Connection) -> int:
    """The reviews whose latest version has a score, but none in the current taxonomy. It reads
    every review, so it is asked only while the switch is pending."""
    count: int = connection.execute(text(_OLD_TAXONOMY_ONLY)).scalar_one()
    return count
