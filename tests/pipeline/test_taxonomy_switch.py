"""A change of taxonomy as the nightly run sees it: what the site's aspect table and the stored
scores say. On the SQL Server container; the real tables' rebuild is in test_dbt_aspects.py."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, insert, text

from patchpulse.db import tables
from patchpulse.labeling.taxonomy import ASPECTS, V1_ASPECTS
from patchpulse.pipeline.taxonomy_switch import scored_in_old_taxonomy_only, switch_pending

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 23, 12, 0, 0)
EDITED = NOW + timedelta(hours=1)


def review(rid: int, updated: datetime = NOW) -> dict[str, Any]:
    return {
        "recommendation_id": rid,
        "timestamp_updated": updated,
        "appid": 553850,
        "author_hash": "a" * 64,
        "language": "english",
        "review_text": "the game stutters",
        "timestamp_created": NOW,
        "voted_up": False,
        "votes_up": 0,
        "votes_funny": 0,
        "weighted_vote_score": 0.0,
        "comment_count": 0,
        "steam_purchase": True,
        "received_for_free": False,
        "written_during_early_access": False,
        "first_seen_run_id": 1,
        "last_seen_run_id": 1,
    }


def score(rid: int, aspects: tuple[str, ...], updated: datetime = NOW) -> dict[str, Any]:
    old = aspects is V1_ASPECTS
    return {
        "recommendation_id": rid,
        "timestamp_updated": updated,
        "model_version": "s0-old" if old else "s0-new",
        "model_name": "aspect-classifier",
        "scored_run_id": 1 if old else 2,
        "scored_at": NOW,
        **{f"p_{code}": 0.5 for code in aspects},
        **{f"l_{code}": True for code in aspects},
    }


def test_reviews_scored_in_the_old_taxonomy_only_are_counted(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        connection.execute(
            insert(tables.steam_review),
            [review(rid) for rid in (1, 2, 3, 4)] + [review(4, EDITED)],
        )
        for row in (
            score(1, V1_ASPECTS),
            score(2, V1_ASPECTS),
            score(2, ASPECTS),
            score(4, V1_ASPECTS),  # before its edit: tonight's scoring has the new version to do
        ):
            connection.execute(insert(tables.review_aspect_score), [row])

    with migrated_engine.connect() as connection:
        assert scored_in_old_taxonomy_only(connection) == 1  # review 1; review 3 has no score


def test_the_site_table_says_which_taxonomy_it_is_in(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        assert not switch_pending(connection)  # dbt never ran here
        connection.execute(
            text("CREATE TABLE mart.daily_aspect_share (aspect_key nvarchar(32) NOT NULL)")
        )
        assert not switch_pending(connection)  # nothing to rebuild
        connection.execute(
            text("INSERT INTO mart.daily_aspect_share VALUES (:code)"),
            [{"code": code} for code in ASPECTS],
        )
        assert not switch_pending(connection)
        connection.execute(text("INSERT INTO mart.daily_aspect_share VALUES ('off_topic')"))
        assert switch_pending(connection)
