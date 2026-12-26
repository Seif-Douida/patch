"""Loading Steam data into the raw and ops tables (integration, on the SQL Server container)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, insert, inspect, text

from patchpulse.db import tables
from patchpulse.ingest.coverage import Coverage
from patchpulse.ingest.day_counts import DayCounts
from patchpulse.ingest.events import Event, EventKind, GameEvent
from patchpulse.ingest.games import Game, Role
from patchpulse.ingest.load import (
    last_count_days,
    news_without_events,
    oldest_official_post,
    purge_raw_pages,
    read_coverage,
    record_dq,
    record_page,
    store_day_counts,
    stored_events,
    stored_news_without,
    upsert_classifications,
    upsert_events,
    upsert_games,
    upsert_news,
    upsert_prices,
    upsert_reviews,
    write_coverage,
)
from patchpulse.ingest.models import NewsItem, PriceSnapshot, RawPage, ReviewRecord
from patchpulse.ingest.patches import (
    CLASSIFIER_VERSION,
    OFFICIAL_FEED,
    Classification,
    PatchType,
)

pytestmark = pytest.mark.integration

CREATED = datetime(2026, 9, 20, 12, 0, tzinfo=UTC)


def review(rid: int, *, updated: datetime = CREATED, votes_funny: int = 0) -> ReviewRecord:
    return ReviewRecord(
        recommendation_id=rid,
        appid=553850,
        author_hash="a" * 64,
        author_num_games_owned=10,
        author_num_reviews=2,
        author_playtime_forever=600,
        author_playtime_at_review=300,
        author_playtime_last_two_weeks=5,
        language="english",
        review_text=f"review {rid}",
        timestamp_created=CREATED,
        timestamp_updated=updated,
        voted_up=True,
        votes_up=3,
        votes_funny=votes_funny,
        weighted_vote_score=0.52,
        comment_count=0,
        steam_purchase=True,
        received_for_free=False,
        written_during_early_access=False,
        primarily_steam_deck=None,
    )


def rows(engine: Engine, sql: str) -> list[Any]:
    with engine.connect() as connection:
        return list(connection.execute(text(sql)))


def test_table_definitions_match_the_migrated_schema(migrated_engine: Engine) -> None:
    inspector = inspect(migrated_engine)
    for table in tables.metadata.sorted_tables:
        migrated = {c["name"] for c in inspector.get_columns(table.name, schema=table.schema)}
        assert migrated == set(table.columns.keys()), table.fullname


def test_upsert_reviews_keeps_one_row_per_version_and_updates_last_seen(
    migrated_engine: Engine,
) -> None:
    with migrated_engine.begin() as connection:
        assert upsert_reviews(connection, [review(1), review(2)], run_id=1) == 2
    with migrated_engine.begin() as connection:
        assert upsert_reviews(connection, [review(1)], run_id=2) == 0

    stored = rows(
        migrated_engine,
        "SELECT recommendation_id, first_seen_run_id, last_seen_run_id FROM raw.steam_review "
        "ORDER BY recommendation_id",
    )
    assert [tuple(r) for r in stored] == [(1, 1, 2), (2, 1, 1)]


def test_reseen_review_refreshes_its_vote_counts(migrated_engine: Engine) -> None:
    # Votes change without the review being edited (timestamp_updated stays the same).
    with migrated_engine.begin() as connection:
        upsert_reviews(connection, [review(1)], run_id=1)
        later = review(1).model_copy(update={"votes_up": 40, "weighted_vote_score": 0.9})
        upsert_reviews(connection, [later], run_id=2)

    (stored,) = rows(migrated_engine, "SELECT votes_up, weighted_vote_score FROM raw.steam_review")
    assert tuple(stored) == (40, 0.9)


def test_edited_review_adds_a_new_version(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        upsert_reviews(connection, [review(1)], run_id=1)
        upsert_reviews(connection, [review(1, updated=CREATED + timedelta(days=2))], run_id=2)

    assert rows(migrated_engine, "SELECT COUNT(*) FROM raw.steam_review")[0][0] == 2


def test_huge_vote_counts_fit(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        upsert_reviews(connection, [review(1, votes_funny=4294967295)], run_id=1)

    assert rows(migrated_engine, "SELECT votes_funny FROM raw.steam_review")[0][0] == 4294967295


def test_record_page_stores_the_payload_and_request(migrated_engine: Engine) -> None:
    page = RawPage("reviews", 553850, {"cursor": "*"}, 200, {"success": 1, "reviews": []}, 0)
    with migrated_engine.begin() as connection:
        record_page(connection, page, run_id=5)

    (stored,) = rows(
        migrated_engine,
        "SELECT run_id, source, appid, http_status, request, payload, n_items FROM raw.steam_page",
    )
    assert (stored.run_id, stored.source, stored.appid, stored.http_status) == (
        5,
        "reviews",
        553850,
        200,
    )
    assert json.loads(stored.request) == {"cursor": "*"}
    assert json.loads(stored.payload) == {"success": 1, "reviews": []}


def test_coverage_round_trips(migrated_engine: Engine) -> None:
    coverage = Coverage(
        covered_from=datetime(2024, 10, 1, tzinfo=UTC),
        covered_to=datetime(2026, 9, 28, 3, 0, tzinfo=UTC),
    )
    with migrated_engine.begin() as connection:
        assert read_coverage(connection, 553850) is None
        write_coverage(connection, 553850, coverage, run_id=1)
        write_coverage(connection, 553850, coverage, run_id=2)  # upsert, not a duplicate
        assert read_coverage(connection, 553850) == coverage


def test_upsert_games_updates_changed_fields(migrated_engine: Engine) -> None:
    game = Game(
        appid=553850,
        name="Helldivers 2",
        genres=["Action"],
        role=Role.TRACKED,
        backfill_start=date(2024, 10, 1),
    )
    with migrated_engine.begin() as connection:
        upsert_games(connection, [game], run_id=1)
        upsert_games(connection, [game.model_copy(update={"role": Role.BOTH})], run_id=2)

    stored = rows(migrated_engine, "SELECT appid, role, genres, updated_run_id FROM raw.game")
    assert [tuple(r) for r in stored] == [(553850, "both", "Action", 2)]


def test_upsert_news_inserts_and_updates_last_seen(migrated_engine: Engine) -> None:
    item = NewsItem(
        gid="5812",
        appid=553850,
        title="Patch 7.1.1",
        url="https://example.com/p",
        contents="Fixes",
        published_at=CREATED,
        feedname="steam_community_announcements",
        feedlabel="Community Announcements",
        tags=["patchnotes"],
    )
    with migrated_engine.begin() as connection:
        assert upsert_news(connection, [item], run_id=1) == 1
        assert upsert_news(connection, [item], run_id=2) == 0

    stored = rows(
        migrated_engine, "SELECT gid, tags, first_seen_run_id, last_seen_run_id FROM raw.steam_news"
    )
    assert [tuple(r) for r in stored] == [("5812", '["patchnotes"]', 1, 2)]


def test_upsert_prices_is_idempotent_per_day_and_records_failures(migrated_engine: Engine) -> None:
    snapshots = {
        1091500: PriceSnapshot(currency="USD", initial=5999, final=2999, discount_percent=50),
        553850: None,
    }
    with migrated_engine.begin() as connection:
        upsert_prices(connection, snapshots, snapshot_date=date(2026, 9, 28), run_id=1)
        upsert_prices(connection, snapshots, snapshot_date=date(2026, 9, 28), run_id=2)

    stored = rows(
        migrated_engine,
        "SELECT appid, ok, currency, final_price, discount_percent, run_id FROM raw.steam_price "
        "ORDER BY appid",
    )
    assert [tuple(r) for r in stored] == [
        (553850, False, None, None, None, 2),
        (1091500, True, "USD", 2999, 50, 2),
    ]


def test_purge_removes_only_pages_older_than_the_cutoff(migrated_engine: Engine) -> None:
    page = RawPage("news", 1, {}, 200, {}, 0)
    with migrated_engine.begin() as connection:
        record_page(connection, page, run_id=1)
        record_page(connection, page, run_id=2)
        connection.execute(
            text("UPDATE raw.steam_page SET fetched_at = '2026-08-01' WHERE run_id = 1")
        )
        removed = purge_raw_pages(connection, older_than=datetime(2026, 8, 29, tzinfo=UTC))

    assert removed == 1
    assert [r[0] for r in rows(migrated_engine, "SELECT run_id FROM raw.steam_page")] == [2]


def test_upsert_classifications_keeps_one_row_per_item_and_version(
    migrated_engine: Engine,
) -> None:
    patch = Classification(PatchType.PATCH, "patch_signal")
    unclear = Classification(PatchType.OTHER, "no_rule", ambiguous=True)
    with migrated_engine.begin() as connection:
        upsert_classifications(connection, {"10": patch, "11": unclear}, run_id=1)
        dated = replace(patch, release_day=date(2026, 1, 20))
        upsert_classifications(connection, {"10": dated}, run_id=2)

    stored = rows(
        migrated_engine,
        "SELECT gid, classifier_version, patch_type, is_treatment_candidate, ambiguous, run_id, "
        "release_day FROM raw.news_classification ORDER BY gid",
    )
    assert [tuple(r) for r in stored] == [
        ("10", CLASSIFIER_VERSION, "patch", True, False, 2, date(2026, 1, 20)),
        ("11", CLASSIFIER_VERSION, "other", False, True, 1, None),
    ]


def test_record_dq(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        record_dq(
            connection, run_id=3, check="cursor_repeat", appid=553850, severity="warn", detail="x"
        )

    stored = rows(
        migrated_engine, "SELECT run_id, check_name, appid, severity FROM ops.data_quality_result"
    )
    assert [tuple(r) for r in stored] == [(3, "cursor_repeat", 553850, "warn")]


FETCHED = datetime(2026, 10, 22, 3, tzinfo=UTC)


def test_a_counted_day_fetched_again_replaces_the_stored_one(migrated_engine: Engine) -> None:
    day = date(2026, 10, 20)
    with migrated_engine.begin() as connection:
        store_day_counts(connection, DayCounts(7, day, 5, 1), run_id=1, fetched_at=FETCHED)
        store_day_counts(connection, DayCounts(7, day, 6, 1), run_id=2, fetched_at=FETCHED)

    stored = rows(
        migrated_engine,
        "SELECT appid, [day], positive, negative, fetched_run_id FROM raw.steam_review_daily",
    )
    assert [tuple(r) for r in stored] == [(7, day, 6, 1, 2)]


def test_last_count_days_take_the_later_of_raw_and_the_seed(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        assert last_count_days(connection) == {}  # nothing stored, no seed loaded yet
        store_day_counts(
            connection, DayCounts(7, date(2026, 10, 20), 5, 1), run_id=1, fetched_at=FETCHED
        )
        store_day_counts(
            connection, DayCounts(9, date(2026, 10, 2), 5, 1), run_id=1, fetched_at=FETCHED
        )
        # What `dbt seed` loads into core (dbt_project.yml's column types).
        connection.execute(
            text(
                "CREATE TABLE core.donor_daily_counts "
                "(appid int, [day] date, positive int, negative int)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO core.donor_daily_counts VALUES "
                "(7, '2026-10-01', 1, 1), (7, '2026-10-21', 1, 1), (8, '2026-10-21', 1, 1), "
                "(9, '2026-10-01', 1, 1)"
            )
        )

        last = last_count_days(connection)

    assert last == {7: date(2026, 10, 21), 8: date(2026, 10, 21), 9: date(2026, 10, 2)}


def post(gid: str, appid: int, published: datetime, feedname: str = OFFICIAL_FEED) -> NewsItem:
    return NewsItem(
        gid=gid,
        appid=appid,
        title=f"Post {gid}",
        url="https://example.com/p",
        contents="",
        published_at=published,
        feedname=feedname,
        feedlabel="",
        tags=[],
    )


def test_oldest_official_post_ignores_press(migrated_engine: Engine) -> None:
    # Where the nightly pages back from (the patch-history fix, 4 Nov 2026): official posts only.
    with migrated_engine.begin() as connection:
        upsert_news(
            connection,
            [
                post("1", 553850, datetime(2025, 5, 1, 12, tzinfo=UTC)),
                post("2", 553850, datetime(2025, 3, 1, 12, tzinfo=UTC)),
                post("3", 553850, datetime(2024, 1, 1, 12, tzinfo=UTC), "PC Gamer"),
                post("4", 949230, datetime(2024, 6, 1, 12, tzinfo=UTC), "PC Gamer"),
            ],
            run_id=1,
        )

    with migrated_engine.connect() as connection:
        assert oldest_official_post(connection, 553850) == datetime(2025, 3, 1, 12, tzinfo=UTC)
        assert oldest_official_post(connection, 949230) is None


FREE = Event(EventKind.FREE_DAYS, date(2026, 5, 1), date(2026, 5, 5))


def classified(gid: str, version: str) -> dict[str, Any]:
    return {
        "gid": gid,
        "classifier_version": version,
        "patch_type": "patch",
        "is_treatment_candidate": True,
        "rule": "patch_signal",
        "ambiguous": False,
        "run_id": 1,
    }


def test_stored_news_without_a_version_lists_only_unclassified(migrated_engine: Engine) -> None:
    # A classifier version bump reclassifies every stored post once (rules-v2, 8 Nov 2026).
    notes = post("1", 553850, datetime(2025, 5, 1, 12, tzinfo=UTC)).model_copy(
        update={"title": "Patch 1.2.3", "tags": ["patchnotes"]}
    )
    press = post("2", 553850, datetime(2025, 3, 1, 12, tzinfo=UTC), "PC Gamer")
    done = post("3", 949230, datetime(2025, 4, 1, 12, tzinfo=UTC))
    with migrated_engine.begin() as connection:
        upsert_news(connection, [notes, press, done], run_id=1)
        connection.execute(
            insert(tables.news_classification),
            [classified(gid, "rules-v1") for gid in ("1", "2", "3")]
            + [classified("3", "rules-v2")],
        )

    with migrated_engine.connect() as connection:
        found = stored_news_without(connection, "rules-v2")

    assert [(i.gid, i.title, i.tags, i.feedname, i.published_at) for i in found] == [
        ("2", "Post 2", [], "PC Gamer", datetime(2025, 3, 1, 12, tzinfo=UTC)),
        ("1", "Patch 1.2.3", ["patchnotes"], OFFICIAL_FEED, datetime(2025, 5, 1, 12, tzinfo=UTC)),
    ]
    assert all(i.contents == "" and i.appid == 553850 for i in found)


def test_events_are_read_once_a_version_from_tracked_games_official_posts(
    migrated_engine: Engine,
) -> None:
    body = "Helldivers 2 is free from May 1 to May 5."  # invented
    posts = [
        post("1", 553850, datetime(2026, 4, 28, 12, tzinfo=UTC)).model_copy(
            update={"contents": body}
        ),
        post("2", 553850, datetime(2026, 4, 29, 12, tzinfo=UTC)),
        post("3", 553850, datetime(2026, 4, 30, 12, tzinfo=UTC), "PC Gamer"),
        post("4", 949230, datetime(2026, 4, 30, 12, tzinfo=UTC)),
        post("5", 255710, datetime(2026, 4, 30, 12, tzinfo=UTC)),  # a comparison game
    ]
    tracked = [553850, 949230]
    with migrated_engine.begin() as connection:
        upsert_news(connection, posts, run_id=1)
        unread = news_without_events(connection, tracked)
        assert [(p.gid, p.contents) for p in unread] == [("1", body), ("2", ""), ("4", "")]
        upsert_events(connection, {"1": (FREE,), "2": ()}, run_id=1)
        assert [p.gid for p in news_without_events(connection, tracked)] == ["4"]
        connection.execute(text("UPDATE raw.news_event SET finder_version = 'events-v0'"))
        assert [p.gid for p in news_without_events(connection, tracked)] == ["1", "2", "4"]


def test_stored_events_are_joined_per_game(migrated_engine: Engine) -> None:
    longer = Event(EventKind.FREE_DAYS, None, date(2026, 5, 6), titled=True)
    price = Event(EventKind.NEW_PRICE, date(2026, 6, 2), None)
    with migrated_engine.begin() as connection:
        upsert_news(
            connection,
            [
                post("1", 553850, datetime(2026, 4, 28, 12, tzinfo=UTC)),
                post("2", 553850, datetime(2026, 5, 4, 12, tzinfo=UTC)),
                post("4", 949230, datetime(2026, 6, 1, 12, tzinfo=UTC)),
            ],
            run_id=1,
        )
        upsert_events(connection, {"1": (FREE,), "2": (longer,), "4": ()}, run_id=1)
        upsert_events(connection, {"4": (price,)}, run_id=2)  # the studio edited its post

        assert stored_events(connection) == {
            553850: (GameEvent(EventKind.FREE_DAYS, date(2026, 5, 1), date(2026, 5, 6), "2"),),
            949230: (GameEvent(EventKind.NEW_PRICE, date(2026, 6, 2), None, "4"),),
        }


def test_stored_news_keeps_the_body_of_games_whose_release_day_is_read(
    migrated_engine: Engine,
) -> None:
    # Without it, a version bump would forget the day every early-posted patch shipped.
    early = post("7", 2807960, datetime(2026, 1, 16, 16, tzinfo=UTC)).model_copy(
        update={"contents": "available on Tuesday, January 20"}
    )
    with migrated_engine.begin() as connection:
        upsert_news(connection, [early], run_id=1)
        (found,) = stored_news_without(connection, "rules-v3")

    assert found.contents == "available on Tuesday, January 20"
