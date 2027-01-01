"""SQLAlchemy Core definitions of the tables Alembic owns, for the loaders.

They mirror migrations 0001 to 0012; `test_table_definitions_match_the_migrated_schema` keeps
them in step. Datetime columns hold naive UTC (DATETIME2 has no time zone).
"""

from __future__ import annotations

from sqlalchemy import (
    CHAR,
    REAL,
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    Table,
    Unicode,
    UnicodeText,
)
from sqlalchemy.dialects.mssql import TINYINT

metadata = MetaData()

game = Table(
    "game",
    metadata,
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("name", Unicode(200), nullable=False),
    Column("genres", Unicode(400), nullable=False),
    Column("role", Unicode(16), nullable=False),
    Column("backfill_start", Date, nullable=False),
    Column("release_date", Date),
    Column("developer", Unicode(200)),
    Column("publisher", Unicode(200)),
    Column("updated_run_id", BigInteger, nullable=False),
    schema="raw",
)

steam_page = Table(
    "steam_page",
    metadata,
    Column("page_id", BigInteger, primary_key=True),
    Column("run_id", BigInteger, nullable=False),
    Column("source", Unicode(16), nullable=False),
    Column("appid", Integer),
    Column("request", UnicodeText, nullable=False),
    Column("fetched_at", DateTime),
    Column("http_status", Integer, nullable=False),
    Column("payload", UnicodeText, nullable=False),
    Column("n_items", Integer, nullable=False),
    schema="raw",
)

steam_review = Table(
    "steam_review",
    metadata,
    Column("recommendation_id", BigInteger, primary_key=True, autoincrement=False),
    Column("timestamp_updated", DateTime, primary_key=True),
    Column("appid", Integer, nullable=False),
    Column("author_hash", CHAR(64), nullable=False),
    Column("author_num_games_owned", Integer),
    Column("author_num_reviews", Integer),
    Column("author_playtime_forever", Integer),
    Column("author_playtime_at_review", Integer),
    Column("author_playtime_last_two_weeks", Integer),
    Column("language", Unicode(32), nullable=False),
    Column("review_text", UnicodeText, nullable=False),
    Column("timestamp_created", DateTime, nullable=False),
    Column("voted_up", Boolean, nullable=False),
    Column("votes_up", BigInteger, nullable=False),
    Column("votes_funny", BigInteger, nullable=False),
    Column("weighted_vote_score", Float, nullable=False),
    Column("comment_count", BigInteger, nullable=False),
    Column("steam_purchase", Boolean, nullable=False),
    Column("received_for_free", Boolean, nullable=False),
    Column("written_during_early_access", Boolean, nullable=False),
    Column("primarily_steam_deck", Boolean),
    Column("first_seen_run_id", BigInteger, nullable=False),
    Column("last_seen_run_id", BigInteger, nullable=False),
    schema="raw",
)

steam_news = Table(
    "steam_news",
    metadata,
    Column("gid", Unicode(32), primary_key=True),
    Column("appid", Integer, nullable=False),
    Column("title", Unicode(500), nullable=False),
    Column("url", Unicode(1000), nullable=False),
    Column("contents", UnicodeText, nullable=False),
    Column("published_at", DateTime, nullable=False),
    Column("feedname", Unicode(100), nullable=False),
    Column("feedlabel", Unicode(200), nullable=False),
    Column("tags", Unicode(1000), nullable=False),
    Column("first_seen_run_id", BigInteger, nullable=False),
    Column("last_seen_run_id", BigInteger, nullable=False),
    schema="raw",
)

news_classification = Table(
    "news_classification",
    metadata,
    Column("gid", Unicode(32), primary_key=True),
    Column("classifier_version", Unicode(32), primary_key=True),
    Column("patch_type", Unicode(16), nullable=False),
    Column("is_treatment_candidate", Boolean, nullable=False),
    Column("rule", Unicode(64), nullable=False),
    Column("ambiguous", Boolean, nullable=False),
    Column("run_id", BigInteger, nullable=False),
    Column("release_day", Date),  # null: it shipped on the day of its post
    schema="raw",
)

# What else happened (migration 0011, ADR-030): the events the finder read in a post, as JSON.
news_event = Table(
    "news_event",
    metadata,
    Column("gid", Unicode(32), primary_key=True),
    Column("finder_version", Unicode(32), primary_key=True),
    Column("events", UnicodeText, nullable=False),
    Column("run_id", BigInteger, nullable=False),
    schema="raw",
)

steam_price = Table(
    "steam_price",
    metadata,
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("snapshot_date", Date, primary_key=True),
    Column("ok", Boolean, nullable=False),
    Column("currency", Unicode(3)),
    Column("initial_price", Integer),
    Column("final_price", Integer),
    Column("discount_percent", Integer),
    Column("run_id", BigInteger, nullable=False),
    schema="raw",
)

pipeline_run = Table(
    "pipeline_run",
    metadata,
    Column("run_id", BigInteger, primary_key=True),
    Column("kind", Unicode(16), nullable=False),
    Column("started_at", DateTime),
    Column("finished_at", DateTime),
    Column("status", Unicode(16), nullable=False),
    Column("image_version", Unicode(64)),
    Column("stages", UnicodeText),
    Column("error", Unicode(4000)),
    schema="ops",
)

ingest_state = Table(
    "ingest_state",
    metadata,
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("covered_from", DateTime, nullable=False),
    Column("covered_to", DateTime, nullable=False),
    Column("updated_run_id", BigInteger, nullable=False),
    schema="ops",
)

data_quality_result = Table(
    "data_quality_result",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("run_id", BigInteger, nullable=False),
    Column("check_name", Unicode(64), nullable=False),
    Column("appid", Integer),
    Column("severity", Unicode(8), nullable=False),
    Column("detail", Unicode(2000), nullable=False),
    Column("created_at", DateTime),
    schema="ops",
)


# The columns both taxonomies fill, v1's only (migrations 0002 and 0007) and v2's only (0009). A
# column of one taxonomy is NULL in the other's rows.
_SHARED_ASPECTS = (
    "performance",
    "stability_bugs",
    "content",
    "monetization",
    "online_servers",
    "ux_controls",
)
_ONE_TAXONOMY_ASPECTS = (
    "gameplay_balance",
    "story_world",
    "platform_policy",
    "off_topic",
    "balance_difficulty",
    "gameplay_design",
    "enjoyment",
    "mods",
    "community",
    "story_characters",
    "graphics_sound",
    "access_drm",
    "developer_trust",
)

review_aspect_score = Table(
    "review_aspect_score",
    metadata,
    Column("recommendation_id", BigInteger, primary_key=True, autoincrement=False),
    Column("timestamp_updated", DateTime, primary_key=True),
    Column("model_version", Unicode(64), primary_key=True),
    Column("model_name", Unicode(64), nullable=False),
    Column("scored_run_id", BigInteger, nullable=False),
    Column("scored_at", DateTime),
    *(Column(f"p_{code}", REAL, nullable=False) for code in _SHARED_ASPECTS),
    *(Column(f"l_{code}", Boolean, nullable=False) for code in _SHARED_ASPECTS),
    *(Column(f"p_{code}", REAL) for code in _ONE_TAXONOMY_ASPECTS),
    *(Column(f"l_{code}", Boolean) for code in _ONE_TAXONOMY_ASPECTS),
    schema="raw",
)


# The nightly index stage's record of Qdrant (migration 0003, Phase 3 design D5).
qdrant_point = Table(
    "qdrant_point",
    metadata,
    Column("collection", Unicode(64), primary_key=True),
    Column("review_id", BigInteger, primary_key=True, autoincrement=False),
    Column("version", DateTime, nullable=False),
    Column("fingerprint", CHAR(64), nullable=False),
    Column("synced_run_id", BigInteger),
    schema="ops",
)

qdrant_reconciliation = Table(
    "qdrant_reconciliation",
    metadata,
    Column("run_id", BigInteger, primary_key=True, autoincrement=False),
    Column("collection", Unicode(64), primary_key=True),
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("day", Integer, primary_key=True, autoincrement=False),
    Column("sql_count", Integer, nullable=False),
    Column("qdrant_count", Integer, nullable=False),
    schema="ops",
)


# Phase 4 (migration 0005): the comparison games' daily counts and the stored effect estimates.
steam_review_daily = Table(
    "steam_review_daily",
    metadata,
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("day", Date, primary_key=True),
    Column("positive", Integer, nullable=False),
    Column("negative", Integer, nullable=False),
    Column("fetched_run_id", BigInteger, nullable=False),
    Column("fetched_at", DateTime, nullable=False),
    schema="raw",
)

patch_effect = Table(
    "patch_effect",
    metadata,
    Column("bundle_id", Unicode(32), primary_key=True),
    Column("patch_ids", Unicode(400), nullable=False),
    Column("appid", Integer, nullable=False),
    Column("outcome", Unicode(64), primary_key=True),
    Column("sample", Unicode(16), primary_key=True),
    Column("horizon", TINYINT, primary_key=True, autoincrement=False),
    Column("method", Unicode(8), primary_key=True),
    Column("run_id", BigInteger, primary_key=True, autoincrement=False),
    Column("effect", REAL),
    Column("lo90", REAL),
    Column("hi90", REAL),
    Column("p_value", REAL),
    Column("pre_fit_rmse", REAL),
    Column("donors", UnicodeText, nullable=False),
    Column("flags", Unicode(200), nullable=False),
    Column("reason", Unicode(200)),
    Column("fingerprint", CHAR(64), nullable=False),
    Column("version", Unicode(8), nullable=False),
    Column("computed_at", DateTime, nullable=False),
    schema="app",
)

# Phase 5 (migration 0006): the agent's stored reports.
report = Table(
    "report",
    metadata,
    Column("bundle_id", Unicode(32), primary_key=True),
    Column("horizon", TINYINT, primary_key=True, autoincrement=False),
    Column("run_id", BigInteger, primary_key=True, autoincrement=False),
    Column("report_id", Unicode(64), nullable=False),
    Column("scope", Unicode(16), nullable=False),
    Column("data_version", BigInteger, nullable=False),
    Column("fingerprint", CHAR(64), nullable=False),
    Column("prompt_version", Unicode(16), nullable=False),
    Column("model_ids", Unicode(400), nullable=False),
    Column("basic", Boolean, nullable=False),
    Column("report_json", UnicodeText, nullable=False),
    Column("public_json", UnicodeText, nullable=False),
    Column("created_at", DateTime, nullable=False),
    schema="app",
)

# "What players say" (migration 0012), one row per section written.
said = Table(
    "said",
    metadata,
    Column("bundle_id", Unicode(32), primary_key=True),
    Column("horizon", TINYINT, primary_key=True, autoincrement=False),
    Column("run_id", BigInteger, primary_key=True, autoincrement=False),
    Column("version", Unicode(16), nullable=False),
    Column("window_start", Date, nullable=False),
    Column("window_end", Date, nullable=False),
    Column("said_json", UnicodeText, nullable=False),
    Column("evidence_json", UnicodeText, nullable=False),
    Column("created_at", DateTime, nullable=False),
    schema="app",
)


# Phase 7 (migration 0007): the teacher's labels by review version (no text) and every number the
# monitoring measures.
teacher_label = Table(
    "teacher_label",
    metadata,
    Column("recommendation_id", BigInteger, primary_key=True, autoincrement=False),
    Column("timestamp_updated", DateTime, primary_key=True),
    Column("model", Unicode(64), primary_key=True),
    Column("prompt_hash", Unicode(64), primary_key=True),
    Column("source", Unicode(16), nullable=False),
    Column("run_id", BigInteger),
    Column("created_at", DateTime, nullable=False),
    *(Column(f"l_{code}", Boolean, nullable=False) for code in _SHARED_ASPECTS),
    *(Column(f"l_{code}", Boolean) for code in _ONE_TAXONOMY_ASPECTS),
    schema="raw",
)

eval_metric = Table(
    "eval_metric",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("run_id", BigInteger),
    Column("family", Unicode(32), nullable=False),
    Column("metric", Unicode(128), nullable=False),
    Column("scope", Unicode(64), nullable=False),
    Column("window_start", Date),
    Column("window_end", Date),
    Column("value", Float),
    Column("lo", Float),
    Column("hi", Float),
    Column("n", Integer),
    Column("created_at", DateTime, nullable=False),
    schema="ops",
)

# The verdicts (migration 0010, ADR-030): how many reviews mention an update, per game and day.
update_mentions = Table(
    "update_mentions",
    metadata,
    Column("appid", Integer, primary_key=True, autoincrement=False),
    Column("day", Date, primary_key=True),
    Column("negative", Integer, nullable=False),
    Column("negative_mentions", Integer, nullable=False),
    Column("positive", Integer, nullable=False),
    Column("positive_mentions", Integer, nullable=False),
    Column("words_version", Unicode(8), nullable=False),
    Column("counted_on", Date, nullable=False),
    Column("run_id", BigInteger, nullable=False),
    schema="app",
)
