"""app.said: what players say on a clear fall, a few counted sentences for each report.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-26

One row per section written (agent/said_store.py), kept by the update, the report's horizon and the
run that wrote it. Rows are append-only and readers take the latest. `said_json` is what the site
shows; `evidence_json` holds the ids of the reviews behind it, never their text. `version` is the
method's.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.mssql import DATETIME2, TINYINT

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

STEAM_TIME = DATETIME2(0)  # type: ignore[no-untyped-call]


def upgrade() -> None:
    op.create_table(
        "said",
        sa.Column("bundle_id", sa.Unicode(32), primary_key=True),
        sa.Column("horizon", TINYINT, primary_key=True, autoincrement=False),
        sa.Column("run_id", sa.BigInteger, primary_key=True, autoincrement=False),
        sa.Column("version", sa.Unicode(16), nullable=False),
        sa.Column("window_start", sa.Date, nullable=False),
        sa.Column("window_end", sa.Date, nullable=False),
        sa.Column("said_json", sa.UnicodeText, nullable=False),
        sa.Column("evidence_json", sa.UnicodeText, nullable=False),
        sa.Column("created_at", STEAM_TIME, nullable=False),
        schema="app",
    )


def downgrade() -> None:
    op.drop_table("said", schema="app")
