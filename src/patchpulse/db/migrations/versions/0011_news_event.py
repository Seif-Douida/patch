"""raw.news_event: what the finder read in each official post of a tracked game (ADR-030).

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-25

Free days, going free to play and a new price come with other players or another bill, so an update
beside one can't be told apart from it. `events` is a JSON list, "[]" for a post that tells of none,
so that a post the finder has read isn't read again until its rules change (`finder_version`).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "news_event",
        sa.Column("gid", sa.Unicode(32), primary_key=True),
        sa.Column("finder_version", sa.Unicode(32), primary_key=True),
        sa.Column("events", sa.UnicodeText, nullable=False),
        sa.Column("run_id", sa.BigInteger, nullable=False),
        schema="raw",
    )


def downgrade() -> None:
    op.drop_table("news_event", schema="raw")
