"""app.update_mentions: how many reviews mention an update, per tracked game and day (ADR-030).

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-25

The nightly `mentions` stage counts them from the text (pipeline/mentions.py), and a report is
"established" only when they back it. Counts only, never text. `words_version` is the list of words
they were counted with, and `counted_on` tells whether a day's edits were all in.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "update_mentions",
        sa.Column("appid", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("day", sa.Date, primary_key=True),
        sa.Column("negative", sa.Integer, nullable=False),
        sa.Column("negative_mentions", sa.Integer, nullable=False),
        sa.Column("positive", sa.Integer, nullable=False),
        sa.Column("positive_mentions", sa.Integer, nullable=False),
        sa.Column("words_version", sa.Unicode(8), nullable=False),
        sa.Column("counted_on", sa.Date, nullable=False),
        sa.Column("run_id", sa.BigInteger, nullable=False),
        schema="app",
    )


def downgrade() -> None:
    op.drop_table("update_mentions", schema="app")
