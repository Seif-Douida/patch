"""The 15 aspects of taxonomy v2, beside v1's ten (topics v2 plan, Stage 5).

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-23

`raw.review_aspect_score` and `raw.teacher_label` keep every row written under v1. The nine aspects
only v2 has get columns that are NULL in those rows, and the four only v1 has may now be NULL, as
they are in the rows of a v2 model or teacher. Adding a nullable column and dropping NOT NULL
change the tables' definitions only, never their rows, whatever their size.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

NEW = (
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
OLD_ONLY = ("gameplay_balance", "story_world", "platform_policy", "off_topic")
COLUMNS = (
    ("review_aspect_score", "p", sa.REAL),
    ("review_aspect_score", "l", sa.Boolean),
    ("teacher_label", "l", sa.Boolean),
)


def upgrade() -> None:
    for table, prefix, kind in COLUMNS:
        for code in NEW:
            column: sa.Column[object] = sa.Column(f"{prefix}_{code}", kind(), nullable=True)
            op.add_column(table, column, schema="raw")
        for code in OLD_ONLY:
            op.alter_column(
                table, f"{prefix}_{code}", existing_type=kind(), nullable=True, schema="raw"
            )


def downgrade() -> None:
    """Rows without v1's aspects can't stay: v1's code reads those columns as never NULL."""
    for table in ("review_aspect_score", "teacher_label"):
        op.execute(sa.text(f"DELETE FROM raw.{table} WHERE l_off_topic IS NULL"))  # noqa: S608
    for table, prefix, kind in COLUMNS:
        for code in OLD_ONLY:
            op.alter_column(
                table, f"{prefix}_{code}", existing_type=kind(), nullable=False, schema="raw"
            )
        for code in NEW:
            op.drop_column(table, f"{prefix}_{code}", schema="raw")
