"""raw.news_classification.release_day: the day a patch posted early ships (rules-v3).

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-22

Battlefield 6's patch notes come out 1 to 5 days before the update, and Path of Exile 2's sometimes
2, so a patch dated by its post would count days without it. The classifier reads the day the notes
name; null means the patch shipped on the day of its post, as every row stored before does.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "news_classification", sa.Column("release_day", sa.Date, nullable=True), schema="raw"
    )


def downgrade() -> None:
    op.drop_column("news_classification", "release_day", schema="raw")
