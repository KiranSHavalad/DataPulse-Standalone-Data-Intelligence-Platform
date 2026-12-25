"""add profile data to analysis runs

Revision ID: fb547a7a7c32
Revises: 325fdd60969b
Create Date: 2026-12-23 22:10:17.279641

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'fb547a7a7c32'
down_revision: Union[str, Sequence[str], None] = '325fdd60969b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "analysis_runs",
        sa.Column(
            "profile_data",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("analysis_runs", "profile_data")
