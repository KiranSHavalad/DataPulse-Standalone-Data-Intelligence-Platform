"""add trained model version constraints

Revision ID: a9c33ac81f01
Revises: 6c7a7800fd3a
Create Date: 2026-12-27 12:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "a9c33ac81f01"
down_revision: Union[str, Sequence[str], None] = "6c7a7800fd3a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        WITH ranked_versions AS (
            SELECT
                id,
                model_version,
                row_number() OVER (
                    PARTITION BY dataset_id, model_name, model_version
                    ORDER BY created_at, id
                ) AS duplicate_number
            FROM trained_models
        )
        UPDATE trained_models AS model
        SET model_version = left(model.model_version, 10)
            || '-legacy-'
            || left(replace(model.id::text, '-', ''), 16)
        FROM ranked_versions AS ranked
        WHERE model.id = ranked.id
          AND ranked.duplicate_number > 1
        """
    )
    op.create_unique_constraint(
        "uq_trained_model_dataset_name_version",
        "trained_models",
        ["dataset_id", "model_name", "model_version"],
    )
    op.create_index(
        "uq_trained_model_active_name",
        "trained_models",
        ["dataset_id", "model_name"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
    op.create_table(
        "model_prediction_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("record_count", sa.Integer(), nullable=False),
        sa.Column(
            "predictions",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "prediction_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "feature_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "drift_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "actual_values",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "performance_metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_id"],
            ["trained_models.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_model_prediction_events_model_id"),
        "model_prediction_events",
        ["model_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_model_prediction_events_model_id"),
        table_name="model_prediction_events",
    )
    op.drop_table("model_prediction_events")
    op.drop_index(
        "uq_trained_model_active_name",
        table_name="trained_models",
    )
    op.drop_constraint(
        "uq_trained_model_dataset_name_version",
        "trained_models",
        type_="unique",
    )
