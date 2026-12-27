
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    String,
    DateTime,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
    Index,
    text,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.dataset import Dataset
    from app.models.model_prediction_event import ModelPredictionEvent


class TrainedModel(Base):
    __tablename__ = "trained_models"
    __table_args__ = (
        UniqueConstraint(
            "dataset_id",
            "model_name",
            "model_version",
            name="uq_trained_model_dataset_name_version",
        ),
        Index(
            "uq_trained_model_active_name",
            "dataset_id",
            "model_name",
            unique=True,
            postgresql_where=text("status = 'active'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    model_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False
    )

    model_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    problem_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    target_column: Mapped[str] = mapped_column(
        String(150),
        nullable=False
    )

    feature_columns: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False
    )

    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False
    )

    training_config: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True
    )

    artifact_path: Mapped[str | None] = mapped_column(
        String(500),
        nullable=True
    )

    training_rows: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="training",
        nullable=False
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    trained_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    dataset: Mapped["Dataset"] = relationship(
        back_populates="trained_models"
    )
    prediction_events: Mapped[list["ModelPredictionEvent"]] = relationship(
        back_populates="model",
        cascade="all, delete-orphan",
    )
