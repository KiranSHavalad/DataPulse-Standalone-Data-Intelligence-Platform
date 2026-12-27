
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    String,
    Boolean,
    DateTime,
    ForeignKey,
    Numeric,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.analysis_run import AnalysisRun


class DataQualityResult(Base):
    __tablename__ = "data_quality_results"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )

    analysis_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    column_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True
    )

    check_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    metric_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    metric_value: Mapped[Decimal | None] = mapped_column(
        Numeric(18, 6),
        nullable=True
    )

    threshold: Mapped[Decimal | None] = mapped_column(
        Numeric(18, 6),
        nullable=True
    )

    passed: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False
    )

    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    details: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    analysis_run: Mapped["AnalysisRun"] = relationship(
        back_populates="quality_results"
    )
