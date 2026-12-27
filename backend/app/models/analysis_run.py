
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import String, BigInteger, Integer, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database.base import Base


if TYPE_CHECKING:
    from app.models.data_quality_result import DataQualityResult
    from app.models.dataset import Dataset
    from app.models.ml_prediction import MLPrediction


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    
    recommendations: Mapped[list | None] = mapped_column(
            JSONB,
            nullable=True
    )
            
    risk_data: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True
    )
    
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="pending",
        nullable=False
    )

    rows_scanned: Mapped[int | None] = mapped_column(
        BigInteger,
        nullable=True
    )

    duration_ms: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    error_message: Mapped[str | None] = mapped_column(
        String(2000),
        nullable=True
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    dataset: Mapped["Dataset"] = relationship(
        back_populates="analysis_runs"
    )

    quality_results: Mapped[list["DataQualityResult"]] = relationship(
        back_populates="analysis_run",
        cascade="all, delete-orphan"
    )

    ml_predictions: Mapped[list["MLPrediction"]] = relationship(
        back_populates="analysis_run",
        cascade="all, delete-orphan"
    )
    
    profile_data: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True
    )