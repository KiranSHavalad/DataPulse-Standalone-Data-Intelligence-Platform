
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import String, BigInteger, Integer, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base
from app.models.trained_model import TrainedModel

if TYPE_CHECKING:
    from app.models.analysis_run import AnalysisRun
    from app.models.user import User
    from app.models.cleaning_job import CleaningJob


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    
    cleaning_jobs: Mapped[list["CleaningJob"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan"
    )
    
    trained_models: Mapped[list["TrainedModel"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan"
    )

    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    storage_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    file_format: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    file_size_bytes: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    checksum_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True
    )

    row_count: Mapped[int | None] = mapped_column(
        BigInteger,
        nullable=True
    )

    column_count: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="uploaded",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=datetime.utcnow,
        nullable=False
    )

    owner: Mapped["User | None"] = relationship(
        back_populates="datasets"
    )

    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan"
    )
