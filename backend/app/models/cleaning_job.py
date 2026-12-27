
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    String,
    BigInteger,
    Integer,
    DateTime,
    ForeignKey,
    # JSON,
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.dataset import Dataset


class CleaningJob(Base):
    __tablename__ = "cleaning_jobs"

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

    operations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False
    )

    original_rows: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    cleaned_rows: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    rows_removed: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    original_columns: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    cleaned_columns: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    output_file_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="completed",
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    dataset: Mapped["Dataset"] = relationship(
        back_populates="cleaning_jobs"
    )
