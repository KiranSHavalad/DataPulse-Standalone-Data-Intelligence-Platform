
from datetime import datetime
from uuid import UUID
from typing import Any

from pydantic import BaseModel, ConfigDict


class CleaningJobHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    dataset_id: UUID
    operations: list[dict[str, Any]]

    original_rows: int
    cleaned_rows: int
    rows_removed: int

    original_columns: int
    cleaned_columns: int

    output_filename: str
    status: str
    created_at: datetime


class CleaningJobHistoryResponse(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: list[CleaningJobHistoryItem]
