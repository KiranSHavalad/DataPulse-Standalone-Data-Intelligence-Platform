
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetResponse(BaseModel):
    id: uuid.UUID
    filename: str
    file_format: str
    file_size_bytes: int
    checksum_sha256: str
    row_count: int | None
    column_count: int | None
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DatasetListResponse(BaseModel):
    total: int
    items: list[DatasetResponse]


class DatasetDeleteResponse(BaseModel):
    message: str
    dataset_id: uuid.UUID
