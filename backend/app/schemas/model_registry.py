
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class TrainedModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    dataset_id: UUID
    model_name: str
    model_version: str
    problem_type: str
    target_column: str
    feature_columns: list[str]
    metrics: dict[str, Any]
    training_config: dict[str, Any] | None
    training_rows: int | None
    status: str
    error_message: str | None
    created_at: datetime
    trained_at: datetime | None


class ModelDeleteResponse(BaseModel):
    message: str
    model_id: UUID


class TrainedModelListResponse(BaseModel):
    total: int
    items: list[TrainedModelResponse]
