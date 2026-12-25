
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class AnalysisResponse(BaseModel):
    analysis_id: uuid.UUID
    dataset_id: uuid.UUID
    status: str
    duration_ms: int | None
    dataset_summary: dict[str, Any]
    column_profiles: list[dict[str, Any]]
    quality_issues: list[dict[str, Any]]
    total_quality_issues: int
    ml_result: dict | None = None
    risk_result: dict | None = None
    recommendations: list[dict] = []


class AnalysisHistoryItem(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    status: str
    rows_scanned: int
    duration_ms: int | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None

    model_config = ConfigDict(from_attributes=True)


class AnalysisHistoryResponse(BaseModel):
    total: int
    items: list[AnalysisHistoryItem]


class AnalysisDetailResponse(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    status: str
    rows_scanned: int
    duration_ms: int | None
    error_message: str | None
    profile_data: dict[str, Any] | None
    quality_issues: list[dict[str, Any]]
    created_at: datetime
    completed_at: datetime | None
    ml_predictions: list[dict] = []
