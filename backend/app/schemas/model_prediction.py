
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ModelPredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Customer records to predict"
    )
    decision_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Optional binary-classification decision threshold override. "
            "Defaults to the threshold stored with the model."
        ),
    )


class FeatureContribution(BaseModel):
    feature: str
    input_value: str
    contribution: float
    impact: str


class PredictionExplanation(BaseModel):
    method: str
    explained_class: str
    interpretation: str | None = None
    base_value: float | None = None
    decision_score: float | None = None
    feature_contributions: list[FeatureContribution]


class PredictionResult(BaseModel):
    predicted_value: Any
    probabilities: dict[str, float] | None = None
    explanation: PredictionExplanation | None = None


class ModelPredictionResponse(BaseModel):
    model_id: str
    model_name: str
    problem_type: str
    total_predictions: int
    predictions: list[PredictionResult]
    prediction_history_id: UUID


class ModelPredictionHistoryItem(BaseModel):
    model_config = {"from_attributes": True}

    id: UUID
    model_id: UUID
    record_count: int
    predictions: list[dict[str, Any]]
    prediction_summary: dict[str, Any]
    feature_summary: dict[str, Any] | None
    drift_summary: dict[str, Any] | None
    actual_values: list[Any] | None
    performance_metrics: dict[str, Any] | None
    created_at: datetime


class ModelPredictionHistoryResponse(BaseModel):
    total: int
    items: list[ModelPredictionHistoryItem]


class ModelFeedbackRequest(BaseModel):
    actual_values: list[Any] = Field(..., min_length=1, max_length=500)
