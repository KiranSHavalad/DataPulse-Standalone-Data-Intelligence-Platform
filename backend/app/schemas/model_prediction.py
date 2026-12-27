
from typing import Any

from pydantic import BaseModel, Field


class ModelPredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Customer records to predict"
    )


class FeatureContribution(BaseModel):
    feature: str
    input_value: str
    contribution: float
    impact: str


class PredictionExplanation(BaseModel):
    method: str
    explained_class: str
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
