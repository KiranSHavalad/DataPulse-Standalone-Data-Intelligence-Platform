
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelTrainingRequest(BaseModel):
    target_column: str = Field(
        ...,
        min_length=1,
        max_length=150,
        description="Column containing the value to predict"
    )

    problem_type: Literal["classification", "regression"]


class ModelTrainingResponse(BaseModel):
    model_id: str
    dataset_id: str
    model_name: str
    model_version: str
    problem_type: str
    target_column: str
    feature_columns: list[str]
    metrics: dict[str, Any]
    cross_validation_folds: int
    cross_validation_metrics: dict[str, Any]
    training_rows: int
    artifact_path: str
    status: str
    model_comparisons: list[dict[str, Any]]
