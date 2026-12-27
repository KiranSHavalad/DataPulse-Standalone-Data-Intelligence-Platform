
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

    selection_metric: str | None = Field(
        default=None,
        description=(
            "Optional model-selection metric. Defaults to macro F1 for "
            "classification and R2 for regression."
        ),
    )
    tune_threshold: bool = Field(
        default=False,
        description=(
            "For binary classification, select a decision threshold using "
            "out-of-fold predictions from the training split."
        ),
    )
    positive_class: Any | None = Field(
        default=None,
        description=(
            "Binary positive class. Defaults to the final class in the "
            "estimator's class ordering."
        ),
    )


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
    status: str
    selection_metric: str
    selection_score: float
    positive_class: Any | None
    decision_threshold: float
    threshold_tuning: dict[str, Any] | None
    model_comparisons: list[dict[str, Any]]
