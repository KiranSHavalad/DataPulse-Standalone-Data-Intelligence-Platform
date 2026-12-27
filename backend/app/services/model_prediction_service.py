
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.models.trained_model import TrainedModel
from app.ml_engine.model_artifact_service import ModelArtifactService
from app.services.model_explainability_service import (
    ModelExplainabilityService,
)
from app.services.model_monitoring_service import ModelMonitoringService


class ModelPredictionService:

    @staticmethod
    def predict(
        db: Session,
        model_id: uuid.UUID,
        records: list[dict[str, Any]],
        decision_threshold: float | None = None,
    ) -> dict:

        # 1. Retrieve registered model
        trained_model = db.query(TrainedModel).filter(
            TrainedModel.id == model_id
        ).first()

        if not trained_model:
            raise ValueError("Trained model not found")

        if trained_model.status not in {"trained", "active"}:
            raise ValueError("Model is not available for prediction")

        # 2. Validate artifact path
        if not trained_model.artifact_path:
            raise ValueError("Model artifact path is missing")

        artifact_path = Path(trained_model.artifact_path).resolve()
        artifact_root = ModelArtifactService.ARTIFACT_DIR.resolve()

        try:
            artifact_path.relative_to(artifact_root)
        except ValueError as exc:
            raise ValueError(
                "Model artifact is outside the approved directory"
            ) from exc

        if artifact_path.suffix.lower() != ".joblib":
            raise ValueError("Invalid model artifact format")

        # 3. Validate incoming records
        if not records:
            raise ValueError("At least one record is required")

        df = pd.DataFrame(records)

        required_features = trained_model.feature_columns

        missing_columns = [
            column
            for column in required_features
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        # Ignore extra columns and preserve training feature order
        df = df[required_features].copy()
        for column in required_features:
            if df[column].map(
                lambda value: isinstance(value, (dict, list, tuple, set))
            ).any():
                raise ValueError(
                    f"Feature '{column}' must contain scalar values"
                )

        numeric_columns = (trained_model.training_config or {}).get(
            "numeric_columns",
            [],
        )
        for column in numeric_columns:
            if column not in df.columns:
                continue
            original = df[column]
            converted = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & converted.isna()
            if invalid.any():
                raise ValueError(
                    f"Feature '{column}' must contain numeric values"
                )
            df[column] = converted.replace(
                [float("inf"), float("-inf")],
                float("nan"),
            )

        # 4. Load trained pipeline
        model = ModelArtifactService.load_model(
            str(artifact_path)
        )

        # 5. Generate predictions using the stored preprocessing pipeline.
        probabilities = (
            model.predict_proba(df)
            if hasattr(model, "predict_proba")
            else None
        )
        configured_threshold = (
            (trained_model.training_config or {}).get("decision_threshold", 0.5)
        )
        threshold = (
            configured_threshold
            if decision_threshold is None
            else decision_threshold
        )
        if not 0 <= threshold <= 1:
            raise ValueError("decision_threshold must be between 0 and 1")
        if decision_threshold is not None and (
            trained_model.problem_type != "classification"
            or not hasattr(model, "predict_proba")
            or len(model.named_steps["model"].classes_) != 2
        ):
            raise ValueError(
                "decision_threshold overrides require binary "
                "classification with probability support"
            )

        if (
            trained_model.problem_type == "classification"
            and probabilities is not None
            and len(model.named_steps["model"].classes_) == 2
        ):
            class_labels = list(model.named_steps["model"].classes_)
            configured_positive = (trained_model.training_config or {}).get(
                "positive_class"
            )
            matching_positive_classes = [
                label for label in class_labels
                if str(label) == str(configured_positive)
            ]
            if configured_positive is not None and not matching_positive_classes:
                raise ValueError(
                    "Stored positive class does not match model classes"
                )
            positive_class = (
                matching_positive_classes[0]
                if matching_positive_classes
                else class_labels[-1]
            )
            positive_index = class_labels.index(positive_class)
            negative_class = next(
                label for label in class_labels if label != positive_class
            )
            predicted_values = [
                positive_class if row[positive_index] >= threshold
                else negative_class
                for row in probabilities
            ]
        else:
            predicted_values = model.predict(df)

        explanations = ModelExplainabilityService.explain_predictions(
            model=model,
            df=df,
            predicted_values=predicted_values,
        )

        formatted_probabilities = None
        if probabilities is not None:
            class_labels = model.classes_

            formatted_probabilities = [
                {
                    str(label): round(float(probability), 6)
                    for label, probability in zip(
                        class_labels,
                        row_probabilities,
                    )
                }
                for row_probabilities in probabilities
            ]

        # 6. Prepare response
        predictions = []

        for index, predicted_value in enumerate(predicted_values):

            predictions.append({
                "predicted_value": (
                    predicted_value.item()
                    if hasattr(predicted_value, "item")
                    else predicted_value
                ),
                "probabilities": (
                    formatted_probabilities[index]
                    if formatted_probabilities is not None
                    else None
                ),
                "explanation": (
                    explanations[index]
                    if explanations is not None
                    else None
                ),
            })

        history_event = ModelMonitoringService.record_predictions(
            db=db,
            model=trained_model,
            features=df,
            predictions=predictions,
        )

        return {
            "model_id": str(trained_model.id),
            "model_name": trained_model.model_name,
            "problem_type": trained_model.problem_type,
            "total_predictions": len(predictions),
            "predictions": predictions,
            "explanations": explanations,
            "prediction_history_id": history_event.id,
        }
