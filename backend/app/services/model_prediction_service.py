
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


class ModelPredictionService:

    @staticmethod
    def predict(
        db: Session,
        model_id: uuid.UUID,
        records: list[dict[str, Any]],
    ) -> dict:

        # 1. Retrieve registered model
        trained_model = db.query(TrainedModel).filter(
            TrainedModel.id == model_id
        ).first()

        if not trained_model:
            raise ValueError("Trained model not found")

        if trained_model.status != "trained":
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
        df = df[required_features]

        # 4. Load trained pipeline
        model = ModelArtifactService.load_model(
            str(artifact_path)
        )

        # 5. Generate predictions
        predicted_values = model.predict(df)
        
        explanations = None
        
        if trained_model.problem_type == "classification":
            explanations = (
                ModelExplainabilityService.explain_predictions(
                    model=model,
                    df=df,
                    predicted_values=predicted_values,
                )   
            )

        probabilities = None

        if hasattr(model, "predict_proba"):
            probability_values = model.predict_proba(df)
            class_labels = model.classes_

            probabilities = [
                {
                    str(label): round(float(probability), 6)
                    for label, probability in zip(
                        class_labels,
                        row_probabilities
                    )
                }
                for row_probabilities in probability_values
            ]

        # 6. Prepare response
        predictions = []

        for index, predicted_value in enumerate(predicted_values):

            predictions.append({
                "predicted_value": str(predicted_value),
                "probabilities": (
                    probabilities[index]
                    if probabilities is not None
                    else None
                ),
                "explanation": (
                    explanations[index]
                    if explanations is not None
                    else None
                ),
            })

        return {
            "model_id": str(trained_model.id),
            "model_name": trained_model.model_name,
            "problem_type": trained_model.problem_type,
            "total_predictions": len(predictions),
            "predictions": predictions,
            "explanations": explanations,
        }
