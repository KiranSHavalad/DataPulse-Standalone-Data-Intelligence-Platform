import uuid
from collections import Counter
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.ml_engine.drift_detection import DriftDetection
from app.ml_engine.model_evaluation_service import ModelEvaluationService
from app.models.model_prediction_event import ModelPredictionEvent
from app.models.trained_model import TrainedModel


class ModelMonitoringService:
    @staticmethod
    def record_predictions(
        db: Session,
        model: TrainedModel,
        features: pd.DataFrame,
        predictions: list[dict[str, Any]],
    ) -> ModelPredictionEvent:
        feature_summary, drift_summary = DriftDetection.compare_batch(
            features,
            (model.training_config or {}).get("feature_baseline"),
        )
        prediction_summary = ModelMonitoringService._prediction_distribution(
            model.problem_type,
            predictions,
        )
        event = ModelPredictionEvent(
            model_id=model.id,
            record_count=len(predictions),
            predictions=predictions,
            prediction_summary=prediction_summary,
            feature_summary=feature_summary,
            drift_summary=drift_summary,
        )
        try:
            db.add(event)
            db.commit()
            db.refresh(event)
        except Exception:
            db.rollback()
            raise
        return event

    @staticmethod
    def _prediction_distribution(
        problem_type: str,
        predictions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        values = [item["predicted_value"] for item in predictions]
        if problem_type == "classification":
            counts = Counter(str(value) for value in values)
            total = max(len(values), 1)
            return {
                "type": "classification",
                "counts": dict(counts),
                "proportions": {
                    label: count / total
                    for label, count in counts.items()
                },
            }

        numeric_values = [float(value) for value in values]
        return {
            "type": "regression",
            "count": len(numeric_values),
            "mean": sum(numeric_values) / len(numeric_values),
            "minimum": min(numeric_values),
            "maximum": max(numeric_values),
        }

    @staticmethod
    def list_history(
        db: Session,
        model_id: uuid.UUID,
        skip: int,
        limit: int,
    ) -> tuple[int, list[ModelPredictionEvent]]:
        query = db.query(ModelPredictionEvent).filter(
            ModelPredictionEvent.model_id == model_id
        )
        total = query.count()
        items = (
            query.order_by(ModelPredictionEvent.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        return total, items

    @staticmethod
    def add_actual_values(
        db: Session,
        model: TrainedModel,
        event_id: uuid.UUID,
        actual_values: list[Any],
    ) -> ModelPredictionEvent | None:
        event = db.query(ModelPredictionEvent).filter(
            ModelPredictionEvent.id == event_id,
            ModelPredictionEvent.model_id == model.id,
        ).first()
        if event is None:
            return None
        if event.actual_values is not None:
            raise ValueError("Actual values have already been recorded")
        if len(actual_values) != event.record_count:
            raise ValueError(
                "The number of actual values must match the prediction count"
            )

        predictions = event.predictions
        predicted_values = [item["predicted_value"] for item in predictions]
        if model.problem_type == "classification":
            class_labels = (model.training_config or {}).get("class_labels", [])
            normalized_actuals = [
                ModelMonitoringService._match_class(value, class_labels)
                for value in actual_values
            ]
            normalized_predictions = [
                ModelMonitoringService._match_class(value, class_labels)
                for value in predicted_values
            ]
            class_labels = [
                ModelMonitoringService._match_class(value, class_labels)
                for value in class_labels
            ]
            probability_rows = [
                item.get("probabilities") for item in predictions
            ]
            probabilities = None
            if all(row is not None for row in probability_rows):
                probabilities = [
                    [row.get(str(label), 0.0) for label in class_labels]
                    for row in probability_rows
                ]
            positive_class = (model.training_config or {}).get(
                "positive_class"
            )
            if positive_class is not None:
                positive_class = ModelMonitoringService._match_class(
                    positive_class,
                    class_labels,
                )
            metrics = ModelEvaluationService.classification_metrics(
                normalized_actuals,
                normalized_predictions,
                class_labels,
                probabilities=probabilities,
                positive_class=positive_class,
            )
        else:
            metrics = ModelEvaluationService.regression_metrics(
                actual_values,
                predicted_values,
            )

        metrics["baseline_comparison"] = (
            ModelMonitoringService._compare_to_baseline(model.metrics, metrics)
        )
        try:
            event.actual_values = actual_values
            event.performance_metrics = metrics
            db.commit()
            db.refresh(event)
        except Exception:
            db.rollback()
            raise
        return event

    @staticmethod
    def _match_class(value: Any, classes: list[Any]) -> Any:
        for label in classes:
            if str(label) == str(value):
                return label
        raise ValueError(f"Unknown class label: {value}")

    @staticmethod
    def _compare_to_baseline(
        baseline: dict[str, Any],
        current: dict[str, Any],
    ) -> dict[str, Any]:
        comparisons: dict[str, Any] = {}
        degraded = False
        for metric in ("accuracy", "f1_macro", "r2", "mae", "rmse"):
            reference = baseline.get(metric)
            observed = current.get(metric)
            if reference is None or observed is None:
                continue
            delta = float(observed) - float(reference)
            comparisons[metric] = {
                "baseline": float(reference),
                "current": float(observed),
                "delta": delta,
            }
            if metric in {"accuracy", "f1_macro", "r2"}:
                degraded = degraded or delta <= -0.1
            else:
                degraded = degraded or (
                    float(reference) > 0
                    and float(observed) >= float(reference) * 1.2
                )
        comparisons["performance_degraded"] = degraded
        return comparisons
