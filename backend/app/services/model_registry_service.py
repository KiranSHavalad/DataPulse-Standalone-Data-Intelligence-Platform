
import uuid
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from sqlalchemy.orm import Session

from app.models.dataset import Dataset
from app.models.trained_model import TrainedModel
from app.services.profiling_service import ProfilingService
from app.ml_engine.model_training_service import ModelTrainingService
from app.ml_engine.model_artifact_service import ModelArtifactService
from app.services.model_explainability_service import (
    ModelExplainabilityService,
)


class ModelRegistryService:

    @staticmethod
    def train_and_register(
        db: Session,
        dataset_id: uuid.UUID,
        target_column: str,
        problem_type: str,
        selection_metric: str | None = None,
        tune_threshold: bool = False,
        positive_class: Any | None = None,
    ) -> dict:

        dataset = db.query(Dataset).filter(
            Dataset.id == dataset_id
        ).first()

        if not dataset:
            raise ValueError("Dataset not found")

        df = ProfilingService.load_dataset(dataset.storage_path)

        training_result = ModelTrainingService.train_models(
            df=df,
            target_column=target_column,
            problem_type=problem_type,
            selection_metric=selection_metric,
            tune_threshold=tune_threshold,
            positive_class=positive_class,
        )

        model_id = uuid.uuid4()
        model_name = training_result["best_model_name"]
        existing_versions = (
            db.query(TrainedModel.model_version)
            .filter(
                TrainedModel.dataset_id == dataset.id,
                TrainedModel.model_name == model_name,
            )
            .all()
        )
        model_version = ModelRegistryService._next_version(
            [version for (version,) in existing_versions]
        )
        artifact_path = ModelArtifactService.save_model(
            model=training_result["best_model"],
            model_id=model_id,
        )

        trained_model = TrainedModel(
            id=model_id,
            dataset_id=dataset.id,
            model_name=model_name,
            model_version=model_version,
            problem_type=problem_type,
            target_column=target_column,
            feature_columns=training_result["feature_columns"],
            metrics=training_result["best_metrics"],
            training_config={
                "algorithm": model_name,
                "model_comparisons": training_result["model_comparisons"],
                "numeric_columns": training_result["numeric_columns"],
                "categorical_columns": training_result["categorical_columns"],
                "removed_identifier_columns": training_result[
                    "removed_identifier_columns"
                ],
                "removed_constant_columns": training_result[
                    "removed_constant_columns"
                ],
                "training_rows": training_result["training_rows"],
                "testing_rows": training_result["testing_rows"],
                "cross_validation_folds": training_result[
                    "cross_validation_folds"
                ],
                "cross_validation_metrics": training_result[
                    "best_cross_validation_metrics"
                ],
                "selection_metric": training_result["selection_metric"],
                "selection_score": training_result["selection_score"],
                "positive_class": training_result["positive_class"],
                "decision_threshold": training_result["decision_threshold"],
                "threshold_tuning": training_result["threshold_tuning"],
                "feature_baseline": training_result["feature_baseline"],
                "class_labels": training_result["class_labels"],
                "global_feature_importance": (
                    ModelExplainabilityService.global_feature_importance(
                        training_result["best_model"]
                    )
                ),
            },
            artifact_path=artifact_path,
            training_rows=training_result["training_rows"],
            status="trained",
            trained_at=datetime.now(timezone.utc),
        )

        try:
            db.add(trained_model)
            db.commit()
            db.refresh(trained_model)

        except Exception:
            db.rollback()

            artifact = Path(artifact_path)
            if artifact.exists():
                artifact.unlink()

            raise

        return {
            "model_id": str(trained_model.id),
            "dataset_id": str(trained_model.dataset_id),
            "model_name": trained_model.model_name,
            "model_version": trained_model.model_version,
            "problem_type": trained_model.problem_type,
            "target_column": trained_model.target_column,
            "feature_columns": trained_model.feature_columns,
            "metrics": trained_model.metrics,
            "cross_validation_folds": training_result[
                "cross_validation_folds"
            ],
            "cross_validation_metrics": training_result[
                "best_cross_validation_metrics"
            ],
            "training_rows": trained_model.training_rows,
            "status": trained_model.status,
            "selection_metric": training_result["selection_metric"],
            "selection_score": training_result["selection_score"],
            "positive_class": training_result["positive_class"],
            "decision_threshold": training_result["decision_threshold"],
            "threshold_tuning": training_result["threshold_tuning"],
            "model_comparisons": training_result["model_comparisons"],
        }

    @staticmethod
    def set_active(
        db: Session,
        model_id: uuid.UUID,
        active: bool,
    ) -> TrainedModel | None:
        model = db.query(TrainedModel).filter(
            TrainedModel.id == model_id
        ).first()
        if model is None:
            return None

        try:
            if active:
                if model.status not in {"trained", "active", "inactive"}:
                    raise ValueError("Only trained models can be activated")
                if not model.artifact_path:
                    raise ValueError("Model artifact is missing")
                (
                    db.query(TrainedModel)
                    .filter(
                        TrainedModel.dataset_id == model.dataset_id,
                        TrainedModel.model_name == model.model_name,
                        TrainedModel.id != model.id,
                        TrainedModel.status == "active",
                    )
                    .update(
                        {TrainedModel.status: "inactive"},
                        synchronize_session=False,
                    )
                )
                model.status = "active"
            else:
                model.status = "inactive"
            db.commit()
            db.refresh(model)
            return model
        except Exception:
            db.rollback()
            raise

    @staticmethod
    def delete_model(
        db: Session,
        model_id: uuid.UUID,
    ) -> bool:
        model = db.query(TrainedModel).filter(
            TrainedModel.id == model_id
        ).first()
        if model is None:
            return False

        artifact = None
        quarantined_artifact = None
        if model.artifact_path:
            artifact = Path(model.artifact_path).resolve()
            artifact_root = ModelArtifactService.ARTIFACT_DIR.resolve()
            try:
                artifact.relative_to(artifact_root)
            except ValueError as exc:
                raise ValueError(
                    "Model artifact is outside the approved directory"
                ) from exc
            if artifact.exists():
                quarantined_artifact = artifact.with_name(
                    f".{artifact.name}.{uuid.uuid4().hex}.deleting"
                )
                artifact.replace(quarantined_artifact)

        try:
            db.delete(model)
            db.commit()
        except Exception:
            db.rollback()
            if quarantined_artifact and quarantined_artifact.exists():
                quarantined_artifact.replace(artifact)
            raise

        if quarantined_artifact and quarantined_artifact.exists():
            quarantined_artifact.unlink()
        return True

    @staticmethod
    def _next_version(existing_versions: list[str]) -> str:
        versions = []
        for version in existing_versions:
            match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version)
            if match:
                versions.append(tuple(map(int, match.groups())))

        if not versions:
            return "1.0.0"

        major, minor, patch = max(versions)
        return f"{major}.{minor}.{patch + 1}"
