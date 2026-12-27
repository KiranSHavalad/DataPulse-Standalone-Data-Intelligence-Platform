
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.models.dataset import Dataset
from app.models.trained_model import TrainedModel
from app.services.profiling_service import ProfilingService
from app.ml_engine.model_training_service import ModelTrainingService
from app.ml_engine.model_artifact_service import ModelArtifactService


class ModelRegistryService:

    @staticmethod
    def train_and_register(
        db: Session,
        dataset_id: uuid.UUID,
        target_column: str,
        problem_type: str,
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
        )

        model_id = uuid.uuid4()

        artifact_path = ModelArtifactService.save_model(
            model=training_result["best_model"],
            model_id=model_id,
        )

        trained_model = TrainedModel(
            id=model_id,
            dataset_id=dataset.id,
            model_name=training_result["best_model_name"],
            model_version="1.0.0",
            problem_type=problem_type,
            target_column=target_column,
            feature_columns=training_result["feature_columns"],
            metrics=training_result["best_metrics"],
            training_config={
                "algorithm": training_result["best_model_name"],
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
                "selection_metric": (
                    "f1_macro_mean"
                    if problem_type == "classification"
                    else "r2_mean"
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
            "artifact_path": trained_model.artifact_path,
            "status": trained_model.status,
            "model_comparisons": training_result["model_comparisons"],
        }
