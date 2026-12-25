
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from sqlalchemy.orm import Session

from app.models.dataset import Dataset
from app.models.analysis_run import AnalysisRun
from app.models.data_quality_result import DataQualityResult
from app.services.recommendation_service import RecommendationService
from app.services.profiling_service import ProfilingService
from app.services.quality_service import QualityService
from app.services.explainability_service import ExplainabilityService
from app.ml_engine.feature_engineering import FeatureEngineering
from app.ml_engine.anomaly_detector import AnomalyDetector
from app.models.ml_prediction import MLPrediction
from app.services.risk_scoring_service import RiskScoringService


class AnalysisService:

    @staticmethod
    def resolve_dataset_path(storage_path: str) -> Path:
        path = Path(storage_path)

        if not path.is_absolute():
            backend_dir = Path(__file__).resolve().parents[2]
            path = backend_dir / path

        return path

    @staticmethod
    def analyze_dataset(db: Session, dataset_id):

        dataset = db.get(Dataset, dataset_id)

        if not dataset:
            raise ValueError("Dataset not found")

        start_time = perf_counter()

        # Create an analysis record
        analysis = AnalysisRun(
            dataset_id=dataset.id,
            status="running",
            rows_scanned=0,
        )

        db.add(analysis)
        db.commit()
        db.refresh(analysis)

        try:
            # 1. Load dataset
            file_path = AnalysisService.resolve_dataset_path(
                dataset.storage_path
            )

            df = ProfilingService.load_dataset(str(file_path))

            # 2. Run profiling
            profile = ProfilingService.profile_dataset(df)

            # 3. Run quality checks
            quality_issues = QualityService.check_quality(df)
            
            # 4. Run ML anomaly detection
            ml_result = None

            try:
                features = FeatureEngineering.prepare_features(df)

                detector = AnomalyDetector()

                ml_result = detector.train_and_predict(features)
                ml_result = ExplainabilityService.explain_predictions(
                        features=features,
                        ml_result=ml_result,
                        top_n=3
                    )

                # Persist individual ML predictions
                for prediction in ml_result["predictions"]:

                    ml_record = MLPrediction(
                        analysis_run_id=analysis.id,
                        model_name=ml_result["model_name"],
                        model_version=ml_result["model_version"],
                        prediction_type="anomaly_detection",
                        prediction_score=prediction["anomaly_score"],
                        label=prediction["prediction"],
                        explanation={
                            "row_index": prediction["row_index"],
                            "features": prediction.get("explanation", [])
                        }
                    )

                    db.add(ml_record)

            except ValueError as exc:
                # Dataset may not have enough usable numeric features.
                ml_result = {
                    "status": "skipped",
                    "reason": str(exc)
                }

            # 4. Update dataset metadata
            dataset.row_count = len(df)
            dataset.column_count = len(df.columns)
            
            # 5. Calculate overall dataset risk
            risk_result = RiskScoringService.calculate_risk(
                quality_issues=quality_issues,
                ml_result=ml_result
            )
            analysis.risk_data = risk_result
            # 6. Generate data quality recommendations
            recommendations = RecommendationService.generate_recommendations(
                quality_issues=quality_issues,
                ml_result=ml_result
            )

            # 7. Persist recommendations
            analysis.recommendations = recommendations
                        
            # 5. Persist complete profiling output
            analysis.profile_data = profile

            # 5. Store quality issues
            for issue in quality_issues:

                result = DataQualityResult(
                    analysis_run_id=analysis.id,
                    column_name=issue.get("column_name"),
                    check_type="quality_rule",
                    metric_name=issue["issue"],
                    metric_value=issue.get("count", 0),
                    passed=False,
                    severity=issue.get("severity", "medium"),
                    details=issue,
                )

                db.add(result)

            # 6. Complete analysis
            duration_ms = int(
                (perf_counter() - start_time) * 1000
            )

            analysis.status = "completed"
            analysis.rows_scanned = len(df)
            analysis.duration_ms = duration_ms
            analysis.completed_at = datetime.now(timezone.utc)

            db.commit()
            db.refresh(analysis)

            return {
                "analysis_id": str(analysis.id),
                "dataset_id": str(dataset.id),
                "status": analysis.status,
                "duration_ms": duration_ms,
                "dataset_summary": profile["dataset_summary"],
                "column_profiles": profile["column_profiles"],
                "quality_issues": quality_issues,
                "total_quality_issues": len(quality_issues),
                "ml_result": ml_result,
                "risk_result": risk_result,
            }

        except Exception as exc:

            db.rollback()

            failed_analysis = db.get(
                AnalysisRun,
                analysis.id
            )

            if failed_analysis:
                failed_analysis.status = "failed"
                failed_analysis.error_message = str(exc)
                failed_analysis.completed_at = datetime.now(
                    timezone.utc
                )
                db.commit()

            raise
