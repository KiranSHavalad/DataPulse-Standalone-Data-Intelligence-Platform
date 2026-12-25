from pathlib import Path

from app.services.profiling_service import ProfilingService
from app.ml_engine.feature_engineering import FeatureEngineering
from app.ml_engine.anomaly_detector import AnomalyDetector


def test_isolation_forest():

    dataset_path = next(
        Path("uploads/datasets").glob("*.csv")
    )

    df = ProfilingService.load_dataset(str(dataset_path))

    features = FeatureEngineering.prepare_features(df)

    detector = AnomalyDetector()

    result = detector.train_and_predict(features)

    print("\nML MODEL RESULT")
    print("Model:", result["model_name"])
    print("Total records:", result["total_records"])
    print("Anomalies:", result["anomaly_count"])
    print("Normal:", result["normal_count"])
    print("Anomaly percentage:", result["anomaly_percentage"])

    print("\nANOMALOUS RECORDS")

    for prediction in result["predictions"]:
        if prediction["prediction"] == "anomaly":
            print(prediction)

    assert result["total_records"] == len(df)
    assert result["anomaly_count"] > 0

