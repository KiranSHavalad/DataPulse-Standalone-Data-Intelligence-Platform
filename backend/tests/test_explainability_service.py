
import pandas as pd

from app.services.explainability_service import ExplainabilityService


def test_anomaly_explanation_identifies_unusual_features():

    features = pd.DataFrame({
        "age": [25, 28, 30, 32, 29, 31, 27, 999],
        "total_spend": [
            1000, 1200, 1100, 1300,
            1250, 1150, 1050, 980000
        ]
    })

    ml_result = {
        "model_name": "IsolationForest",
        "model_version": "1.0.0",
        "predictions": [
            {
                "row_index": 7,
                "prediction": "anomaly",
                "anomaly_score": 0.45
            },
            {
                "row_index": 0,
                "prediction": "normal",
                "anomaly_score": -0.12
            }
        ]
    }

    result = ExplainabilityService.explain_predictions(
        features,
        ml_result
    )

    anomaly = result["predictions"][0]
    normal = result["predictions"][1]

    assert len(anomaly["explanation"]) > 0
    assert len(anomaly["explanation"]) <= 3

    assert anomaly["explanation"][0]["feature"] in [
        "age",
        "total_spend"
    ]

    assert normal["explanation"] == []


def test_skipped_ml_result():

    ml_result = {
        "status": "skipped",
        "reason": "Insufficient numeric features"
    }

    result = ExplainabilityService.explain_predictions(
        pd.DataFrame(),
        ml_result
    )

    assert result["status"] == "skipped"
