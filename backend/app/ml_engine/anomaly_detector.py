
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


class AnomalyDetector:

    def __init__(self):
        self.model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                RobustScaler()
            ),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.10,
                    random_state=42
                )
            )
        ])

    def train_and_predict(self, features: pd.DataFrame):

        if features is None:
            raise ValueError(
                "No usable features available for anomaly detection"
            )

        if not isinstance(features, pd.DataFrame):
            raise ValueError(
                "Features must be provided as a pandas DataFrame"
            )

        if features.shape[1] == 0:
            raise ValueError(
                "No usable numeric columns available for anomaly detection"
            )

        if len(features) < 10:
            raise ValueError(
                "At least 10 rows are required for anomaly detection"
            )

        # Train model on uploaded dataset
        self.model.fit(features)

        # Predict normal and anomalous records
        predictions = self.model.predict(features)

        # Higher score indicates greater anomaly
        anomaly_scores = -self.model.decision_function(features)

        results = []

        for position, (prediction, score) in enumerate(
            zip(predictions, anomaly_scores)
        ):

            results.append({
                "row_index": int(features.index[position]),
                "prediction": (
                    "anomaly" if prediction == -1 else "normal"
                ),
                "anomaly_score": round(float(score), 6)
            })

        anomaly_count = sum(
            item["prediction"] == "anomaly"
            for item in results
        )

        return {
            "model_name": "IsolationForest",
            "model_version": "1.0.0",
            "total_records": len(results),
            "anomaly_count": anomaly_count,
            "normal_count": len(results) - anomaly_count,
            "anomaly_percentage": round(
                anomaly_count / len(results) * 100, 2
            ),
            "predictions": results
        }
