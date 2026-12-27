import json

import pandas as pd

from app.ml_engine.drift_detection import DriftDetection


def test_stable_batch_has_low_numeric_drift():
    training = pd.DataFrame({
        "amount": list(range(100)),
        "region": ["north", "south"] * 50,
    })
    baseline = DriftDetection.build_baseline(training)
    feature_summary, drift_summary = DriftDetection.compare_batch(
        training,
        baseline,
    )

    assert not drift_summary["drift_detected"]
    assert drift_summary["features"]["amount"]["psi"] < 0.2
    assert feature_summary["features"]["amount"]["count"] == 100


def test_shifted_numeric_and_categorical_batches_are_detected():
    training = pd.DataFrame({
        "amount": list(range(100)),
        "region": ["north", "south"] * 50,
    })
    baseline = DriftDetection.build_baseline(training)
    shifted = pd.DataFrame({
        "amount": [1000] * 30,
        "region": ["west"] * 30,
    })

    _, drift_summary = DriftDetection.compare_batch(shifted, baseline)

    assert drift_summary["drift_detected"]
    assert drift_summary["features"]["amount"]["drift_detected"]
    assert drift_summary["features"]["region"]["drift_detected"]
    assert "does not by itself prove" in drift_summary["interpretation"]


def test_drift_summary_does_not_store_raw_categorical_values():
    training = pd.DataFrame({"customer_segment": ["private"] * 10})
    baseline = DriftDetection.build_baseline(training)
    _, drift_summary = DriftDetection.compare_batch(
        pd.DataFrame({"customer_segment": ["private"]}),
        baseline,
    )

    assert "private" not in json.dumps(drift_summary)
