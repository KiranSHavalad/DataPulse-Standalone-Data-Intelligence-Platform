import pytest

from app.services.model_monitoring_service import ModelMonitoringService


def test_classification_prediction_distribution_reports_counts_and_rates():
    summary = ModelMonitoringService._prediction_distribution(
        "classification",
        [
            {"predicted_value": 1},
            {"predicted_value": 1},
            {"predicted_value": 0},
        ],
    )

    assert summary["counts"] == {"1": 2, "0": 1}
    assert summary["proportions"]["1"] == 2 / 3


def test_regression_prediction_distribution_reports_numeric_summary():
    summary = ModelMonitoringService._prediction_distribution(
        "regression",
        [
            {"predicted_value": 10},
            {"predicted_value": 20},
        ],
    )

    assert summary["mean"] == 15
    assert summary["minimum"] == 10
    assert summary["maximum"] == 20


def test_performance_degradation_compares_like_metrics_with_baseline():
    result = ModelMonitoringService._compare_to_baseline(
        {"f1_macro": 0.8, "rmse": 10},
        {"f1_macro": 0.65, "rmse": 13},
    )

    assert result["performance_degraded"]
    assert result["f1_macro"]["delta"] == pytest.approx(-0.15)
