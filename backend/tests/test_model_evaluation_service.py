import numpy as np

from app.ml_engine.model_evaluation_service import ModelEvaluationService


def test_classification_metrics_include_weighted_and_probability_metrics():
    result = ModelEvaluationService.classification_metrics(
        y_true=[0, 0, 0, 1],
        y_pred=[0, 0, 1, 1],
        class_labels=[0, 1],
        probabilities=np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.3, 0.7],
            [0.1, 0.9],
        ]),
        positive_class=1,
    )

    assert result["accuracy"] == 0.75
    assert result["balanced_accuracy"] == 0.8333333333333333
    assert result["positive_class"] == "1"
    assert result["roc_auc"] is not None
    assert result["pr_auc"] is not None
    assert result["log_loss"] is not None
    assert result["per_class"]["1"]["support"] == 1
    assert len(result["confusion_matrix"]) == 2


def test_classification_metrics_reports_missing_probability_support():
    result = ModelEvaluationService.classification_metrics(
        y_true=["a", "b"],
        y_pred=["a", "b"],
        class_labels=["a", "b"],
    )

    assert result["accuracy"] == 1
    assert result["roc_auc"] is None
    assert result["log_loss"] is None
    assert result["probability_metrics_unavailable_reason"]


def test_regression_metrics_excludes_zero_targets_from_mape():
    result = ModelEvaluationService.regression_metrics(
        y_true=[0, 10, 20],
        y_pred=[5, 8, 24],
    )

    assert result["mse"] == 15
    assert result["mape"] == 20
    assert result["mape_excluded_zero_targets"] == 1
    assert result["residual_statistics"]["mean"] == -7 / 3


def test_regression_metrics_handles_all_zero_targets_for_mape():
    result = ModelEvaluationService.regression_metrics(
        y_true=[0, 0],
        y_pred=[1, -1],
    )

    assert result["mape"] is None
    assert result["mape_excluded_zero_targets"] == 2
