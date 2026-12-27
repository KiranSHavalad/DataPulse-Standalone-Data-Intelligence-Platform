
import pandas as pd
import pytest

from app.ml_engine.model_training_service import (
    ModelTrainingService,
)


@pytest.fixture
def classification_dataset():

    return pd.DataFrame({
        "age": [20 + (i % 40) for i in range(100)],
        "monthly_spend": [100 + (i * 10) for i in range(100)],
        "city": ["Hubli", "Bangalore", "Mysore", "Delhi"] * 25,
        "customer_id": range(1000, 1100),
        "churn": [i % 2 for i in range(100)],
    })


@pytest.fixture
def regression_dataset():

    return pd.DataFrame({
        "age": [20 + (i % 40) for i in range(100)],
        "monthly_spend": [100 + (i * 10) for i in range(100)],
        "city": ["Hubli", "Bangalore", "Mysore", "Delhi"] * 25,
        "revenue": [
            500 + (i * 25) + (i % 5) * 10
            for i in range(100)
        ],
    })


def test_classification_training(classification_dataset):

    result = ModelTrainingService.train_models(
        classification_dataset,
        "churn",
        "classification",
    )

    assert result["problem_type"] == "classification"
    assert result["best_model"] is not None
    assert len(result["model_comparisons"]) == 2

    assert "accuracy" in result["best_metrics"]
    assert "f1_macro" in result["best_metrics"]
    assert "balanced_accuracy" in result["best_metrics"]
    assert "f1_weighted" in result["best_metrics"]
    assert "confusion_matrix" in result["best_metrics"]
    assert result["selection_metric"] == "f1_macro"
    assert result["positive_class"] == "1"

    assert result["training_rows"] + result["testing_rows"] == 100


def test_regression_training(regression_dataset):

    result = ModelTrainingService.train_models(
        regression_dataset,
        "revenue",
        "regression",
    )

    assert result["problem_type"] == "regression"
    assert result["best_model"] is not None
    assert len(result["model_comparisons"]) == 2

    assert "mae" in result["best_metrics"]
    assert "rmse" in result["best_metrics"]
    assert "r2" in result["best_metrics"]
    assert "mse" in result["best_metrics"]
    assert "explained_variance" in result["best_metrics"]
    assert "mape" in result["best_metrics"]
    assert "residual_statistics" in result["best_metrics"]


def test_binary_threshold_tuning_uses_training_side_validation(
    classification_dataset,
):
    result = ModelTrainingService.train_models(
        classification_dataset,
        "churn",
        "classification",
        tune_threshold=True,
    )

    assert 0.05 <= result["decision_threshold"] <= 0.95
    assert result["threshold_tuning"]["method"] == (
        "out_of_fold_training_predictions"
    )
    assert result["positive_class"] == "1"


def test_invalid_problem_type(classification_dataset):

    with pytest.raises(ValueError, match="problem_type"):

        ModelTrainingService.train_models(
            classification_dataset,
            "churn",
            "unknown",
        )


def test_small_dataset():

    df = pd.DataFrame({
        "age": [20, 30, 40],
        "churn": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="At least 10 rows"):

        ModelTrainingService.train_models(
            df,
            "churn",
            "classification",
        )


def test_rare_class_is_rejected_when_training_split_cannot_support_cv():
    df = pd.DataFrame({
        "feature": list(range(100)),
        "target": [0] * 98 + [1] * 2,
    })

    with pytest.raises(ValueError, match="at least 3 samples"):
        ModelTrainingService.train_models(
            df,
            "target",
            "classification",
        )
