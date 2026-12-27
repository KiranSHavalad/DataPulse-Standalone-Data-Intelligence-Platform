
import pandas as pd
import pytest

from app.ml_engine.supervised_feature_engineering import (
    SupervisedFeatureEngineering,
)


@pytest.fixture
def sample_dataset():
    return pd.DataFrame({
        "customer_id": [101, 102, 103, 104, 105, 106],
        "age": [25, 35, None, 45, 30, 40],
        "monthly_spend": [100, 200, 150, 300, 250, 180],
        "city": ["Hubli", "Bangalore", "Hubli", None, "Mysore", "Delhi"],
        "gender": ["M", "F", "M", "F", "M", "F"],
        "constant_column": ["same"] * 6,
        "churn": [0, 1, 0, 1, 0, 1],
    })


def test_prepare_features(sample_dataset):

    result = SupervisedFeatureEngineering.prepare_features(
        sample_dataset,
        "churn",
    )

    assert "churn" not in result["X"].columns
    assert "customer_id" not in result["X"].columns
    assert "constant_column" not in result["X"].columns

    assert result["numeric_columns"] == [
        "age",
        "monthly_spend",
    ]

    assert result["categorical_columns"] == [
        "city",
        "gender",
    ]


def test_preprocessor_transforms_data(sample_dataset):

    result = SupervisedFeatureEngineering.prepare_features(
        sample_dataset,
        "churn",
    )

    X_transformed = result["preprocessor"].fit_transform(
        result["X"]
    )

    assert X_transformed.shape[0] == 6
    assert X_transformed.shape[1] > 0


def test_missing_target_column(sample_dataset):

    with pytest.raises(ValueError, match="does not exist"):

        SupervisedFeatureEngineering.prepare_features(
            sample_dataset,
            "invalid_target",
        )


def test_missing_target_values(sample_dataset):

    sample_dataset.loc[0, "churn"] = None

    with pytest.raises(ValueError, match="missing values"):

        SupervisedFeatureEngineering.prepare_features(
            sample_dataset,
            "churn",
        )


def test_constant_target(sample_dataset):

    sample_dataset["churn"] = 0

    with pytest.raises(ValueError, match="at least two unique values"):

        SupervisedFeatureEngineering.prepare_features(
            sample_dataset,
            "churn",
        )


def test_no_usable_features():

    df = pd.DataFrame({
        "customer_id": [101, 102, 103],
        "churn": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="No usable feature columns"):

        SupervisedFeatureEngineering.prepare_features(
            df,
            "churn",
        )


def test_infinite_numeric_values_are_imputed_as_missing(sample_dataset):
    sample_dataset.loc[0, "age"] = float("inf")
    sample_dataset.loc[1, "age"] = float("-inf")
    prepared = SupervisedFeatureEngineering.prepare_features(
        sample_dataset,
        "churn",
    )

    transformed = prepared["preprocessor"].fit_transform(prepared["X"])

    assert pd.notna(transformed).all()