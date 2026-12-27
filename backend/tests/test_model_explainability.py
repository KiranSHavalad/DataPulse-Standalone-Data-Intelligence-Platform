
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.services.model_explainability_service import (
    ModelExplainabilityService,
)


def create_random_forest_pipeline():
    df = pd.DataFrame({
        "tenure_months": [3, 12, 24, 48, 60, 6, 36, 72, 18, 54],
        "monthly_charges": [100, 80, 70, 60, 55, 95, 65, 50, 85, 58],
        "contract_type": [
            "Monthly", "Monthly", "One year", "Two year",
            "Two year", "Monthly", "One year", "Two year",
            "Monthly", "Two year",
        ],
    })

    y = np.array([
        "Yes", "Yes", "No", "No", "No",
        "Yes", "No", "No", "Yes", "No",
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, ["tenure_months", "monthly_charges"]),
        ("categorical", categorical_pipeline, ["contract_type"]),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=50,
            random_state=42,
        )),
    ])

    model.fit(df, y)

    return model, df


def test_random_forest_explainability_is_not_reported_as_local():
    model, df = create_random_forest_pipeline()

    predictions = model.predict(df.iloc[:2])

    explanations = ModelExplainabilityService.explain_predictions(
        model=model,
        df=df.iloc[:2],
        predicted_values=predictions,
    )

    assert explanations is None
    global_importance = (
        ModelExplainabilityService.global_feature_importance(model)
    )
    assert global_importance is not None
    assert global_importance["method"] == (
        "random_forest_impurity_importance"
    )
    assert "not an individual prediction contribution" in (
        global_importance["interpretation"]
    )


def test_random_forest_global_importance_is_ranked():
    model, df = create_random_forest_pipeline()

    global_importance = (
        ModelExplainabilityService.global_feature_importance(model)
    )
    importance_values = [
        item["importance"]
        for item in global_importance["features"]
    ]

    assert importance_values == sorted(
        importance_values,
        reverse=True,
    )


def test_linear_regression_provides_local_contributions():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "spend": [100, 110, 150, 170, 200, 220],
    })
    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), ["age", "spend"]),
        ])),
        ("model", LinearRegression()),
    ])
    target = np.array([10, 12, 15, 20, 25, 28])
    model.fit(df, target)

    explanations = ModelExplainabilityService.explain_predictions(
        model,
        df.iloc[:1],
        model.predict(df.iloc[:1]),
    )

    assert explanations is not None
    assert explanations[0]["method"] == "linear_regression_coefficients"
    assert "not causal effects" in explanations[0]["interpretation"]


def test_unsupported_model_returns_none():
    model, df = create_random_forest_pipeline()

    model.steps[-1] = (
        "model",
        DummyRegressor(),
    )

    predictions = np.array([1, 0])

    result = ModelExplainabilityService.explain_predictions(
        model=model,
        df=df.iloc[:2],
        predicted_values=predictions,
    )

    assert result is None
