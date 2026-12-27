
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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


def test_random_forest_explainability():
    model, df = create_random_forest_pipeline()

    predictions = model.predict(df.iloc[:2])

    explanations = ModelExplainabilityService.explain_predictions(
        model=model,
        df=df.iloc[:2],
        predicted_values=predictions,
    )

    assert explanations is not None
    assert len(explanations) == 2

    for explanation in explanations:
        assert explanation["method"] == "random_forest_feature_importance"
        assert explanation["explained_class"] in ["Yes", "No"]
        assert explanation["base_value"] is None
        assert explanation["decision_score"] is None
        assert len(explanation["feature_contributions"]) == 3


def test_random_forest_feature_importance_is_ranked():
    model, df = create_random_forest_pipeline()

    predictions = model.predict(df.iloc[:1])

    explanations = ModelExplainabilityService.explain_predictions(
        model=model,
        df=df.iloc[:1],
        predicted_values=predictions,
    )

    contributions = explanations[0]["feature_contributions"]

    importance_values = [
        item["contribution"] for item in contributions
    ]

    assert importance_values == sorted(
        importance_values,
        reverse=True,
    )

    assert all(
        item["impact"] == "globally_important"
        for item in contributions
    )


def test_unsupported_model_returns_none():
    model, df = create_random_forest_pipeline()

    model.steps[-1] = (
        "model",
        __import__("sklearn.linear_model", fromlist=["LinearRegression"])
        .LinearRegression(),
    )

    predictions = np.array([1, 0])

    result = ModelExplainabilityService.explain_predictions(
        model=model,
        df=df.iloc[:2],
        predicted_values=predictions,
    )

    assert result is None
