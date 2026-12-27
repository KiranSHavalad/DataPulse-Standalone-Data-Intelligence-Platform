
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline


class ModelExplainabilityService:

    @classmethod
    def explain_predictions(
        cls,
        model: Pipeline,
        df: pd.DataFrame,
        predicted_values: np.ndarray,
    ) -> list[dict[str, Any]] | None:

        if not isinstance(model, Pipeline):
            return None

        estimator = model.named_steps.get("model")

        if isinstance(estimator, LogisticRegression):
            return cls._explain_logistic_regression(
                model,
                df,
                predicted_values,
            )
        if isinstance(estimator, LinearRegression):
            return cls._explain_linear_regression(
                model,
                df,
                predicted_values,
            )

        return None

    @classmethod
    def global_feature_importance(
        cls,
        model: Pipeline,
    ) -> dict[str, Any] | None:
        if not isinstance(model, Pipeline):
            return None

        estimator = model.named_steps.get("model")
        if isinstance(estimator, (RandomForestClassifier, RandomForestRegressor)):
            values = estimator.feature_importances_
            method = "random_forest_impurity_importance"
        elif isinstance(estimator, LogisticRegression):
            values = np.mean(np.abs(estimator.coef_), axis=0)
            method = "mean_absolute_logistic_coefficient"
        elif isinstance(estimator, LinearRegression):
            values = np.mean(np.abs(np.atleast_2d(estimator.coef_)), axis=0)
            method = "mean_absolute_linear_coefficient"
        else:
            return None

        feature_mapping = cls._get_feature_mapping(
            model.named_steps["preprocessor"]
        )
        if len(feature_mapping) != len(values):
            return None

        grouped_importance: dict[str, float] = {}
        for feature, value in zip(feature_mapping, values):
            grouped_importance[feature] = (
                grouped_importance.get(feature, 0.0) + float(value)
            )

        ranked_features = sorted(
            grouped_importance.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        return {
            "method": method,
            "interpretation": (
                "Global model importance, not an individual prediction "
                "contribution or evidence of causation."
            ),
            "features": [
                {"feature": feature, "importance": round(value, 6)}
                for feature, value in ranked_features
            ],
        }

    @staticmethod
    def _get_feature_mapping(preprocessor) -> list[str]:

        feature_mapping = []

        for transformer_name, transformer, columns in preprocessor.transformers_:

            if transformer_name == "remainder" or transformer == "drop":
                continue

            columns = list(columns)

            if transformer_name == "numeric":
                feature_mapping.extend(columns)

            elif transformer_name == "categorical":
                encoder = transformer.named_steps["encoder"]

                for column, categories in zip(
                    columns,
                    encoder.categories_,
                ):
                    feature_mapping.extend(
                        [column] * len(categories)
                    )

        return feature_mapping

    @classmethod
    def _explain_logistic_regression(
        cls,
        model,
        df,
        predicted_values,
    ):

        estimator = model.named_steps["model"]
        preprocessor = model.named_steps["preprocessor"]

        if estimator.coef_.shape[0] != 1:
            return None

        transformed_data = preprocessor.transform(df)

        coefficients = estimator.coef_[0]
        intercept = float(estimator.intercept_[0])
        classes = estimator.classes_

        feature_mapping = cls._get_feature_mapping(preprocessor)

        if len(feature_mapping) != len(coefficients):
            return None

        explanations = []

        for row_index, predicted_value in enumerate(predicted_values):

            transformed_row = np.asarray(
                transformed_data[row_index]
            ).ravel()

            raw_contributions = transformed_row * coefficients

            direction = (
                1.0 if predicted_value == classes[1] else -1.0
            )

            grouped_contributions = {}

            for feature_name, contribution in zip(
                feature_mapping,
                raw_contributions,
            ):
                grouped_contributions[feature_name] = (
                    grouped_contributions.get(feature_name, 0.0)
                    + float(contribution * direction)
                )

            feature_contributions = []

            for feature_name, contribution in grouped_contributions.items():

                feature_contributions.append({
                    "feature": str(feature_name),
                    "input_value": str(
                        df.iloc[row_index][feature_name]
                    ),
                    "contribution": round(contribution, 6),
                    "impact": (
                        "supports_prediction"
                        if contribution > 0
                        else "opposes_prediction"
                        if contribution < 0
                        else "neutral"
                    ),
                })

            feature_contributions.sort(
                key=lambda item: abs(item["contribution"]),
                reverse=True,
            )

            decision_score = float(
                direction
                * estimator.decision_function(
                    transformed_data[row_index:row_index + 1]
                )[0]
            )

            base_value = intercept * direction

            explanations.append({
                "method": "logistic_regression_coefficients",
                "interpretation": (
                    "Contributions describe this model's decision score; "
                    "they do not establish causal effects."
                ),
                "explained_class": str(predicted_value),
                "base_value": round(base_value, 6),
                "decision_score": round(decision_score, 6),
                "feature_contributions": feature_contributions,
            })

        return explanations

    @classmethod
    def _explain_linear_regression(
        cls,
        model: Pipeline,
        df: pd.DataFrame,
        predicted_values: np.ndarray,
    ) -> list[dict[str, Any]] | None:
        estimator = model.named_steps["model"]
        preprocessor = model.named_steps["preprocessor"]
        coefficients = np.asarray(estimator.coef_)
        if coefficients.ndim != 1:
            return None

        transformed = np.asarray(preprocessor.transform(df))
        feature_mapping = cls._get_feature_mapping(preprocessor)
        if len(feature_mapping) != len(coefficients):
            return None

        intercept = float(np.asarray(estimator.intercept_).reshape(-1)[0])
        explanations = []
        for row_index, prediction in enumerate(predicted_values):
            raw_contributions = transformed[row_index] * coefficients
            grouped: dict[str, float] = {}
            for feature, contribution in zip(
                feature_mapping,
                raw_contributions,
            ):
                grouped[feature] = grouped.get(feature, 0.0) + float(
                    contribution
                )

            contributions = [
                {
                    "feature": feature,
                    "input_value": str(df.iloc[row_index][feature]),
                    "contribution": round(value, 6),
                    "impact": (
                        "increases_prediction"
                        if value > 0
                        else "decreases_prediction"
                        if value < 0
                        else "neutral"
                    ),
                }
                for feature, value in grouped.items()
            ]
            contributions.sort(
                key=lambda item: abs(item["contribution"]),
                reverse=True,
            )
            explanations.append({
                "method": "linear_regression_coefficients",
                "interpretation": (
                    "Contributions describe this model's prediction, "
                    "not causal effects."
                ),
                "explained_class": "regression_prediction",
                "base_value": round(intercept, 6),
                "decision_score": float(prediction),
                "feature_contributions": contributions,
            })
        return explanations
