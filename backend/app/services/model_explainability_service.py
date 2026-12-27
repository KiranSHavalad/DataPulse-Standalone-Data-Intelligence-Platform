
from typing import Any

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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

        if isinstance(estimator, RandomForestClassifier):
            return cls._explain_random_forest(
                model,
                df,
                predicted_values,
            )

        # Unsupported model: predictions should still work.
        return None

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
                "explained_class": str(predicted_value),
                "base_value": round(base_value, 6),
                "decision_score": round(decision_score, 6),
                "feature_contributions": feature_contributions,
            })

        return explanations

    @classmethod
    def _explain_random_forest(
        cls,
        model,
        df,
        predicted_values,
    ):

        estimator = model.named_steps["model"]
        preprocessor = model.named_steps["preprocessor"]

        feature_mapping = cls._get_feature_mapping(preprocessor)

        importances = estimator.feature_importances_

        if len(feature_mapping) != len(importances):
            return None

        # Aggregate one-hot encoded feature importances
        # into their original feature names.
        grouped_importances = {}

        for feature_name, importance in zip(
            feature_mapping,
            importances,
        ):
            grouped_importances[feature_name] = (
                grouped_importances.get(feature_name, 0.0)
                + float(importance)
            )

        ranked_features = sorted(
            grouped_importances.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        explanations = []

        for row_index, predicted_value in enumerate(predicted_values):

            feature_contributions = []

            for feature_name, importance in ranked_features:

                feature_contributions.append({
                    "feature": str(feature_name),
                    "input_value": str(
                        df.iloc[row_index][feature_name]
                    ),
                    "contribution": round(importance, 6),
                    "impact": "globally_important",
                })

            explanations.append({
                "method": "random_forest_feature_importance",
                "explained_class": str(predicted_value),
                "base_value": None,
                "decision_score": None,
                "feature_contributions": feature_contributions,
            })

        return explanations
