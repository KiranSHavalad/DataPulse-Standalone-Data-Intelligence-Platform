from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from app.ml_engine.model_evaluation_service import ModelEvaluationService
from app.ml_engine.drift_detection import DriftDetection
from app.ml_engine.supervised_feature_engineering import (
    SupervisedFeatureEngineering,
)


class ModelTrainingService:
    RANDOM_STATE = 42
    TEST_SIZE = 0.20
    CV_FOLDS = 5

    CLASSIFICATION_SELECTION_METRICS = {
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    }
    REGRESSION_SELECTION_METRICS = {"mae", "rmse", "r2"}

    @classmethod
    def train_models(
        cls,
        df: pd.DataFrame,
        target_column: str,
        problem_type: str,
        selection_metric: str | None = None,
        tune_threshold: bool = False,
        positive_class: Any | None = None,
    ) -> dict[str, Any]:
        if problem_type not in {"classification", "regression"}:
            raise ValueError("problem_type must be classification or regression")

        if len(df) < 10:
            raise ValueError("At least 10 rows are required for model training")

        prepared = SupervisedFeatureEngineering.prepare_features(
            df,
            target_column,
        )
        X = prepared["X"]
        y = prepared["y"]

        if problem_type == "regression":
            y = pd.to_numeric(y, errors="raise")
            if not np.isfinite(y.to_numpy(dtype=float)).all():
                raise ValueError("Regression target must contain finite values")
            if tune_threshold:
                raise ValueError(
                    "Threshold tuning is only available for binary classification"
                )
            supported_metrics = cls.REGRESSION_SELECTION_METRICS
            default_metric = "r2"
        else:
            class_counts = y.value_counts()
            if len(class_counts) < 2:
                raise ValueError("Classification requires at least two classes")
            if class_counts.min() < 3:
                raise ValueError(
                    "Each classification class must have at least 3 samples "
                    "to retain a holdout example and support cross-validation"
                )
            if tune_threshold and len(class_counts) != 2:
                raise ValueError(
                    "Threshold tuning is only available for binary classification"
                )
            supported_metrics = cls.CLASSIFICATION_SELECTION_METRICS
            default_metric = "f1_macro"

        selection_metric = selection_metric or default_metric
        if selection_metric not in supported_metrics:
            raise ValueError(
                f"selection_metric must be one of {sorted(supported_metrics)} "
                f"for {problem_type}"
            )

        if problem_type == "classification":
            test_rows = int(len(y) * cls.TEST_SIZE)
            train_rows = len(y) - test_rows
            can_stratify = (
                test_rows >= len(class_counts)
                and train_rows >= len(class_counts)
            )
            stratify = y if can_stratify else None
        else:
            stratify = None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=cls.TEST_SIZE,
            random_state=cls.RANDOM_STATE,
            stratify=stratify,
        )

        if problem_type == "classification":
            train_class_counts = y_train.value_counts()
            if train_class_counts.min() < 2:
                raise ValueError(
                    "The training split must contain at least "
                    "2 samples per class for cross-validation"
                )

            cv_folds = min(cls.CV_FOLDS, int(train_class_counts.min()))
            cv_strategy = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=cls.RANDOM_STATE,
            )
            scoring = {
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
                "f1_macro": "f1_macro",
                "precision_weighted": "precision_weighted",
                "recall_weighted": "recall_weighted",
                "f1_weighted": "f1_weighted",
            }
            candidates = {
                "logistic_regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=cls.RANDOM_STATE,
                ),
                "random_forest_classifier": RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=cls.RANDOM_STATE,
                    n_jobs=1,
                ),
            }
        else:
            cv_folds = min(cls.CV_FOLDS, len(y_train) // 2)
            cv_strategy = KFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=cls.RANDOM_STATE,
            )
            scoring = {
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
                "explained_variance": "explained_variance",
            }
            candidates = {
                "linear_regression": LinearRegression(),
                "random_forest_regressor": RandomForestRegressor(
                    n_estimators=200,
                    random_state=cls.RANDOM_STATE,
                    n_jobs=1,
                ),
            }

        comparisons: list[dict[str, Any]] = []
        trained_models: dict[str, Pipeline] = {}

        for model_name, estimator in candidates.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(prepared["preprocessor"])),
                    ("model", estimator),
                ]
            )
            cv_results = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv_strategy,
                scoring=scoring,
                return_train_score=False,
                error_score="raise",
            )
            cv_metrics = cls._summarize_cross_validation(
                cv_results,
                scoring,
                problem_type,
            )

            threshold = 0.5
            threshold_metadata: dict[str, Any] | None = None
            positive_label = positive_class
            oof_metrics: dict[str, Any] | None = None

            if problem_type == "classification":
                if tune_threshold:
                    oof_probabilities = cross_val_predict(
                        clone(pipeline),
                        X_train,
                        y_train,
                        cv=cv_strategy,
                        method="predict_proba",
                    )
                    class_labels = list(np.unique(y_train))
                    positive_label = (
                        class_labels[-1]
                        if positive_class is None
                        else positive_class
                    )
                    if positive_label not in class_labels:
                        raise ValueError(
                            "positive_class must match a class in the target"
                        )
                    threshold, threshold_f1 = cls._tune_binary_threshold(
                        y_train.to_numpy(),
                        oof_probabilities,
                        class_labels,
                        positive_label,
                    )
                    oof_predictions = cls._apply_binary_threshold(
                        oof_probabilities,
                        class_labels,
                        positive_label,
                        threshold,
                    )
                    oof_metrics = ModelEvaluationService.classification_metrics(
                        y_train.to_numpy(),
                        oof_predictions,
                        class_labels,
                        probabilities=oof_probabilities,
                        positive_class=positive_label,
                    )
                    threshold_metadata = {
                        "enabled": True,
                        "method": "out_of_fold_training_predictions",
                        "objective": "positive_class_f1",
                        "positive_class": str(positive_label),
                        "positive_class_f1": threshold_f1,
                    }

            pipeline.fit(X_train, y_train)
            probabilities = (
                pipeline.predict_proba(X_test)
                if problem_type == "classification"
                and hasattr(pipeline, "predict_proba")
                else None
            )
            if problem_type == "classification":
                class_labels = list(pipeline.named_steps["model"].classes_)
                if positive_class is not None:
                    if len(class_labels) != 2:
                        raise ValueError(
                            "positive_class can only be set for "
                            "binary classification"
                        )
                    if positive_class not in class_labels:
                        raise ValueError(
                            "positive_class must match a class in the target"
                        )
                    positive_label = positive_class
                elif len(class_labels) == 2 and positive_label is None:
                    positive_label = class_labels[-1]

                if len(class_labels) == 2 and probabilities is not None:
                    predictions = cls._apply_binary_threshold(
                        probabilities,
                        class_labels,
                        positive_label,
                        threshold,
                    )
                else:
                    predictions = pipeline.predict(X_test)
            else:
                predictions = pipeline.predict(X_test)

            if problem_type == "classification":
                class_labels = list(pipeline.named_steps["model"].classes_)
                metrics = ModelEvaluationService.classification_metrics(
                    y_test.to_numpy(),
                    predictions,
                    class_labels,
                    probabilities=probabilities,
                    positive_class=(
                        positive_label
                        if len(class_labels) == 2
                        else None
                    ),
                )
                metric_values = (
                    oof_metrics if oof_metrics is not None else cv_metrics
                )
                selection_key = (
                    selection_metric
                    if oof_metrics is not None
                    else f"{selection_metric}_mean"
                )
                selection_score = float(metric_values[selection_key])
            else:
                metrics = ModelEvaluationService.regression_metrics(
                    y_test.to_numpy(),
                    predictions,
                )
                selection_key = (
                    f"{selection_metric}_mean"
                    if selection_metric != "r2"
                    else "r2_mean"
                )
                selection_score = float(cv_metrics[selection_key])

            trained_models[model_name] = pipeline
            comparisons.append({
                "model_name": model_name,
                "metrics": metrics,
                "cross_validation_metrics": cv_metrics,
                "selection_metric": selection_metric,
                "selection_score": selection_score,
                "decision_threshold": threshold,
                "threshold_tuning": threshold_metadata,
            })

        lower_is_better = (
            problem_type == "regression"
            and selection_metric in {"mae", "rmse"}
        )
        comparisons.sort(
            key=lambda result: result["selection_score"],
            reverse=not lower_is_better,
        )
        best_result = comparisons[0]
        best_model_name = best_result["model_name"]
        best_model = trained_models[best_model_name]
        class_labels = (
            [
                value.item() if hasattr(value, "item") else value
                for value in best_model.named_steps["model"].classes_
            ]
            if problem_type == "classification"
            else []
        )

        return {
            "problem_type": problem_type,
            "target_column": target_column,
            "feature_columns": X.columns.tolist(),
            "numeric_columns": prepared["numeric_columns"],
            "categorical_columns": prepared["categorical_columns"],
            "removed_identifier_columns": prepared[
                "removed_identifier_columns"
            ],
            "removed_constant_columns": prepared[
                "removed_constant_columns"
            ],
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "cross_validation_folds": cv_folds,
            "best_model_name": best_model_name,
            "best_metrics": best_result["metrics"],
            "best_cross_validation_metrics": best_result[
                "cross_validation_metrics"
            ],
            "selection_metric": selection_metric,
            "selection_score": best_result["selection_score"],
            "positive_class": (
                str(positive_label)
                if problem_type == "classification"
                and len(class_counts) == 2
                else None
            ),
            "decision_threshold": best_result["decision_threshold"],
            "threshold_tuning": best_result["threshold_tuning"],
            "feature_baseline": DriftDetection.build_baseline(X_train),
            "class_labels": class_labels,
            "model_comparisons": comparisons,
            "best_model": best_model,
            "trained_models": trained_models,
        }

    @staticmethod
    def _summarize_cross_validation(
        cv_results: dict[str, np.ndarray],
        scoring: dict[str, str],
        problem_type: str,
    ) -> dict[str, float]:
        summary: dict[str, float] = {}
        for metric_name in scoring:
            values = np.asarray(cv_results[f"test_{metric_name}"], dtype=float)
            if problem_type == "regression" and metric_name in {"mae", "rmse"}:
                values = -values
            summary[f"{metric_name}_mean"] = float(values.mean())
            summary[f"{metric_name}_std"] = float(values.std())
        return summary

    @staticmethod
    def _apply_binary_threshold(
        probabilities: np.ndarray,
        class_labels: list[Any],
        positive_class: Any,
        threshold: float,
    ) -> np.ndarray:
        positive_index = class_labels.index(positive_class)
        negative_class = next(
            label for label in class_labels if label != positive_class
        )
        return np.where(
            probabilities[:, positive_index] >= threshold,
            positive_class,
            negative_class,
        )

    @classmethod
    def _tune_binary_threshold(
        cls,
        y_true: np.ndarray,
        probabilities: np.ndarray,
        class_labels: list[Any],
        positive_class: Any,
    ) -> tuple[float, float]:
        positive_index = class_labels.index(positive_class)
        truth = np.asarray(y_true) == positive_class
        candidate_thresholds = np.unique(
            np.append(np.linspace(0.05, 0.95, 19), 0.5)
        )
        best_threshold = 0.5
        best_score = -1.0
        for threshold in candidate_thresholds:
            predicted_positive = probabilities[:, positive_index] >= threshold
            true_positive = np.logical_and(truth, predicted_positive).sum()
            false_positive = np.logical_and(~truth, predicted_positive).sum()
            false_negative = np.logical_and(truth, ~predicted_positive).sum()
            denominator = 2 * true_positive + false_positive + false_negative
            score = (
                float(2 * true_positive / denominator)
                if denominator
                else 0.0
            )
            if score > best_score or (
                score == best_score
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            ):
                best_threshold = float(threshold)
                best_score = score
        return best_threshold, best_score
