
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from app.ml_engine.supervised_feature_engineering import (
    SupervisedFeatureEngineering,
)


class ModelTrainingService:

    RANDOM_STATE = 42
    TEST_SIZE = 0.20
    CV_FOLDS = 5

    @classmethod
    def train_models(
        cls,
        df: pd.DataFrame,
        target_column: str,
        problem_type: str,
    ) -> dict:

        if problem_type not in {"classification", "regression"}:
            raise ValueError(
                "problem_type must be classification or regression"
            )

        if len(df) < 10:
            raise ValueError(
                "At least 10 rows are required for model training"
            )

        prepared = SupervisedFeatureEngineering.prepare_features(
            df,
            target_column,
        )

        X = prepared["X"]
        y = prepared["y"]

        if problem_type == "regression":
            y = pd.to_numeric(y, errors="raise")

        if problem_type == "classification":

            class_counts = y.value_counts()

            if len(class_counts) < 2:
                raise ValueError(
                    "Classification requires at least two classes"
                )

            if class_counts.min() < 2:
                raise ValueError(
                    "Each classification class must have at least "
                    "2 samples for cross-validation"
                )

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

            cv_folds = min(
                cls.CV_FOLDS,
                int(train_class_counts.min()),
            )

            cv_strategy = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=cls.RANDOM_STATE,
            )

            scoring = {
                "accuracy": "accuracy",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
                "f1_macro": "f1_macro",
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

            cv_folds = min(cls.CV_FOLDS, len(y_train))

            cv_strategy = KFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=cls.RANDOM_STATE,
            )

            scoring = {
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            }

            candidates = {
                "linear_regression": LinearRegression(),
                "random_forest_regressor": RandomForestRegressor(
                    n_estimators=200,
                    random_state=cls.RANDOM_STATE,
                    n_jobs=1,
                ),
            }

        results = []
        trained_models = {}

        for model_name, estimator in candidates.items():

            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        clone(prepared["preprocessor"]),
                    ),
                    ("model", estimator),
                ]
            )

            # Cross-validation runs only on the training split.
            # The final test split remains untouched.
            cv_results = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv_strategy,
                scoring=scoring,
                return_train_score=False,
                error_score="raise",
            )

            if problem_type == "classification":

                cv_metrics = {}

                for metric_name in scoring:
                    values = cv_results[
                        f"test_{metric_name}"
                    ]

                    cv_metrics[f"{metric_name}_mean"] = float(
                        values.mean()
                    )

                    cv_metrics[f"{metric_name}_std"] = float(
                        values.std()
                    )

                selection_score = cv_metrics["f1_macro_mean"]

            else:

                cv_metrics = {
                    "mae_mean": float(
                        -cv_results["test_mae"].mean()
                    ),
                    "mae_std": float(
                        cv_results["test_mae"].std()
                    ),
                    "rmse_mean": float(
                        -cv_results["test_rmse"].mean()
                    ),
                    "rmse_std": float(
                        cv_results["test_rmse"].std()
                    ),
                    "r2_mean": float(
                        cv_results["test_r2"].mean()
                    ),
                    "r2_std": float(
                        cv_results["test_r2"].std()
                    ),
                }

                selection_score = cv_metrics["r2_mean"]

            # Fit final candidate on the complete training split.
            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if problem_type == "classification":

                metrics = {
                    "accuracy": float(
                        accuracy_score(y_test, predictions)
                    ),
                    "precision_macro": float(
                        precision_score(
                            y_test,
                            predictions,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "recall_macro": float(
                        recall_score(
                            y_test,
                            predictions,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "f1_macro": float(
                        f1_score(
                            y_test,
                            predictions,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                }

            else:

                metrics = {
                    "mae": float(
                        mean_absolute_error(y_test, predictions)
                    ),
                    "rmse": float(
                        mean_squared_error(
                            y_test,
                            predictions,
                        ) ** 0.5
                    ),
                    "r2": float(
                        r2_score(y_test, predictions)
                    ),
                }

            trained_models[model_name] = pipeline

            results.append({
                "model_name": model_name,
                "metrics": metrics,
                "cross_validation_metrics": cv_metrics,
                "selection_score": float(selection_score),
            })

        # Select the model using cross-validation performance.
        results.sort(
            key=lambda result: result["selection_score"],
            reverse=True,
        )

        best_result = results[0]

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
            "best_model_name": best_result["model_name"],
            "best_metrics": best_result["metrics"],
            "best_cross_validation_metrics": (
                best_result["cross_validation_metrics"]
            ),
            "model_comparisons": results,
            "best_model": trained_models[
                best_result["model_name"]
            ],
            "trained_models": trained_models,
        }
