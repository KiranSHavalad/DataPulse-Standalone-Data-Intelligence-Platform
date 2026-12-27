
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


class SupervisedFeatureEngineering:

    IDENTIFIER_KEYWORDS = {
        "id",
        "customer_id",
        "user_id",
        "phone",
        "mobile",
        "zip",
        "postal",
    }

    @classmethod
    def prepare_features(cls, df: pd.DataFrame, target_column: str):

        if df.empty:
            raise ValueError("Dataset is empty")

        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' does not exist"
            )

        X = df.drop(columns=[target_column]).copy()
        y = df[target_column].copy()

        if y.isna().any():
            raise ValueError(
                "Target column contains missing values. "
                "Clean target values before training."
            )

        if y.nunique() < 2:
            raise ValueError(
                "Target column must contain at least two unique values"
            )

        # Remove identifier-like columns.
        columns_to_remove = []

        for column in X.columns:
            name = str(column).lower().strip()

            if (
                name in cls.IDENTIFIER_KEYWORDS
                or name.endswith("_id")
                or name.endswith("id")
            ):
                columns_to_remove.append(column)

        X = X.drop(columns=columns_to_remove)

        # Remove completely empty columns.
        X = X.dropna(axis=1, how="all")

        # Remove constant columns.
        constant_columns = [
            column
            for column in X.columns
            if X[column].nunique(dropna=True) <= 1
        ]

        X = X.drop(columns=constant_columns)

        if X.empty:
            raise ValueError(
                "No usable feature columns available for training"
            )

        # Detect numeric and categorical columns.
        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()
        if numeric_columns:
            X[numeric_columns] = X[numeric_columns].replace(
                [np.inf, -np.inf],
                np.nan,
            )

        categorical_columns = X.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns.tolist()

        unsupported_columns = [
            column
            for column in X.columns
            if column not in numeric_columns + categorical_columns
        ]

        if unsupported_columns:
            raise ValueError(
                "Unsupported feature types found: "
                f"{unsupported_columns}. Convert these columns first."
            )

        transformers = []

        if numeric_columns:
            numeric_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )

            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent",
                            keep_empty_features=True,
                        ),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]
            )

            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        return {
            "X": X,
            "y": y,
            "preprocessor": preprocessor,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "removed_identifier_columns": columns_to_remove,
            "removed_constant_columns": constant_columns,
        }