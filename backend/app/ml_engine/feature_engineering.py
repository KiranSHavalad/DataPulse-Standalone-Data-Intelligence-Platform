
import pandas as pd


class FeatureEngineering:

    @staticmethod
    def prepare_features(df: pd.DataFrame):

        # Select numeric columns
        numeric_df = df.select_dtypes(include="number").copy()

        if numeric_df.empty:
            raise ValueError(
                "No numeric columns available for anomaly detection"
            )

        # Remove identifier-like columns
        identifier_keywords = [
            "id",
            "customer_id",
            "user_id",
            "phone",
            "mobile",
            "zip",
            "postal"
        ]

        # Remove identifier-like columns
        columns_to_remove = []

        for column in numeric_df.columns:
            name = str(column).lower().strip()

            if (
                name in identifier_keywords
                or name.endswith("_id")
                or name.endswith("id")
            ):
                columns_to_remove.append(column)

        numeric_df = numeric_df.drop(columns=columns_to_remove)

        # Remove columns containing only missing values
        numeric_df = numeric_df.dropna(axis=1, how="all")

        if numeric_df.shape[1] == 0:
            raise ValueError(
                "No usable numeric columns available for anomaly detection"
            )

        return numeric_df