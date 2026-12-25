
import pandas as pd
# import numpy as np
from pathlib import Path


class ProfilingService:

    @staticmethod
    def load_dataset(file_path: str) -> pd.DataFrame:
        """Load a CSV or Excel dataset."""

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError("Dataset file not found")

        extension = path.suffix.lower()

        if extension == ".csv":
            return pd.read_csv(path)

        if extension == ".xlsx":
            return pd.read_excel(path, engine="openpyxl")

        raise ValueError("Unsupported file format")

    @staticmethod
    def profile_dataset(df: pd.DataFrame) -> dict:
        """Generate dataset-level and column-level statistics."""

        if df.empty and len(df.columns) == 0:
            raise ValueError("Dataset contains no rows or columns")

        total_rows = len(df)
        total_columns = len(df.columns)

        column_profiles = []

        for column in df.columns:
            series = df[column]

            missing_values = int(series.isna().sum())
            unique_values = int(series.nunique(dropna=True))

            profile = {
                "column_name": str(column),
                "data_type": str(series.dtype),
                "missing_values": missing_values,
                "missing_percentage": round(
                    (missing_values / total_rows) * 100, 2
                ) if total_rows else 0,
                "unique_values": unique_values,
                "is_constant": unique_values <= 1,
            }

            if pd.api.types.is_numeric_dtype(series):
                numeric = pd.to_numeric(series, errors="coerce").dropna()

                profile.update({
                    "minimum": float(numeric.min()) if not numeric.empty else None,
                    "maximum": float(numeric.max()) if not numeric.empty else None,
                    "mean": round(float(numeric.mean()), 2) if not numeric.empty else None,
                    "median": round(float(numeric.median()), 2) if not numeric.empty else None,
                    "standard_deviation": round(float(numeric.std()), 2)
                    if len(numeric) > 1 else None,
                })

            else:
                top_values = series.dropna().astype(str).value_counts().head(5)

                profile["top_values"] = [
                    {
                        "value": str(value),
                        "count": int(count)
                    }
                    for value, count in top_values.items()
                ]

            column_profiles.append(profile)

        duplicate_rows = int(df.duplicated().sum())

        empty_columns = [
            str(column)
            for column in df.columns
            if df[column].isna().all()
        ]

        return {
            "dataset_summary": {
                "total_rows": total_rows,
                "total_columns": total_columns,
                "duplicate_rows": duplicate_rows,
                "empty_columns": empty_columns,
            },
            "column_profiles": column_profiles,
        }
