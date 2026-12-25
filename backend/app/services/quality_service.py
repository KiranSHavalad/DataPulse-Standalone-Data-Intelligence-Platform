
import re
import pandas as pd


class QualityService:

    @staticmethod
    def validate_email(value):
        if pd.isna(value):
            return False

        pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
        return bool(re.match(pattern, str(value).strip()))

    @staticmethod
    def check_quality(df: pd.DataFrame) -> list:

        issues = []

        total_rows = len(df)

        # 1. Missing values
        for column in df.columns:
            missing = int(df[column].isna().sum())

            if missing > 0:
                percentage = round((missing / total_rows) * 100, 2)

                issues.append({
                    "column_name": str(column),
                    "issue": "Missing values",
                    "count": missing,
                    "percentage": percentage,
                    "severity": "high" if percentage > 20 else "medium"
                })

        # 2. Duplicate records
        duplicate_count = int(df.duplicated().sum())

        if duplicate_count > 0:
            issues.append({
                "column_name": None,
                "issue": "Duplicate rows",
                "count": duplicate_count,
                "severity": "high"
            })

        # 3. Invalid email addresses
        email_columns = [
            col for col in df.columns
            if "email" in str(col).lower()
        ]

        for column in email_columns:
            invalid_count = sum(
                not QualityService.validate_email(value)
                for value in df[column]
                if not pd.isna(value)
            )

            if invalid_count > 0:
                issues.append({
                    "column_name": str(column),
                    "issue": "Invalid email addresses",
                    "count": invalid_count,
                    "severity": "high"
                })

        # 4. Invalid age values
        age_columns = [
            col for col in df.columns
            if "age" in str(col).lower()
        ]

        for column in age_columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
            invalid_count = int(
                ((numeric < 0) | (numeric > 120)).sum()
            )

            if invalid_count > 0:
                issues.append({
                    "column_name": str(column),
                    "issue": "Invalid age values",
                    "count": invalid_count,
                    "severity": "high"
                })

        # 5. Negative spending or amount
        amount_columns = [
            col for col in df.columns
            if any(word in str(col).lower()
                   for word in ["spend", "amount", "price", "revenue"])
        ]

        for column in amount_columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
            negative_count = int((numeric < 0).sum())

            if negative_count > 0:
                issues.append({
                    "column_name": str(column),
                    "issue": "Negative monetary values",
                    "count": negative_count,
                    "severity": "high"
                })

        # 6. Empty columns
        for column in df.columns:
            if df[column].isna().all():
                issues.append({
                    "column_name": str(column),
                    "issue": "Entire column is empty",
                    "count": total_rows,
                    "severity": "high"
                })

        # 7. Constant columns
        for column in df.columns:
            if df[column].nunique(dropna=True) == 1:
                issues.append({
                    "column_name": str(column),
                    "issue": "Constant column",
                    "count": total_rows,
                    "severity": "low"
                })

        return issues
