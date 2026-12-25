
class RecommendationService:

    ISSUE_RECOMMENDATIONS = {
        "missing values": {
            "action": "missing_value_handling",
            "priority": "medium",
            "description": "Handle missing values before using this dataset.",
            "suggestions": [
                "Use median imputation for suitable numeric columns.",
                "Use mode imputation for suitable categorical columns.",
                "Consider removing records if missing values cannot be recovered."
            ]
        },
        "invalid email addresses": {
            "action": "email_validation",
            "priority": "high",
            "description": "Some email addresses do not match the expected format.",
            "suggestions": [
                "Validate email formats.",
                "Review invalid records manually.",
                "Quarantine invalid records instead of silently modifying them."
            ]
        },
        "invalid age values": {
            "action": "range_validation",
            "priority": "high",
            "description": "Age values are outside the accepted range.",
            "suggestions": [
                "Review values outside the range 0 to 120.",
                "Check the original source for incorrect entries.",
                "Do not automatically replace extreme values without verification."
            ]
        },
        "negative monetary values": {
            "action": "monetary_validation",
            "priority": "high",
            "description": "Negative monetary values require investigation.",
            "suggestions": [
                "Check whether negative values represent refunds or corrections.",
                "Verify the source transaction.",
                "Apply business-specific validation rules."
            ]
        },
        "duplicate rows": {
            "action": "duplicate_review",
            "priority": "medium",
            "description": "Duplicate records were detected.",
            "suggestions": [
                "Review duplicate records.",
                "Identify the correct business key.",
                "Remove duplicates only after confirming they are redundant."
            ]
        },
        "constant columns": {
            "action": "constant_column_review",
            "priority": "low",
            "description": "A column contains only one distinct value.",
            "suggestions": [
                "Check whether the column is necessary.",
                "Consider excluding it from downstream ML features."
            ]
        }
    }

    @classmethod
    def generate_recommendations(
        cls,
        quality_issues: list,
        ml_result: dict | None = None
    ) -> list:

        recommendations = []

        for issue in quality_issues:
            issue_name = issue.get("issue", "").lower()

            template = cls.ISSUE_RECOMMENDATIONS.get(issue_name)

            if not template:
                continue

            recommendations.append({
                **template,
                "column_name": issue.get("column_name"),
                "affected_records": issue.get("count", 0)
            })

        if ml_result and ml_result.get("status") != "skipped":
            anomaly_count = ml_result.get("anomaly_count", 0)

            if anomaly_count > 0:
                recommendations.append({
                    "action": "anomaly_investigation",
                    "priority": "high",
                    "description": "Unusual records were detected by the anomaly model.",
                    "suggestions": [
                        "Review the flagged records and their feature explanations.",
                        "Compare unusual values with source records.",
                        "Confirm whether anomalies are errors or legitimate exceptions."
                    ],
                    "column_name": None,
                    "affected_records": anomaly_count
                })

        return recommendations
