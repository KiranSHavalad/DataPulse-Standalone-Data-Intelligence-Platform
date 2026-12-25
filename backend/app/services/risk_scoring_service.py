
class RiskScoringService:

    SEVERITY_WEIGHTS = {
        "critical": 20,
        "high": 12,
        "medium": 7,
        "low": 3,
    }

    @staticmethod
    def calculate_risk(quality_issues: list, ml_result: dict | None):
        quality_score = 0

        for issue in quality_issues:
            severity = str(issue.get("severity", "low")).lower()
            quality_score += RiskScoringService.SEVERITY_WEIGHTS.get(
                severity, 3
            )

        quality_score = min(70, quality_score)

        anomaly_score = 0
        anomaly_percentage = 0.0

        if ml_result and ml_result.get("status") != "skipped":
            anomaly_percentage = float(
                ml_result.get("anomaly_percentage", 0)
            )

            # Anomaly signals contribute at most 30 points.
            anomaly_score = min(30, anomaly_percentage * 2)

        total_score = min(100, round(quality_score + anomaly_score, 2))

        if total_score >= 75:
            risk_level = "critical"
        elif total_score >= 50:
            risk_level = "high"
        elif total_score >= 25:
            risk_level = "medium"
        else:
            risk_level = "low"

        return {
            "risk_score": total_score,
            "risk_level": risk_level,
            "quality_risk_score": quality_score,
            "anomaly_risk_score": round(anomaly_score, 2),
            "anomaly_percentage": round(anomaly_percentage, 2),
            "recommendation": RiskScoringService._recommendation(
                risk_level
            ),
        }

    @staticmethod
    def _recommendation(risk_level: str):
        recommendations = {
            "critical": "Do not use this dataset for business decisions until critical issues are reviewed.",
            "high": "Investigate data-quality failures and unusual records before using this dataset.",
            "medium": "Review the reported issues and validate the dataset before important analysis.",
            "low": "The dataset appears relatively healthy, but routine validation is still recommended.",
        }

        return recommendations[risk_level]
