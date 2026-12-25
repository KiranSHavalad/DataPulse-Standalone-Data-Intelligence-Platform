
from app.services.risk_scoring_service import RiskScoringService


def test_risk_scoring_with_quality_and_anomalies():
    quality_issues = [
        {"severity": "high"},
        {"severity": "medium"},
        {"severity": "low"},
    ]

    ml_result = {
        "status": "completed",
        "anomaly_percentage": 10.0,
    }

    result = RiskScoringService.calculate_risk(
        quality_issues,
        ml_result
    )

    assert result["quality_risk_score"] == 22
    assert result["anomaly_risk_score"] == 20
    assert result["risk_score"] == 42
    assert result["risk_level"] == "medium"


def test_risk_scoring_without_ml_result():
    quality_issues = [
        {"severity": "critical"},
    ]

    result = RiskScoringService.calculate_risk(
        quality_issues,
        None
    )

    assert result["risk_score"] == 20
    assert result["risk_level"] == "low"


def test_risk_scoring_with_skipped_ml():
    result = RiskScoringService.calculate_risk(
        [],
        {"status": "skipped", "reason": "Insufficient features"}
    )

    assert result["risk_score"] == 0
    assert result["risk_level"] == "low"
    assert result["anomaly_risk_score"] == 0
