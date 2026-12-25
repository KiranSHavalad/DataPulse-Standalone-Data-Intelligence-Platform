
from app.services.recommendation_service import RecommendationService


def test_quality_recommendations():

    quality_issues = [
        {
            "column_name": "email",
            "issue": "Invalid email addresses",
            "count": 2,
            "severity": "high"
        },
        {
            "column_name": "age",
            "issue": "Missing values",
            "count": 3,
            "severity": "medium"
        }
    ]

    result = RecommendationService.generate_recommendations(
        quality_issues
    )

    assert len(result) == 2
    assert result[0]["action"] == "email_validation"
    assert result[0]["column_name"] == "email"
    assert result[0]["affected_records"] == 2

    assert result[1]["action"] == "missing_value_handling"


def test_anomaly_recommendation():

    ml_result = {
        "status": "completed",
        "anomaly_count": 4
    }

    result = RecommendationService.generate_recommendations(
        [],
        ml_result
    )

    assert len(result) == 1
    assert result[0]["action"] == "anomaly_investigation"
    assert result[0]["affected_records"] == 4


def test_no_recommendations_for_clean_dataset():

    result = RecommendationService.generate_recommendations(
        [],
        None
    )

    assert result == []
