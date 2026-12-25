
import pandas as pd

from app.services.cleaning_validation_service import (
    CleaningValidationService
)


def test_validation_detects_resolved_missing_values():

    original_df = pd.DataFrame({
        "name": ["John", "Alice", None],
        "age": [25, None, 35]
    })

    cleaned_df = pd.DataFrame({
        "name": ["John", "Alice", "Bob"],
        "age": [25, 30, 35]
    })

    result = CleaningValidationService.validate_cleaning(
        original_df,
        cleaned_df
    )

    assert result["total_issue_instances_before"] > 0
    assert result["total_issue_instances_after"] == 0
    assert result["quality_improvement_percentage"] == 100


def test_validation_detects_remaining_issues():

    original_df = pd.DataFrame({
        "name": ["John", None, "Alice"]
    })

    cleaned_df = pd.DataFrame({
        "name": ["John", None, "Alice"]
    })

    result = CleaningValidationService.validate_cleaning(
        original_df,
        cleaned_df
    )

    assert result["total_issue_instances_before"] == 1
    assert result["total_issue_instances_after"] == 1
    assert len(result["remaining_issues"]) > 0


def test_validation_detects_introduced_issues():

    original_df = pd.DataFrame({
        "name": ["John", "Alice", "Bob"]
    })

    cleaned_df = pd.DataFrame({
        "name": ["John", None, "Bob"]
    })

    result = CleaningValidationService.validate_cleaning(
        original_df,
        cleaned_df
    )

    assert result["total_issue_instances_before"] == 0
    assert result["total_issue_instances_after"] > 0
    assert len(result["introduced_issues"]) > 0


def test_validation_handles_no_quality_issues():

    df = pd.DataFrame({
        "name": ["John", "Alice", "Bob"],
        "age": [25, 30, 35]
    })

    result = CleaningValidationService.validate_cleaning(
        df,
        df.copy()
    )

    assert result["total_issue_instances_before"] == 0
    assert result["total_issue_instances_after"] == 0
    assert result["quality_improvement_percentage"] == 0
