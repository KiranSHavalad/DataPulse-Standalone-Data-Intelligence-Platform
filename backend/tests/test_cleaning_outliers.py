
import pandas as pd
import pytest

from app.services.cleaning_service import CleaningService


def sample_dataframe():
    return pd.DataFrame({
        "spend": [
            100, 110, 120, 130, 140,
            150, 160, 170, 180, 10000
        ]
    })


def test_detect_and_remove_outliers():
    result = CleaningService.preview_cleaning(
        sample_dataframe(),
        [{
            "action": "handle_outliers",
            "column": "spend",
            "outlier_method": "remove"
        }]
    )

    assert result["rows_removed"] == 1
    assert result["cleaned_rows"] == 9
    assert result["changes"][0]["outliers_detected"] == 1


def test_cap_outliers():
    result = CleaningService.preview_cleaning(
        sample_dataframe(),
        [{
            "action": "handle_outliers",
            "column": "spend",
            "outlier_method": "cap"
        }]
    )

    cleaned = result["cleaned_dataframe"]

    assert cleaned["spend"].max() < 10000
    assert result["cleaned_rows"] == 10


def test_replace_outliers_with_median():
    result = CleaningService.preview_cleaning(
        sample_dataframe(),
        [{
            "action": "handle_outliers",
            "column": "spend",
            "outlier_method": "median"
        }]
    )

    cleaned = result["cleaned_dataframe"]

    assert cleaned["spend"].max() < 10000
    assert result["cleaned_rows"] == 10


def test_reject_non_numeric_column():
    df = pd.DataFrame({
        "city": ["Bengaluru", "Mumbai", "Pune"]
    })

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "handle_outliers",
                "column": "city",
                "outlier_method": "remove"
            }]
        )


def test_reject_invalid_outlier_method():
    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            sample_dataframe(),
            [{
                "action": "handle_outliers",
                "column": "spend",
                "outlier_method": "invalid"
            }]
        )
