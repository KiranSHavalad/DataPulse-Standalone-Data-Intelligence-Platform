
import pandas as pd
import pytest

from app.services.cleaning_service import CleaningService


def test_trim_whitespace():
    df = pd.DataFrame({
        "customer": ["  Rahul  ", "Priya ", " Amit"],
        "city": [" Bengaluru ", " Mysuru  ", "Hubballi "]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "trim_whitespace",
                "column": "customer"
            }
        ]
    )

    cleaned_df = result["cleaned_dataframe"]

    assert cleaned_df["customer"].tolist() == [
        "Rahul",
        "Priya",
        "Amit"
    ]

    assert cleaned_df["city"].tolist() == [
        " Bengaluru ",
        " Mysuru  ",
        "Hubballi "
    ]

    assert result["changes"][0]["values_trimmed"] == 3


def test_trim_whitespace_preserves_missing_values():
    df = pd.DataFrame({
        "customer": [" Rahul ", None, " Priya "]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "trim_whitespace",
                "column": "customer"
            }
        ]
    )

    cleaned_df = result["cleaned_dataframe"]

    assert cleaned_df["customer"].iloc[0] == "Rahul"
    assert pd.isna(cleaned_df["customer"].iloc[1])
    assert cleaned_df["customer"].iloc[2] == "Priya"


def test_trim_whitespace_rejects_numeric_column():
    df = pd.DataFrame({
        "age": [25, 30, 35]
    })

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [
                {
                    "action": "trim_whitespace",
                    "column": "age"
                }
            ]
        )
