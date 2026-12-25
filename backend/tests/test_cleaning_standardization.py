
import pandas as pd
import pytest

from app.services.cleaning_service import CleaningService


def test_standardize_lowercase():
    df = pd.DataFrame({
        "city": ["BENGALURU", "Mumbai", "PUNE"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "standardize_text",
            "column": "city",
            "mode": "lowercase"
        }]
    )

    assert result["cleaned_dataframe"]["city"].tolist() == [
        "bengaluru", "mumbai", "pune"
    ]


def test_standardize_uppercase():
    df = pd.DataFrame({
        "city": ["Bengaluru", "Mumbai"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "standardize_text",
            "column": "city",
            "mode": "uppercase"
        }]
    )

    assert result["cleaned_dataframe"]["city"].tolist() == [
        "BENGALURU", "MUMBAI"
    ]


def test_standardize_title_case():
    df = pd.DataFrame({
        "city": ["bengaluru", "MUMBAI"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "standardize_text",
            "column": "city",
            "mode": "title_case"
        }]
    )

    assert result["cleaned_dataframe"]["city"].tolist() == [
        "Bengaluru", "Mumbai"
    ]


def test_standardize_preserves_missing_values():
    df = pd.DataFrame({
        "city": ["BENGALURU", None, "MUMBAI"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "standardize_text",
            "column": "city",
            "mode": "lowercase"
        }]
    )

    cleaned = result["cleaned_dataframe"]["city"]

    assert cleaned.iloc[0] == "bengaluru"
    assert pd.isna(cleaned.iloc[1])
    assert cleaned.iloc[2] == "mumbai"


def test_standardize_rejects_invalid_mode():
    df = pd.DataFrame({
        "city": ["Bengaluru"]
    })

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "standardize_text",
                "column": "city",
                "mode": "invalid"
            }]
        )
