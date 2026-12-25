
import pandas as pd
import pytest

from app.services.cleaning_service import CleaningService


def test_convert_to_integer():
    df = pd.DataFrame({"age": ["25", "30", "40"]})

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "convert_dtype",
            "column": "age",
            "target_dtype": "integer"
        }]
    )

    assert str(result["cleaned_dataframe"]["age"].dtype) == "Int64"
    assert result["cleaned_dataframe"]["age"].tolist() == [25, 30, 40]


def test_convert_to_float():
    df = pd.DataFrame({"spend": ["125.50", "200.75"]})

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "convert_dtype",
            "column": "spend",
            "target_dtype": "float"
        }]
    )

    assert result["cleaned_dataframe"]["spend"].dtype == "float64"


def test_convert_to_string():
    df = pd.DataFrame({"customer_id": [1001, 1002]})

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "convert_dtype",
            "column": "customer_id",
            "target_dtype": "string"
        }]
    )

    assert str(result["cleaned_dataframe"]["customer_id"].dtype) == "string"


def test_convert_to_datetime():
    df = pd.DataFrame({
        "signup_date": ["2026-11-01", "2026-11-02"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "convert_dtype",
            "column": "signup_date",
            "target_dtype": "datetime"
        }]
    )

    assert pd.api.types.is_datetime64_any_dtype(
        result["cleaned_dataframe"]["signup_date"]
    )


def test_invalid_integer_conversion():
    df = pd.DataFrame({"age": ["25", "unknown"]})

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "convert_dtype",
                "column": "age",
                "target_dtype": "integer"
            }]
        )


def test_integer_conversion_rejects_decimal():
    df = pd.DataFrame({"age": ["25.5", "30"]})

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "convert_dtype",
                "column": "age",
                "target_dtype": "integer"
            }]
        )
