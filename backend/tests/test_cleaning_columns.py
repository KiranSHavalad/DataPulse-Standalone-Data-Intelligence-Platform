
import pandas as pd
import pytest

from app.services.cleaning_service import CleaningService


def test_drop_single_column():
    df = pd.DataFrame({
        "customer_id": [1001, 1002],
        "name": ["Rahul", "Priya"],
        "age": [25, 30]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "drop_columns",
            "column": "customer_id"
        }]
    )

    assert list(result["cleaned_dataframe"].columns) == [
        "name", "age"
    ]


def test_drop_multiple_columns():
    df = pd.DataFrame({
        "customer_id": [1001, 1002],
        "name": ["Rahul", "Priya"],
        "email": ["a@test.com", "b@test.com"],
        "age": [25, 30]
    })

    result = CleaningService.preview_cleaning(
        df,
        [{
            "action": "drop_columns",
            "column": "customer_id, email"
        }]
    )

    assert list(result["cleaned_dataframe"].columns) == [
        "name", "age"
    ]


def test_drop_nonexistent_column():
    df = pd.DataFrame({
        "name": ["Rahul"],
        "age": [25]
    })

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "drop_columns",
                "column": "unknown"
            }]
        )


def test_cannot_drop_all_columns():
    df = pd.DataFrame({
        "name": ["Rahul"],
        "age": [25]
    })

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(
            df,
            [{
                "action": "drop_columns",
                "column": "name, age"
            }]
        )
