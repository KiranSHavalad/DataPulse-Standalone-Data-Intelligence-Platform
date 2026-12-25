
import pandas as pd

from app.services.cleaning_service import CleaningService


def sample_dataframe():
    return pd.DataFrame({
        "city": [" Bengaluru ", "MUMBAI", "Pune", "Pune"],
        "age": [25, None, 35, 35],
        "spend": [100, 200, 300, 300]
    })


def test_multiple_cleaning_operations():
    df = sample_dataframe()

    operations = [
        {
            "action": "trim_whitespace",
            "column": "city"
        },
        {
            "action": "standardize_text",
            "column": "city",
            "mode": "lowercase"
        },
        {
            "action": "fill_missing_median",
            "column": "age"
        },
        {
            "action": "remove_duplicates"
        }
    ]

    result = CleaningService.preview_cleaning(df, operations)

    cleaned = result["cleaned_dataframe"]

    assert result["original_rows"] == 4
    assert result["cleaned_rows"] == 3
    assert cleaned["city"].iloc[0] == "bengaluru"
    assert cleaned["age"].isna().sum() == 0
    assert result["rows_removed"] == 1


def test_pipeline_preserves_operation_order():
    df = pd.DataFrame({
        "city": [" BENGALURU ", " MUMBAI "]
    })

    operations = [
        {
            "action": "trim_whitespace",
            "column": "city"
        },
        {
            "action": "standardize_text",
            "column": "city",
            "mode": "lowercase"
        }
    ]

    result = CleaningService.preview_cleaning(df, operations)

    assert result["cleaned_dataframe"]["city"].tolist() == [
        "bengaluru",
        "mumbai"
    ]


def test_pipeline_does_not_modify_original_dataframe():
    df = sample_dataframe()
    original_df = df.copy(deep=True)

    operations = [
        {
            "action": "trim_whitespace",
            "column": "city"
        },
        {
            "action": "standardize_text",
            "column": "city",
            "mode": "uppercase"
        }
    ]

    CleaningService.preview_cleaning(df, operations)

    pd.testing.assert_frame_equal(df, original_df)


def test_pipeline_stops_on_invalid_operation():
    df = sample_dataframe()

    operations = [
        {
            "action": "trim_whitespace",
            "column": "city"
        },
        {
            "action": "invalid_operation",
            "column": "city"
        }
    ]

    import pytest

    with pytest.raises(ValueError):
        CleaningService.preview_cleaning(df, operations)
