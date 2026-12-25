
import pandas as pd

from app.services.cleaning_service import CleaningService


def test_fill_missing_median():

    df = pd.DataFrame({
        "age": [20, 30, None, 40],
        "city": ["Delhi", "Mumbai", "Pune", "Delhi"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "fill_missing_median",
                "column": "age"
            }
        ]
    )

    cleaned = result["cleaned_dataframe"]

    assert cleaned["age"].isna().sum() == 0
    assert cleaned.loc[2, "age"] == 30
    assert result["original_rows"] == 4
    assert result["cleaned_rows"] == 4

    # Original data must remain unchanged.
    assert df["age"].isna().sum() == 1


def test_fill_missing_mode():

    df = pd.DataFrame({
        "city": ["Delhi", "Mumbai", None, "Delhi"]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "fill_missing_mode",
                "column": "city"
            }
        ]
    )

    assert result["cleaned_dataframe"]["city"].isna().sum() == 0
    assert result["cleaned_dataframe"].loc[2, "city"] == "Delhi"


def test_drop_missing():

    df = pd.DataFrame({
        "name": ["A", "B", "C"],
        "age": [20, None, 30]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "drop_missing",
                "column": "age"
            }
        ]
    )

    assert result["original_rows"] == 3
    assert result["cleaned_rows"] == 2
    assert result["rows_removed"] == 1


def test_remove_duplicates():

    df = pd.DataFrame({
        "customer": ["A", "B", "A"],
        "amount": [100, 200, 100]
    })

    result = CleaningService.preview_cleaning(
        df,
        [
            {
                "action": "remove_duplicates",
                "column": "customer"
            }
        ]
    )

    assert result["cleaned_rows"] == 2
    assert result["rows_removed"] == 1


def test_reject_invalid_column():

    df = pd.DataFrame({
        "age": [20, 30]
    })

    try:
        CleaningService.preview_cleaning(
            df,
            [
                {
                    "action": "fill_missing_median",
                    "column": "salary"
                }
            ]
        )
        assert False, "Expected ValueError"

    except ValueError as exc:
        assert "does not exist" in str(exc)
