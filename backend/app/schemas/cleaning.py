
from pydantic import BaseModel, Field
from typing import Literal


class CleaningOperation(BaseModel):
    action: Literal[
        "fill_missing_median",
        "fill_missing_mode",
        "drop_missing",
        "remove_duplicates",
        "trim_whitespace",
        "standardize_text",
        "drop_columns",
        "convert_dtype",
        "handle_outliers"
    ]
    column: str | None = None
    mode: Literal[
        "lowercase",
        "uppercase",
        "title_case"
    ] | None = None
    target_dtype: Literal[
        "integer",
        "float",
        "string",
        "datetime"
    ] | None = None
    outlier_method: Literal[
        "remove",
        "cap",
        "median"
    ] | None = None


class CleaningPreviewRequest(BaseModel):
    operations: list[CleaningOperation] = Field(min_length=1)


class CleaningPreviewResponse(BaseModel):
    original_rows: int
    cleaned_rows: int
    rows_removed: int
    original_columns: int
    cleaned_columns: int
    changes: list[dict]
    preview: list[dict]
    validation: dict
