
import pandas as pd


class CleaningService:

    @staticmethod
    def preview_cleaning(
        df: pd.DataFrame,
        operations: list[dict]
    ) -> dict:

        cleaned_df = df.copy(deep=True)
        changes = []

        for operation in operations:
            action = operation.get("action")
            column = operation.get("column")

            if action == "remove_duplicates":
                before_rows = len(cleaned_df)

                cleaned_df = cleaned_df.drop_duplicates()

                changes.append({
                    "action": action,
                    "column": None,
                    "rows_removed": before_rows - len(cleaned_df),
                    "rows_remaining": len(cleaned_df)
                })

                continue
            
            if action == "drop_columns":
    
                if not column:
                    raise ValueError(
                        "Column name is required for drop_columns."
                    )

                columns_to_drop = [
                    item.strip()
                    for item in column.split(",")
                    if item.strip()
                ]

                if not columns_to_drop:
                    raise ValueError(
                        "At least one column must be specified."
                    )

                missing_columns = [
                    item for item in columns_to_drop
                    if item not in cleaned_df.columns
                ]

                if missing_columns:
                    raise ValueError(
                        f"Columns do not exist: {missing_columns}"
                    )

                if len(columns_to_drop) == len(cleaned_df.columns):
                    raise ValueError(
                        "Cannot remove all columns from the dataset."
                    )

                cleaned_df = cleaned_df.drop(
                    columns=columns_to_drop
                )

                changes.append({
                    "action": action,
                    "columns_removed": columns_to_drop,
                    "columns_remaining": len(cleaned_df.columns)
                })

                continue

            if not column:
                raise ValueError(
                    f"Valid column required for action '{action}'."
                )

            if column not in cleaned_df.columns:
                raise ValueError(
                    f"Column '{column}' does not exist."
                )

            before_missing = int(
                cleaned_df[column].isna().sum()
            )

            if action == "fill_missing_median":

                if not pd.api.types.is_numeric_dtype(
                    cleaned_df[column]
                ):
                    raise ValueError(
                        f"Column '{column}' must be numeric."
                    )

                fill_value = cleaned_df[column].median()

                if pd.isna(fill_value):
                    raise ValueError(
                        f"Cannot calculate median for '{column}'."
                    )

                cleaned_df[column] = cleaned_df[column].fillna(
                    fill_value
                )

            elif action == "fill_missing_mode":

                modes = cleaned_df[column].mode(dropna=True)

                if modes.empty:
                    raise ValueError(
                        f"Cannot calculate mode for '{column}'."
                    )

                cleaned_df[column] = cleaned_df[column].fillna(
                    modes.iloc[0]
                )

            elif action == "drop_missing":

                before_rows = len(cleaned_df)

                cleaned_df = cleaned_df.dropna(
                    subset=[column]
                )
            
            elif action == "trim_whitespace":

                if not (
                    pd.api.types.is_string_dtype(cleaned_df[column])
                    or cleaned_df[column].dtype == object
                ):
                    raise ValueError(
                        f"Column '{column}' must contain text values."
                    )

                before_values = cleaned_df[column].copy()

                cleaned_df[column] = cleaned_df[column].apply(
                    lambda value: value.strip()
                    if isinstance(value, str)
                    else value
                )

                changed_values = int(
                    (
                        before_values.fillna("").astype(str)
                        != cleaned_df[column].fillna("").astype(str)
                    ).sum()
                )

                changes.append({
                    "action": action,
                    "column": column,
                    "values_trimmed": changed_values,
                    "rows_remaining": len(cleaned_df)
                })

                continue
            
            elif action == "standardize_text":

                if not (
                    pd.api.types.is_string_dtype(cleaned_df[column])
                    or cleaned_df[column].dtype == object
                ):
                    raise ValueError(
                        f"Column '{column}' must contain text values."
                    )

                mode = operation.get("mode")

                if mode not in [
                    "lowercase",
                    "uppercase",
                    "title_case"
                ]:
                    raise ValueError(
                        "A valid standardization mode is required."
                    )

                before_values = cleaned_df[column].copy()

                text_values = cleaned_df[column].astype("string")

                if mode == "lowercase":
                    cleaned_df[column] = text_values.str.lower()

                elif mode == "uppercase":
                    cleaned_df[column] = text_values.str.upper()

                elif mode == "title_case":
                    cleaned_df[column] = text_values.str.title()

                changed_values = int(
                    (
                        before_values.fillna("").astype(str)
                        != cleaned_df[column].fillna("").astype(str)
                    ).sum()
                )

                changes.append({
                    "action": action,
                    "column": column,
                    "mode": mode,
                    "values_changed": changed_values,
                    "rows_remaining": len(cleaned_df)
                })

                continue
            
            elif action == "convert_dtype":

                target_dtype = operation.get("target_dtype")

                if target_dtype not in [
                    "integer",
                    "float",
                    "string",
                    "datetime"
                ]:
                    raise ValueError(
                        "A valid target_dtype is required."
                    )

                before_values = cleaned_df[column].copy()

                try:
                    if target_dtype == "integer":
                        numeric = pd.to_numeric(
                            cleaned_df[column],
                            errors="raise"
                        )

                        if numeric.dropna().mod(1).ne(0).any():
                            raise ValueError(
                                "Cannot convert decimal values to integer."
                            )

                        cleaned_df[column] = numeric.astype("Int64")

                    elif target_dtype == "float":
                        cleaned_df[column] = pd.to_numeric(
                            cleaned_df[column],
                            errors="raise"
                        ).astype("float64")

                    elif target_dtype == "string":
                        cleaned_df[column] = cleaned_df[column].astype(
                            "string"
                        )

                    elif target_dtype == "datetime":
                        cleaned_df[column] = pd.to_datetime(
                            cleaned_df[column],
                            errors="raise"
                        )

                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(
                        f"Cannot convert column '{column}' "
                        f"to {target_dtype}: {exc}"
                    ) from exc

                changes.append({
                    "action": action,
                    "column": column,
                    "target_dtype": target_dtype,
                    "result_dtype": str(cleaned_df[column].dtype),
                    "rows_remaining": len(cleaned_df)
                })

                continue
            
            elif action == "handle_outliers":

                if not pd.api.types.is_numeric_dtype(
                    cleaned_df[column]
                ):
                    raise ValueError(
                        f"Column '{column}' must be numeric."
                    )

                method = operation.get("outlier_method")

                if method not in ["remove", "cap", "median"]:
                    raise ValueError(
                        "A valid outlier_method is required."
                    )

                q1 = cleaned_df[column].quantile(0.25)
                q3 = cleaned_df[column].quantile(0.75)
                iqr = q3 - q1

                if pd.isna(iqr) or iqr <= 0:
                    raise ValueError(
                        f"Cannot calculate IQR for '{column}'."
                    )

                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outlier_mask = (
                    (cleaned_df[column] < lower_bound)
                    | (cleaned_df[column] > upper_bound)
                ).fillna(False)

                outlier_count = int(outlier_mask.sum())

                if method == "remove":
                    cleaned_df = cleaned_df.loc[
                        ~outlier_mask
                    ].copy()

                elif method == "cap":
                    cleaned_df[column] = cleaned_df[column].clip(
                        lower=lower_bound,
                        upper=upper_bound
                    )

                elif method == "median":
                    median_value = cleaned_df[column].median()

                    cleaned_df.loc[
                        outlier_mask, column
                    ] = median_value

                changes.append({
                    "action": action,
                    "column": column,
                    "method": method,
                    "outliers_detected": outlier_count,
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                    "rows_remaining": len(cleaned_df)
                })

                continue
            
            else:
                raise ValueError(
                    f"Unsupported cleaning action: {action}"
                )

            after_missing = int(
                cleaned_df[column].isna().sum()
            )

            changes.append({
                "action": action,
                "column": column,
                "missing_before": before_missing,
                "missing_after": after_missing,
                "rows_remaining": len(cleaned_df)
            })

        return {
            "original_rows": len(df),
            "cleaned_rows": len(cleaned_df),
            "rows_removed": len(df) - len(cleaned_df),
            "original_columns": len(df.columns),
            "cleaned_columns": len(cleaned_df.columns),
            "changes": changes,
            "preview": cleaned_df.head(10).to_dict(
                orient="records"
            ),
            "cleaned_dataframe": cleaned_df
        }
