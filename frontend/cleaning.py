"""Explicit, reviewable cleaning operations for the analyzed dataset."""

import numpy as np
import pandas as pd


def apply_cleaning_actions(
    dataset: pd.DataFrame,
    *,
    trim_columns: list[str] | None = None,
    replace_non_finite_columns: list[str] | None = None,
    remove_empty_rows: bool = False,
    remove_empty_columns: bool = False,
    remove_duplicate_rows: bool = False,
    missing_actions: dict[str, str] | None = None,
    missing_fill_values: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply only the selected actions and report their effects."""
    trim_columns = trim_columns or []
    replace_non_finite_columns = replace_non_finite_columns or []
    missing_actions = missing_actions or {}
    missing_fill_values = missing_fill_values or {}
    selected_columns = (
        trim_columns
        + replace_non_finite_columns
        + list(missing_actions)
    )
    unknown_columns = set(selected_columns).difference(dataset.columns)
    if unknown_columns:
        raise ValueError(
            "Cleaning actions refer to unknown columns: "
            + ", ".join(sorted(unknown_columns))
        )

    cleaned = dataset.copy()
    counts = {
        "trimmed_values": 0,
        "replaced_non_finite_values": 0,
        "removed_empty_rows": 0,
        "removed_empty_columns": 0,
        "removed_duplicate_rows": 0,
        "removed_missing_rows": 0,
        "filled_missing_values": 0,
    }

    for column in trim_columns:
        values = cleaned[column]
        string_mask = values.map(lambda value: isinstance(value, str))
        trimmed = values.map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
        counts["trimmed_values"] += int(
            (string_mask & values.ne(trimmed)).sum()
        )
        cleaned[column] = trimmed

    for column in replace_non_finite_columns:
        numeric = pd.to_numeric(cleaned[column], errors="coerce")
        non_finite = numeric.notna() & ~np.isfinite(numeric)
        counts["replaced_non_finite_values"] += int(non_finite.sum())
        cleaned.loc[non_finite, column] = np.nan

    if remove_empty_columns:
        empty_columns = cleaned.isna().all(axis=0)
        counts["removed_empty_columns"] = int(empty_columns.sum())
        cleaned = cleaned.loc[:, ~empty_columns]
    if remove_empty_rows:
        empty_rows = cleaned.isna().all(axis=1)
        counts["removed_empty_rows"] = int(empty_rows.sum())
        cleaned = cleaned.loc[~empty_rows]
    for column, action in missing_actions.items():
        if action == "Keep":
            continue
        if action == "Drop rows":
            missing_rows = cleaned[column].isna()
            counts["removed_missing_rows"] += int(missing_rows.sum())
            cleaned = cleaned.loc[~missing_rows]
            continue
        if action != "Fill":
            raise ValueError(f"Unsupported missing-value action for {column}.")
        if column not in missing_fill_values or not missing_fill_values[column].strip():
            raise ValueError(f"Enter a fill value for {column}.")

        fill_value = missing_fill_values[column]
        if pd.api.types.is_numeric_dtype(cleaned[column].dtype):
            try:
                fill_value = pd.to_numeric(fill_value, errors="raise")
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"The fill value for {column} must be numeric."
                ) from error
            if not np.isfinite(fill_value):
                raise ValueError(f"The fill value for {column} must be finite.")
        missing_count = int(cleaned[column].isna().sum())
        cleaned[column] = cleaned[column].fillna(fill_value)
        counts["filled_missing_values"] += missing_count

    if remove_duplicate_rows:
        duplicates = cleaned.duplicated(keep="first")
        counts["removed_duplicate_rows"] = int(duplicates.sum())
        cleaned = cleaned.loc[~duplicates]

    if cleaned.shape[1] == 0:
        raise ValueError("The cleaning choices would remove every column.")
    return cleaned.reset_index(drop=True), counts
