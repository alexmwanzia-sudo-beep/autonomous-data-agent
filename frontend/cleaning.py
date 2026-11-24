"""Explicit, reviewable cleaning operations for the analyzed dataset."""

import numpy as np
import pandas as pd
from difflib import SequenceMatcher


STAGE_1_ACTIONS = {
    "standardize_column_names",
    "trim_whitespace",
    "remove_empty_rows",
    "remove_empty_columns",
    "remove_repeated_headers",
    "remove_total_rows",
}


def build_baseline_report(dataset: pd.DataFrame) -> dict:
    """Return deterministic quality metrics for an untouched dataset snapshot."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("The baseline requires a pandas DataFrame.")
    cell_count = dataset.shape[0] * dataset.shape[1]
    return {
        "row_count": int(len(dataset)),
        "column_count": int(len(dataset.columns)),
        "missing_cells": int(dataset.isna().sum().sum()),
        "missing_percentage": (
            float(dataset.isna().sum().sum() / cell_count * 100)
            if cell_count
            else 0.0
        ),
        "duplicate_rows": int(dataset.duplicated().sum()),
        "data_types": [
            {
                "column": str(column),
                "position": position,
                "type": str(dtype),
            }
            for position, (column, dtype) in enumerate(
                zip(dataset.columns, dataset.dtypes)
            )
        ],
    }


def _standard_column_names(columns) -> list[str]:
    names = []
    used = set()
    for position, column in enumerate(columns, start=1):
        name = str(column).strip().lower()
        name = "".join(
            character if character.isalnum() else "_"
            for character in name
        )
        name = "_".join(part for part in name.split("_") if part) or f"column_{position}"
        candidate = name
        suffix = 2
        while candidate in used:
            candidate = f"{name}_{suffix}"
            suffix += 1
        names.append(candidate)
        used.add(candidate)
    return names


def detect_stage1_issues(dataset: pd.DataFrame) -> dict:
    """Detect reviewable structural issues without modifying the dataset."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Stage 1 checks require a pandas DataFrame.")
    standardized_names = _standard_column_names(dataset.columns)
    whitespace_cells = sum(
        int(
            dataset.iloc[:, position].map(
                lambda value: isinstance(value, str) and value != value.strip()
            ).sum()
        )
        for position in range(dataset.shape[1])
    )
    empty_rows = dataset.isna().all(axis=1)
    empty_columns = dataset.isna().all(axis=0)

    column_labels = [str(column).strip().casefold() for column in dataset.columns]
    repeated_header_rows = []
    total_rows = []
    for row_position, row in enumerate(dataset.itertuples(index=False, name=None)):
        values = [
            str(value).strip().casefold() if not pd.isna(value) else ""
            for value in row
        ]
        if values == column_labels and any(values):
            repeated_header_rows.append(row_position)
        first_value = values[0] if values else ""
        if first_value in {"total", "subtotal", "grand total"}:
            total_rows.append(row_position)

    return {
        "standardize_column_names": int(
            sum(left != right for left, right in zip(dataset.columns, standardized_names))
        ),
        "standardized_names": standardized_names,
        "trim_whitespace": whitespace_cells,
        "remove_empty_rows": int(empty_rows.sum()),
        "remove_empty_columns": int(empty_columns.sum()),
        "remove_repeated_headers": repeated_header_rows,
        "remove_total_rows": total_rows,
    }


def apply_stage1_actions(
    dataset: pd.DataFrame,
    approved_actions: set[str] | list[str] | tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply only approved Stage 1 actions to a separate dataset copy."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Stage 1 actions require a pandas DataFrame.")
    unknown_actions = set(approved_actions).difference(STAGE_1_ACTIONS)
    if unknown_actions:
        raise ValueError(
            "Unknown Stage 1 actions: " + ", ".join(sorted(unknown_actions))
        )

    issues = detect_stage1_issues(dataset)
    cleaned = dataset.copy(deep=True)
    counts = {action: 0 for action in STAGE_1_ACTIONS}

    if "standardize_column_names" in approved_actions:
        counts["standardize_column_names"] = issues["standardize_column_names"]
        cleaned.columns = issues["standardized_names"]
    if "trim_whitespace" in approved_actions:
        for position in range(cleaned.shape[1]):
            values = cleaned.iloc[:, position]
            string_mask = values.map(lambda value: isinstance(value, str))
            trimmed = values.map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
            counts["trim_whitespace"] += int(
                (string_mask & values.ne(trimmed)).sum()
            )
            cleaned.iloc[:, position] = trimmed

    rows_to_remove = set()
    if "remove_empty_rows" in approved_actions:
        empty_positions = np.flatnonzero(cleaned.isna().all(axis=1).to_numpy())
        rows_to_remove.update(empty_positions)
        counts["remove_empty_rows"] = len(empty_positions)
    if "remove_repeated_headers" in approved_actions:
        repeated_indices = issues["remove_repeated_headers"]
        rows_to_remove.update(repeated_indices)
        counts["remove_repeated_headers"] = len(repeated_indices)
    if "remove_total_rows" in approved_actions:
        total_indices = issues["remove_total_rows"]
        rows_to_remove.update(total_indices)
        counts["remove_total_rows"] = len(total_indices)
    if rows_to_remove:
        keep_mask = np.ones(len(cleaned), dtype=bool)
        keep_mask[list(rows_to_remove)] = False
        cleaned = cleaned.iloc[keep_mask]

    if "remove_empty_columns" in approved_actions:
        empty_mask = cleaned.isna().all(axis=0)
        counts["remove_empty_columns"] = int(empty_mask.sum())
        cleaned = cleaned.loc[:, ~empty_mask]
    if cleaned.shape[1] == 0:
        raise ValueError("The cleaning choices would remove every column.")
    return cleaned.reset_index(drop=True), counts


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


def _require_column(dataset: pd.DataFrame, column: str) -> None:
    if column not in dataset.columns:
        raise ValueError(f"Unknown column: {column}")


def _unused_column_name(columns, base: str) -> str:
    candidate = base
    suffix = 2
    while candidate in columns:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _numeric_text(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip()
    text = text.str.replace(
        r"(?i)\b(?:KES|KSH|USD|EUR|GBP)\b", "", regex=True
    )
    return text.str.replace(r"[$€£¥,\s]", "", regex=True)


def apply_reviewed_action(
    dataset: pd.DataFrame,
    action: str,
    parameters: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Apply one reviewed stage action and return deterministic impact details."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Cleaning actions require a pandas DataFrame.")
    parameters = parameters or {}
    cleaned = dataset.copy(deep=True)
    result = {
        "rows_affected": 0,
        "cells_affected": 0,
        "failed_values": [],
        "details": {},
    }

    if action == "normalize_column_names":
        names = _standard_column_names(cleaned.columns)
        result["cells_affected"] = sum(
            old != new for old, new in zip(cleaned.columns, names)
        )
        cleaned.columns = names
    elif action == "trim_whitespace":
        for position in range(cleaned.shape[1]):
            values = cleaned.iloc[:, position]
            mask = values.map(
                lambda value: isinstance(value, str) and value != value.strip()
            )
            result["cells_affected"] += int(mask.sum())
            cleaned.iloc[:, position] = values.map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
    elif action == "drop_empty_rows":
        mask = cleaned.isna().all(axis=1)
        result["rows_affected"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]
    elif action == "drop_empty_columns":
        mask = cleaned.isna().all(axis=0)
        result["cells_affected"] = int(mask.sum())
        cleaned = cleaned.loc[:, ~mask]
    elif action in {"remove_repeated_headers", "remove_total_rows"}:
        issues = detect_stage1_issues(cleaned)
        positions = (
            issues["remove_repeated_headers"]
            if action == "remove_repeated_headers"
            else issues["remove_total_rows"]
        )
        result["rows_affected"] = len(positions)
        keep = np.ones(len(cleaned), dtype=bool)
        keep[positions] = False
        cleaned = cleaned.iloc[keep]
    elif action == "convert_numeric":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        original = cleaned[column]
        numeric_text = _numeric_text(original)
        converted = pd.to_numeric(numeric_text, errors="coerce")
        failed = original.notna() & converted.isna()
        result["failed_values"] = original[failed].astype(str).drop_duplicates().tolist()
        policy = parameters.get("invalid_policy", "preserve")
        if policy == "missing":
            result["cells_affected"] = int((original.notna() & converted.isna()).sum())
            cleaned[column] = converted
        elif policy == "preserve":
            if failed.any():
                converted = converted.astype(object)
                converted.loc[failed] = original.loc[failed]
            cleaned[column] = converted
        else:
            raise ValueError("Invalid numeric-conversion failure policy.")
        result["cells_affected"] += int(
            (original.notna() & ~failed).sum()
        )
    elif action == "convert_date":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        original = cleaned[column]
        converted = pd.to_datetime(
            original,
            errors="coerce",
            dayfirst=bool(parameters.get("dayfirst", False)),
            format="mixed",
        )
        failed = original.notna() & converted.isna()
        result["failed_values"] = original[failed].astype(str).drop_duplicates().tolist()
        policy = parameters.get("invalid_policy", "preserve")
        if policy == "missing":
            result["cells_affected"] = int((original.notna() & converted.isna()).sum())
            cleaned[column] = converted
        elif policy == "preserve":
            if failed.any():
                converted = converted.astype(object)
                converted.loc[failed] = original.loc[failed]
            cleaned[column] = converted
        else:
            raise ValueError("Invalid date-conversion failure policy.")
        result["cells_affected"] += int((original.notna() & ~failed).sum())
    elif action == "convert_boolean":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        original = cleaned[column]
        normalized = original.astype("string").str.strip().str.casefold()
        mapping = {
            "yes": True, "y": True, "true": True, "1": True,
            "no": False, "n": False, "false": False, "0": False,
        }
        converted = normalized.map(mapping)
        failed = original.notna() & converted.isna()
        result["failed_values"] = original[failed].astype(str).drop_duplicates().tolist()
        policy = parameters.get("invalid_policy", "preserve")
        if policy == "missing":
            result["cells_affected"] = int((original.notna() & converted.isna()).sum())
            cleaned[column] = converted.astype("boolean")
        elif policy == "preserve":
            if failed.any():
                converted = converted.astype(object)
                converted.loc[failed] = original.loc[failed]
            else:
                converted = converted.astype("boolean")
            cleaned[column] = converted
        else:
            raise ValueError("Invalid boolean-conversion failure policy.")
        result["cells_affected"] += int((original.notna() & ~failed).sum())
    elif action == "normalize_categories":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        mode = parameters.get("mode", "trim")
        values = cleaned[column]
        strings = values.map(lambda value: isinstance(value, str))
        normalized = values.copy()
        if mode == "trim":
            normalized.loc[strings] = values.loc[strings].str.strip()
        elif mode == "lower":
            normalized.loc[strings] = values.loc[strings].str.strip().str.casefold()
        elif mode == "title":
            normalized.loc[strings] = values.loc[strings].str.strip().str.title()
        else:
            raise ValueError("Unsupported category-normalization mode.")
        result["cells_affected"] = int(
            (strings & values.ne(normalized)).sum()
        )
        cleaned[column] = normalized
    elif action == "convert_units":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        factors = parameters.get("factors")
        target_unit = parameters.get("target_unit")
        if not isinstance(factors, dict) or not target_unit:
            raise ValueError("Choose a target unit and a conversion factor for each unit.")
        values = cleaned[column].astype("string").str.extract(
            r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*([A-Za-z%]+)\s*$"
        )
        numbers = pd.to_numeric(values[0].str.replace(",", "", regex=False), errors="coerce")
        units = values[1].str.casefold()
        failed = cleaned[column].notna() & (numbers.isna() | units.isna())
        result["failed_values"] = (
            cleaned.loc[failed, column].astype(str).drop_duplicates().tolist()
        )
        normalized_factors = {
            str(unit).casefold(): float(factor)
            for unit, factor in factors.items()
        }
        unknown_units = set(units.dropna().unique()).difference(normalized_factors)
        if unknown_units:
            raise ValueError(
                "Enter a conversion factor for: " + ", ".join(sorted(unknown_units))
            )
        if any(factor <= 0 for factor in normalized_factors.values()):
            raise ValueError("Conversion factors must be greater than zero.")
        converted = numbers * units.map(normalized_factors)
        policy = parameters.get("invalid_policy", "preserve")
        if policy == "preserve":
            converted = converted.astype(object)
            converted.loc[failed] = cleaned.loc[failed, column]
        elif policy != "missing":
            raise ValueError("Invalid unit-conversion failure policy.")
        result["cells_affected"] = int((cleaned[column].notna() & ~failed).sum())
        if policy == "missing":
            result["cells_affected"] += int(failed.sum())
        cleaned[column] = converted
        result["details"]["target_unit"] = target_unit
    elif action == "map_category":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        source = parameters.get("source")
        target = parameters.get("target")
        if not isinstance(source, str) or not isinstance(target, str) or not target:
            raise ValueError("Choose a source and non-empty replacement category.")
        if not target.strip():
            raise ValueError("The replacement category cannot be only whitespace.")
        mask = cleaned[column].eq(source)
        result["cells_affected"] = int(mask.sum())
        cleaned.loc[mask, column] = target
    elif action == "drop_exact_duplicates":
        mask = cleaned.duplicated(keep="first")
        result["rows_affected"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]
    elif action == "drop_key_duplicates":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        keep = parameters.get("keep", "first")
        if keep not in {"first", "last"}:
            raise ValueError("Duplicate handling must keep first or last.")
        mask = cleaned.duplicated(subset=[column], keep=keep)
        result["rows_affected"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]
    elif action in {
        "fill_median", "fill_mean", "fill_mode", "fill_unknown",
        "fill_constant", "forward_fill", "interpolate",
    }:
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        original_missing = cleaned[column].isna()
        if action == "fill_median":
            value = pd.to_numeric(cleaned[column], errors="coerce").median()
            if pd.isna(value):
                raise ValueError(f"{column} has no numeric values to impute.")
        elif action == "fill_mean":
            value = pd.to_numeric(cleaned[column], errors="coerce").mean()
            if pd.isna(value):
                raise ValueError(f"{column} has no numeric values to impute.")
        elif action == "fill_mode":
            modes = cleaned[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"{column} has no observed value to use as its mode.")
            value = modes.iloc[0]
        elif action == "fill_unknown":
            value = "Unknown"
        elif action == "fill_constant":
            value = parameters.get("value")
            if value is None:
                raise ValueError("Enter a value to fill the missing cells.")
            if pd.api.types.is_numeric_dtype(cleaned[column].dtype):
                try:
                    value = pd.to_numeric(value, errors="raise")
                except (TypeError, ValueError) as error:
                    raise ValueError("The fill value must be numeric.") from error
        elif action == "forward_fill":
            cleaned[column] = cleaned[column].ffill()
            value = None
        else:
            if not pd.api.types.is_numeric_dtype(cleaned[column].dtype):
                raise ValueError("Interpolation requires a numeric column.")
            cleaned[column] = cleaned[column].interpolate()
            value = None
        if value is not None:
            cleaned[column] = cleaned[column].fillna(value)
        result["cells_affected"] = int(
            (original_missing & cleaned[column].notna()).sum()
        )
        if parameters.get("add_missing_flag") and result["cells_affected"]:
            flag_name = _unused_column_name(cleaned.columns, f"{column}_was_missing")
            cleaned[flag_name] = original_missing
            result["details"]["flag_column"] = flag_name
    elif action == "drop_missing_rows":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        mask = cleaned[column].isna()
        result["rows_affected"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]
    elif action == "drop_mostly_missing_rows":
        threshold = float(parameters.get("threshold", 0.6))
        if not 0 <= threshold <= 1:
            raise ValueError("The missing-row threshold must be between 0 and 1.")
        mask = cleaned.isna().mean(axis=1) >= threshold
        result["rows_affected"] = int(mask.sum())
        cleaned = cleaned.loc[~mask]
    elif action == "drop_missing_column":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        result["cells_affected"] = int(cleaned[column].isna().sum())
        cleaned = cleaned.drop(columns=[column])
    elif action == "replace_out_of_bounds_with_missing":
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        values = pd.to_numeric(cleaned[column], errors="coerce")
        lower = parameters.get("lower")
        upper = parameters.get("upper")
        mask = pd.Series(False, index=cleaned.index)
        if lower is not None:
            mask |= values < float(lower)
        if upper is not None:
            mask |= values > float(upper)
        mask = mask.fillna(False)
        result["cells_affected"] = int(mask.sum())
        cleaned.loc[mask, column] = np.nan
    elif action in {"flag_outliers", "cap_outliers", "drop_outliers"}:
        column = str(parameters.get("column", ""))
        _require_column(cleaned, column)
        values = pd.to_numeric(cleaned[column], errors="coerce")
        if not values.notna().any():
            raise ValueError(f"{column} has no numeric values to inspect.")
        multiplier = float(parameters.get("iqr_multiplier", 1.5))
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("The IQR multiplier must be a positive finite number.")
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        mask = (values < q1 - multiplier * spread) | (
            values > q3 + multiplier * spread
        )
        mask = mask.fillna(False)
        result["rows_affected"] = int(mask.sum())
        if action == "cap_outliers":
            lower = q1 - multiplier * spread
            upper = q3 + multiplier * spread
            capped = cleaned[column].copy()
            capped.loc[mask] = values.loc[mask].clip(lower=lower, upper=upper)
            cleaned[column] = capped
            result["cells_affected"] = int(mask.sum())
        elif action == "drop_outliers":
            cleaned = cleaned.loc[~mask]
        else:
            flag_name = _unused_column_name(cleaned.columns, f"{column}_outlier")
            cleaned[flag_name] = mask
            result["details"]["flag_column"] = flag_name
            result["cells_affected"] = int(mask.sum())
    else:
        raise ValueError(f"Unsupported cleaning action: {action}")

    if cleaned.shape[1] == 0:
        raise ValueError("The cleaning choice would remove every column.")
    result["details"]["rows_before"] = int(len(dataset))
    result["details"]["rows_after"] = int(len(cleaned))
    result["details"]["columns_before"] = int(dataset.shape[1])
    result["details"]["columns_after"] = int(cleaned.shape[1])
    return cleaned.reset_index(drop=True), result


def quality_metrics(dataset: pd.DataFrame) -> dict:
    """Compute deterministic metrics used by the final comparison."""
    rows, columns = dataset.shape
    cell_count = rows * columns
    missing_count = int(dataset.isna().sum().sum())
    duplicate_count = int(dataset.duplicated().sum())
    numeric = dataset.select_dtypes(include=[np.number])
    non_finite_count = int(
        np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum()
    ) if not numeric.empty else 0
    missing_rate = missing_count / cell_count if cell_count else 0.0
    duplicate_rate = duplicate_count / rows if rows else 0.0
    non_finite_rate = non_finite_count / cell_count if cell_count else 0.0
    score = round(max(
        0.0,
        100.0 - 50.0 * missing_rate - 30.0 * duplicate_rate
        - 20.0 * non_finite_rate,
    ))
    return {
        "rows": int(rows),
        "columns": int(columns),
        "missing_cells": missing_count,
        "missing_percentage": missing_rate * 100,
        "duplicate_rows": duplicate_count,
        "data_types": [
            {"column": str(column), "type": str(dtype)}
            for column, dtype in zip(dataset.columns, dataset.dtypes)
        ],
        "quality_score": score,
    }


def build_comparison_report(
    baseline: pd.DataFrame,
    final: pd.DataFrame,
) -> dict:
    """Compare two versions using deterministic summary measures."""
    before = quality_metrics(baseline)
    after = quality_metrics(final)
    shared_columns = [
        column for column in baseline.columns if column in final.columns
    ]
    statistics = {}
    for column in shared_columns:
        if pd.api.types.is_datetime64_any_dtype(
            baseline[column].dtype
        ) or pd.api.types.is_datetime64_any_dtype(final[column].dtype):
            continue
        before_numeric = pd.to_numeric(baseline[column], errors="coerce")
        after_numeric = pd.to_numeric(final[column], errors="coerce")
        if before_numeric.notna().any() or after_numeric.notna().any():
            left = before_numeric.describe()
            right = after_numeric.describe()
            statistics[str(column)] = {
                measure: {
                    "before": (
                        float(left[measure])
                        if measure in left and pd.notna(left[measure])
                        else None
                    ),
                    "after": (
                        float(right[measure])
                        if measure in right and pd.notna(right[measure])
                        else None
                    ),
                }
                for measure in ("mean", "50%", "std", "min", "max")
            }
    return {
        "before": before,
        "after": after,
        "rows_removed": max(0, before["rows"] - after["rows"]),
        "columns_removed": max(0, before["columns"] - after["columns"]),
        "statistics": statistics,
    }


def build_data_dictionary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Describe each output column deterministically."""
    return pd.DataFrame(
        [
            {
                "column": str(column),
                "type": str(dataset.iloc[:, position].dtype),
                "non_missing": int(dataset.iloc[:, position].notna().sum()),
                "missing": int(dataset.iloc[:, position].isna().sum()),
                "distinct_values": int(dataset.iloc[:, position].nunique(dropna=True)),
            }
            for position, column in enumerate(dataset.columns)
        ]
    )


def detect_stage_issues(dataset: pd.DataFrame, stage: int) -> list[dict]:
    """Find deterministic, reviewable issues for one cleaning stage."""
    issues = []
    if stage == 1:
        found = detect_stage1_issues(dataset)
        details = [
            ("standardize_column_names", "Inconsistent column names",
             found["standardize_column_names"], "low"),
            ("trim_whitespace", "Extra spaces in text",
             found["trim_whitespace"], "low"),
            ("remove_empty_rows", "Fully empty rows",
             found["remove_empty_rows"], "low"),
            ("remove_empty_columns", "Fully empty columns",
             found["remove_empty_columns"], "low"),
            ("remove_repeated_headers", "Repeated header rows",
             len(found["remove_repeated_headers"]), "low"),
            ("remove_total_rows", "Spreadsheet total rows",
             len(found["remove_total_rows"]), "low"),
        ]
        for action, title, count, severity in details:
            if count:
                issues.append({
                    "id": action,
                    "action": action,
                    "title": title,
                    "count": int(count),
                    "severity": severity,
                })
    elif stage == 2:
        bool_tokens = {"yes", "y", "true", "1", "no", "n", "false", "0"}
        id_tokens = ("id", "phone", "mobile", "zip", "postal", "code")
        for column in dataset.columns:
            values = dataset[column].dropna()
            if values.empty or not (
                pd.api.types.is_object_dtype(dataset[column].dtype)
                or pd.api.types.is_string_dtype(dataset[column].dtype)
            ):
                continue
            text = values.astype(str).str.strip()
            normalized = set(text.str.casefold())
            if len(normalized) > 1 and normalized.issubset(bool_tokens):
                issues.append({
                    "id": f"boolean:{column}",
                    "action": "convert_boolean",
                    "column": str(column),
                    "title": f"{column} is written as Yes/No",
                    "count": int(len(values)),
                    "severity": "low",
                })
                continue
            is_identifier = any(
                token in str(column).casefold() for token in id_tokens
            )
            numeric_text = _numeric_text(values)
            numeric = pd.to_numeric(numeric_text, errors="coerce")
            numeric_share = float(numeric.notna().mean())
            if not is_identifier and numeric_share >= 0.8 and numeric.notna().any():
                issues.append({
                    "id": f"numeric:{column}",
                    "action": "convert_numeric",
                    "column": str(column),
                    "title": f"{column} is stored as text",
                    "count": int(numeric.notna().sum()),
                    "failed_count": int(numeric.isna().sum()),
                    "severity": "low",
                })
                continue
            try:
                parsed = pd.to_datetime(
                    text, errors="coerce", format="mixed", dayfirst=False
                )
            except (TypeError, ValueError, OverflowError):
                continue
            date_share = float(parsed.notna().mean())
            if date_share >= 0.8 and parsed.notna().any():
                slash_dates = text.str.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$")
                ambiguous = bool(slash_dates.any())
                issues.append({
                    "id": f"date:{column}",
                    "action": "convert_date",
                    "column": str(column),
                    "title": f"{column} is stored as text dates",
                    "count": int(parsed.notna().sum()),
                    "ambiguous": ambiguous,
                    "severity": "low",
                })
    elif stage == 3:
        for column in dataset.columns:
            series = dataset[column]
            if not (
                pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
            ):
                continue
            values = series.dropna().astype(str)
            if values.empty:
                continue
            normalized = values.str.strip().str.casefold()
            if int(values.ne(normalized).sum()):
                issues.append({
                    "id": f"category-normalize:{column}",
                    "action": "normalize_categories",
                    "column": str(column),
                    "title": f"Mixed spacing or capitalization in {column}",
                    "count": int(values.ne(normalized).sum()),
                    "severity": "low",
                })
            labels = values.value_counts().head(100).index.tolist()
            pairs = []
            seen = set()
            for index, label in enumerate(labels):
                for other in labels[index + 1:]:
                    if label.strip().casefold() == other.strip().casefold():
                        continue
                    similarity = SequenceMatcher(
                        None, label.strip().casefold(), other.strip().casefold()
                    ).ratio()
                    pair = tuple(sorted((label, other)))
                    if similarity >= 0.82 and pair not in seen:
                        seen.add(pair)
                        pairs.append((label, other, similarity))
            if pairs:
                source, target, similarity = max(pairs, key=lambda pair: pair[2])
                issues.append({
                    "id": f"category-map:{column}:{source}:{target}",
                    "action": "map_category",
                    "column": str(column),
                    "source": source,
                    "target": target,
                    "similarity": similarity,
                    "title": f"Possible spelling variants in {column}",
                    "count": int(series.eq(source).sum()),
                    "severity": "review",
                })
            unit_values = values.str.extract(
                r"^\s*[+-]?\d[\d,]*(?:\.\d+)?\s*([A-Za-z%]+)\s*$"
            )[0]
            units = sorted(unit_values.dropna().str.casefold().unique())
            if len(units) > 1:
                issues.append({
                    "id": f"units:{column}",
                    "action": "convert_units",
                    "column": str(column),
                    "units": units,
                    "title": f"Mixed units in {column}",
                    "count": int(unit_values.notna().sum()),
                    "severity": "review",
                })
    elif stage == 4:
        duplicate_count = int(dataset.duplicated().sum())
        if duplicate_count:
            issues.append({
                "id": "exact-duplicates",
                "action": "drop_exact_duplicates",
                "title": "Exact duplicate rows",
                "count": duplicate_count,
                "severity": "medium",
            })
    elif stage == 5:
        rows, columns = dataset.shape
        if rows:
            missing_per_row = dataset.isna().mean(axis=1)
            mostly_missing_rows = int((missing_per_row >= 0.6).sum())
            if mostly_missing_rows:
                issues.append({
                    "id": "mostly-missing-rows",
                    "action": "drop_mostly_missing_rows",
                    "title": "Rows are mostly empty",
                    "count": mostly_missing_rows,
                    "severity": "medium",
                })
        for column in dataset.columns:
            count = int(dataset[column].isna().sum())
            if count:
                share = count / rows if rows else 0
                issues.append({
                    "id": f"missing:{column}",
                    "action": "treat_missing",
                    "column": str(column),
                    "title": f"{column} has {share:.0%} missing",
                    "count": count,
                    "share": share,
                    "severity": "high" if share > 0.6 else "medium",
                })
    elif stage == 6:
        for column in dataset.columns:
            numeric = pd.to_numeric(dataset[column], errors="coerce").dropna()
            if len(numeric) < 4:
                continue
            q1, q3 = numeric.quantile([0.25, 0.75])
            spread = q3 - q1
            count = int(
                ((numeric < q1 - 1.5 * spread) | (numeric > q3 + 1.5 * spread)).sum()
            )
            if count:
                issues.append({
                    "id": f"outliers:{column}",
                    "action": "review_outliers",
                    "column": str(column),
                    "title": f"{count} unusual values in {column}",
                    "count": count,
                    "severity": "high",
                })
    return issues
