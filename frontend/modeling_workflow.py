"""Deterministic helpers for the student-led modeling workflow."""

from datetime import datetime, timezone

import pandas as pd

from analysis_recommendations import YEAR_NAME_PATTERN, parse_analysis_dates


MODEL_METRICS = {
    "Classification": {
        "F1": "Balances precision and recall; useful when missing a rare class matters.",
        "Accuracy": "Measures the share of predictions that are correct; can mislead when classes are imbalanced.",
        "ROC-AUC": "Measures how well scores rank positive cases above negative cases; currently supported for binary targets.",
    },
    "Regression": {
        "RMSE": "Penalizes large errors more heavily, so a few costly misses matter more.",
        "MAE": "Reports a typical absolute error in the target's original units.",
        "R²": "Measures variance explained relative to predicting the target mean.",
    },
}

VALIDATION_STRATEGIES = (
    "Random",
    "Stratified",
    "Time-based",
    "Group-based",
)


def suggest_task_type(target: pd.Series) -> str:
    """Suggest, but never choose, a task type from the selected target."""
    values = target.dropna()
    if pd.api.types.is_numeric_dtype(values.dtype) and values.nunique() > 12:
        return "Regression"
    return "Classification"


def date_column_candidates(dataset: pd.DataFrame) -> list[str]:
    candidates = []
    for column in dataset.columns:
        series = dataset[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        if (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not YEAR_NAME_PATTERN.fullmatch(str(column).strip())
        ):
            continue
        observed_values = series.dropna()
        if len(observed_values) > 100:
            sample_positions = [
                round(index * (len(observed_values) - 1) / 99)
                for index in range(100)
            ]
            observed_values = observed_values.iloc[sample_positions]
        parsed = parse_analysis_dates(observed_values, str(column))
        observed = observed_values.notna()
        if observed.any() and parsed[observed].notna().mean() >= 0.8:
            candidates.append(str(column))
    return candidates


def build_problem_card(
    dataset: pd.DataFrame,
    *,
    target_column: str,
    task_type: str,
    metric: str,
    validation_strategy: str,
    validation_column: str | None,
    wrong_prediction_cost: str,
    dataset_signature: str,
) -> dict:
    """Validate the student's choices and return a serializable problem card."""
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("Load a non-empty dataset before framing the problem.")
    if target_column not in dataset.columns:
        raise ValueError("Choose a target column that exists in the dataset.")
    if task_type not in MODEL_METRICS:
        raise ValueError("Choose Classification or Regression.")
    if metric not in MODEL_METRICS[task_type]:
        raise ValueError(f"{metric!r} is not a supported metric for {task_type.lower()}.")
    if validation_strategy not in VALIDATION_STRATEGIES:
        raise ValueError("Choose a supported validation strategy.")
    if not wrong_prediction_cost.strip():
        raise ValueError("Describe what a wrong prediction would cost.")

    target = dataset[target_column]
    if target.isna().any():
        raise ValueError(
            f"The target contains {int(target.isna().sum()):,} missing value(s). "
            "Resolve them during cleaning before confirming the problem."
        )
    distinct_target_values = int(target.nunique(dropna=True))
    if distinct_target_values < 2:
        raise ValueError("The target must contain at least two distinct values.")
    if task_type == "Regression" and not pd.api.types.is_numeric_dtype(target.dtype):
        raise ValueError("Regression requires a numeric target.")
    if task_type == "Classification" and metric == "ROC-AUC" and distinct_target_values != 2:
        raise ValueError("ROC-AUC is currently offered only for binary classification.")
    if validation_strategy == "Stratified":
        if task_type != "Classification":
            raise ValueError("Stratified validation is only available for classification.")
        smallest_class = int(target.value_counts().min())
        if smallest_class < 3:
            raise ValueError(
                "Each target class needs at least 3 rows for train, validation, "
                "and test splits."
            )

    selected_validation_column = None
    if validation_strategy in {"Time-based", "Group-based"}:
        if validation_column not in dataset.columns:
            raise ValueError(
                f"Choose a {validation_strategy.lower()} column that exists in the dataset."
            )
        if validation_column == target_column:
            raise ValueError("The validation column must be different from the target.")
        selected_validation_column = str(validation_column)
        validation_values = dataset[validation_column]
        if validation_values.isna().any():
            raise ValueError(
                f"{selected_validation_column} has missing values; resolve them "
                "during cleaning before splitting."
            )
        if validation_strategy == "Time-based":
            parsed_dates = parse_analysis_dates(
                validation_values,
                selected_validation_column,
            )
            if parsed_dates.isna().any() or parsed_dates.nunique() < 3:
                raise ValueError(
                    "The time column must contain at least 3 distinct, valid dates "
                    "and no missing values."
                )
        elif validation_values.nunique() < 3:
            raise ValueError(
                "Group-based validation needs at least 3 distinct groups for "
                "train, validation, and test."
            )

    target_balance = []
    if task_type == "Classification":
        counts = target.value_counts(dropna=False)
        for label, count in counts.head(20).items():
            target_balance.append(
                {
                    "label": str(label),
                    "rows": int(count),
                    "share": round(float(count / len(target)), 6),
                }
            )
        if len(counts) > 20:
            remaining = int(counts.iloc[20:].sum())
            target_balance.append(
                {
                    "label": "Other classes",
                    "rows": remaining,
                    "share": round(float(remaining / len(target)), 6),
                }
            )

    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_signature": dataset_signature,
        "dataset": {
            "rows": int(len(dataset)),
            "columns": int(len(dataset.columns)),
        },
        "problem": {
            "target": str(target_column),
            "task_type": task_type,
            "metric": metric,
            "validation_strategy": validation_strategy,
            "validation_column": selected_validation_column,
            "wrong_prediction_cost": wrong_prediction_cost.strip(),
        },
        "target_summary": {
            "non_missing_rows": int(target.notna().sum()),
            "distinct_values": distinct_target_values,
            "class_balance": target_balance,
        },
        "random_seed": 42,
    }
