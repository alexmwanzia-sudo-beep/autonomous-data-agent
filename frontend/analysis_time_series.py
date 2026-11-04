"""Bounded, descriptive time-series diagnostics for tabular datasets."""

import numpy as np
import pandas as pd
from scipy import stats


MAX_ANALYSIS_ROWS = 10_000
MAX_TREND_PERIODS = 2_000
MAX_CATEGORIES = 50


def _sample(frame: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    if len(frame) <= MAX_ANALYSIS_ROWS:
        return frame, False
    return frame.sample(n=MAX_ANALYSIS_ROWS, random_state=42), True


def _kruskal_summary(values: pd.Series, groups: pd.Series) -> dict:
    paired = pd.DataFrame({"value": values, "group": groups}).dropna()
    groups_data = [
        item["value"].to_numpy(dtype=float)
        for _, item in paired.groupby("group", observed=True, sort=True)
    ]
    if len(groups_data) < 2 or any(len(item) < 2 for item in groups_data):
        return {"status": "Insufficient data in two or more groups."}
    if all(np.all(item == groups_data[0][0]) for item in groups_data):
        return {"status": "All values are identical; seasonality is not estimable."}
    try:
        statistic, p_value = stats.kruskal(*groups_data)
    except ValueError as error:
        return {"status": str(error)}
    n = sum(len(item) for item in groups_data)
    k = len(groups_data)
    epsilon_squared = (
        max(0.0, min(1.0, (float(statistic) - k + 1) / (n - k)))
        if n > k
        else 0.0
    )
    return {
        "status": "complete",
        "test": "Kruskal-Wallis",
        "p_value": float(p_value),
        "effect_metric": "Epsilon-squared",
        "effect_size": epsilon_squared,
        "group_count": k,
        "observations": n,
    }


def _numeric_drift(early: pd.Series, late: pd.Series) -> dict:
    early = early.replace([np.inf, -np.inf], np.nan).dropna()
    late = late.replace([np.inf, -np.inf], np.nan).dropna()
    early, early_sampled = _sample(early.to_frame("value"))
    late, late_sampled = _sample(late.to_frame("value"))
    early_values = early["value"].to_numpy(dtype=float)
    late_values = late["value"].to_numpy(dtype=float)
    if len(early_values) < 5 or len(late_values) < 5:
        return {
            "status": "At least five valid observations in each time window are required."
        }
    if np.all(early_values == early_values[0]) and np.all(
        late_values == late_values[0]
    ) and early_values[0] == late_values[0]:
        return {"status": "The measured values are constant across both windows."}
    statistic, p_value = stats.mannwhitneyu(
        early_values,
        late_values,
        alternative="two-sided",
    )
    sample_pair_count = len(early_values) * len(late_values)
    cliff_delta = (
        2 * float(statistic) / sample_pair_count - 1
        if sample_pair_count
        else 0.0
    )
    return {
        "status": "complete",
        "test": "Mann-Whitney U",
        "p_value": float(p_value),
        "effect_metric": "Cliff's delta (rank-biserial)",
        "effect_size": float(cliff_delta),
        "early_count": int(len(early_values)),
        "late_count": int(len(late_values)),
        "early_median": float(np.median(early_values)),
        "late_median": float(np.median(late_values)),
        "sampled": bool(early_sampled or late_sampled),
    }


def _categorical_drift(early: pd.Series, late: pd.Series) -> dict:
    early = early.dropna().astype(str)
    late = late.dropna().astype(str)
    if len(early) < 5 or len(late) < 5:
        return {
            "status": "At least five non-missing observations in each time window are required."
        }
    early, early_sampled = _sample(early.to_frame("category"))
    late, late_sampled = _sample(late.to_frame("category"))
    early = early["category"]
    late = late["category"]
    combined_counts = pd.concat([early, late]).value_counts()
    categories = list(combined_counts.head(MAX_CATEGORIES).index)
    early = early.where(early.isin(categories), "Other")
    late = late.where(late.isin(categories), "Other")
    comparison = pd.DataFrame({
        "period": ["Early"] * len(early) + ["Late"] * len(late),
        "category": pd.concat([early, late], ignore_index=True),
    })
    contingency = pd.crosstab(comparison["period"], comparison["category"])
    contingency = contingency.reindex(
        index=["Early", "Late"],
        fill_value=0,
    )
    contingency = contingency.loc[:, contingency.sum(axis=0) > 0]
    if contingency.shape[1] < 2:
        return {"status": "At least two observed categories are required."}
    chi_squared, p_value, _, expected = stats.chi2_contingency(
        contingency.to_numpy(),
        correction=False,
    )
    total = float(contingency.to_numpy().sum())
    phi_squared = float(chi_squared) / total if total else 0.0
    category_count = contingency.shape[1]
    corrected_phi = max(
        0.0,
        phi_squared - (category_count - 1) / (total - 1),
    ) if total > 1 else 0.0
    corrected_rows = 2 - 1 / (total - 1) if total > 1 else 1
    corrected_columns = (
        category_count - ((category_count - 1) ** 2) / (total - 1)
        if total > 1
        else 1
    )
    denominator = min(corrected_rows - 1, corrected_columns - 1)
    effect_size = (
        float(np.sqrt(corrected_phi / denominator))
        if denominator > 0
        else 0.0
    )
    early_share = early.value_counts(normalize=True)
    late_share = late.value_counts(normalize=True)
    shares = pd.concat([early_share, late_share], axis=1).fillna(0)
    shares.columns = ["Early (%)", "Late (%)"]
    distribution = shares.mul(100).sort_values(
        "Late (%)",
        ascending=False,
    ).head(20).reset_index(names="Category")
    return {
        "status": "complete",
        "test": "Chi-square test of independence",
        "p_value": float(p_value),
        "effect_metric": "Bias-corrected Cramer's V",
        "effect_size": effect_size,
        "early_count": int(len(early)),
        "late_count": int(len(late)),
        "low_expected_cells": int((expected < 5).sum()),
        "sampled": bool(early_sampled or late_sampled),
        "category_distribution": distribution.to_dict(orient="records"),
    }


def analyze_time_series(
    dataset: pd.DataFrame,
    dates: pd.Series,
    *,
    measure_column: str | None = None,
    aggregation: str = "Count rows",
    frequency: str = "D",
    categorical_column: str | None = None,
) -> dict:
    """Return resampled trend, calendar seasonality and early/late drift results."""
    if len(dataset) != len(dates):
        raise ValueError("Date series must have the same number of rows as the dataset.")
    if frequency not in {"D", "W", "MS"}:
        raise ValueError("Frequency must be daily, weekly, or monthly.")
    if aggregation not in {"Count rows", "Mean", "Sum"}:
        raise ValueError("Aggregation must be Count rows, Mean, or Sum.")
    if aggregation != "Count rows" and measure_column not in dataset.columns:
        raise ValueError("Select a numeric measure for mean or sum aggregation.")
    if categorical_column is not None and categorical_column not in dataset.columns:
        raise ValueError(f"Unknown categorical column: {categorical_column}")

    timestamp = pd.to_datetime(dates, errors="coerce", utc=True)
    frame = pd.DataFrame({"timestamp": timestamp})
    if aggregation == "Count rows":
        frame["value"] = 1.0
    else:
        measure = pd.to_numeric(
            dataset[measure_column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        frame["value"] = measure.to_numpy()
    if categorical_column:
        frame["category"] = dataset[categorical_column].to_numpy()
    frame = frame.dropna(subset=["timestamp"])
    if aggregation != "Count rows":
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame = frame.dropna(subset=["value"])
    frame = frame.sort_values("timestamp", kind="stable")
    if frame.empty:
        return {"status": "No valid timestamps and values are available."}

    indexed = frame.set_index("timestamp")
    if aggregation == "Count rows":
        period_series = indexed["value"].resample(frequency).sum().rename("value")
    elif aggregation == "Mean":
        period_series = indexed["value"].resample(frequency).mean().rename("value")
    else:
        period_series = indexed["value"].resample(frequency).sum().rename("value")
    if aggregation == "Count rows":
        period_series = period_series.fillna(0)
    trend_frame = period_series.rename_axis("period").reset_index()
    trend_frame["period_number"] = np.arange(len(trend_frame), dtype=float)
    trend_points = trend_frame.dropna(subset=["value"])

    trend = {"status": "At least eight non-empty time periods are needed for trend screening."}
    if len(trend_points) >= 8 and trend_points["value"].nunique() > 1:
        try:
            periods_sampled = len(trend_points) > MAX_TREND_PERIODS
            if periods_sampled:
                positions = np.linspace(
                    0,
                    len(trend_points) - 1,
                    num=MAX_TREND_PERIODS,
                    dtype=int,
                )
                trend_points = trend_points.iloc[positions]
            slope, intercept, low_slope, high_slope = stats.theilslopes(
                trend_points["value"].to_numpy(dtype=float),
                trend_points["period_number"].to_numpy(dtype=float),
            )
            tau, p_value = stats.kendalltau(
                trend_points["period_number"].to_numpy(dtype=float),
                trend_points["value"].to_numpy(dtype=float),
            )
            trend = {
                "status": "complete",
                "test": "Kendall trend test",
                "slope_per_period": float(slope),
                "slope_ci_low": float(low_slope),
                "slope_ci_high": float(high_slope),
                "kendall_tau": float(tau),
                "p_value": float(p_value),
                "period_count": int(len(trend_points)),
                "periods_sampled": periods_sampled,
            }
        except (ValueError, FloatingPointError):
            trend["status"] = "Trend could not be estimated from these periods."

    seasonality = {}
    seasonal_values = trend_frame.dropna(subset=["value"])[["period", "value"]]
    seasonal_values, sampled = _sample(
        seasonal_values
    )
    for key, labels in (
        ("day_of_week", seasonal_values["period"].dt.day_name()),
        ("month", seasonal_values["period"].dt.month_name()),
    ):
        result = _kruskal_summary(seasonal_values["value"], labels)
        if result.get("status") == "complete":
            result["sampled"] = sampled
            result["group_summary"] = (
                pd.DataFrame({"Calendar period": labels, "Value": seasonal_values["value"]})
                .groupby("Calendar period", observed=True)["Value"]
                .agg(["count", "median", "mean"])
                .reset_index()
                .to_dict(orient="records")
            )
        seasonality[key] = result

    time_min = frame["timestamp"].min()
    time_max = frame["timestamp"].max()
    time_span = time_max - time_min
    if time_span <= pd.Timedelta(0):
        drift = {"status": "At least two distinct timestamps are required for drift screening."}
        categorical_drift = None
    else:
        first_boundary = time_min + time_span / 3
        second_boundary = time_min + time_span * 2 / 3
        early = frame.loc[frame["timestamp"] < first_boundary]
        late = frame.loc[frame["timestamp"] >= second_boundary]
        early_periods = period_series.loc[period_series.index < first_boundary]
        late_periods = period_series.loc[period_series.index >= second_boundary]
        drift = _numeric_drift(early_periods, late_periods)
        categorical_drift = (
            _categorical_drift(early["category"], late["category"])
            if categorical_column
            else None
        )
        drift["windowing"] = "First and last thirds of the observed timestamp range."
        drift["early_start"] = str(time_min)
        drift["early_end"] = str(first_boundary)
        drift["late_start"] = str(second_boundary)
        drift["late_end"] = str(time_max)

    return {
        "status": "complete",
        "period_series": trend_frame,
        "trend": trend,
        "seasonality": seasonality,
        "numeric_drift": drift,
        "categorical_drift": categorical_drift,
        "observations": int(len(frame)),
        "invalid_or_missing_timestamps": int(len(dataset) - timestamp.notna().sum()),
        "frequency": frequency,
        "aggregation": aggregation,
        "measure_column": measure_column,
        "categorical_column": categorical_column,
    }
