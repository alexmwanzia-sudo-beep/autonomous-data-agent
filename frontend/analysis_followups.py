"""Execute a small allow-list of deterministic follow-up analyses."""

import math

import numpy as np
import pandas as pd
from scipy import stats

from analysis_advanced import multivariate_anomaly_screen
from analysis_statistics import screen_target_associations
from causal_analysis import map_conditional_target_relationships


FOLLOW_UP_COLUMN_LIMITS = {
    "target_screening": (1, 1),
    "conditional_relationships": (1, 1),
    "numeric_association": (2, 2),
    "multivariate_anomaly_screening": (2, 8),
}
_RESULT_COLUMNS = (
    "Feature",
    "Test",
    "Effect metric",
    "Effect size",
    "P-value",
    "FDR q-value",
    "Observations",
    "Status",
)


def _numeric_columns(dataset: pd.DataFrame, columns: list[str]) -> None:
    invalid = [
        column
        for column in columns
        if column not in dataset.columns
        or not pd.api.types.is_numeric_dtype(dataset[column].dtype)
        or pd.api.types.is_bool_dtype(dataset[column].dtype)
        or pd.api.types.is_complex_dtype(dataset[column].dtype)
    ]
    if invalid:
        raise ValueError(
            "This suggested analysis requires numeric columns; review the selected fields."
        )


def _table_rows(results: list[dict]) -> list[dict]:
    return [
        {field: row.get(field) for field in _RESULT_COLUMNS}
        for row in results[:30]
    ]


def run_dynamic_follow_up(
    dataset: pd.DataFrame,
    follow_up: dict,
    analysis_id: str,
    sensitive_columns: set[str] | None = None,
) -> dict:
    """Run a validated follow-up locally and return aggregate-only output."""
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Follow-up analysis requires a pandas DataFrame.")
    if not isinstance(follow_up, dict):
        raise TypeError("Follow-up analysis must be a structured object.")

    analysis_type = follow_up.get("analysis_type")
    if not isinstance(analysis_type, str):
        raise ValueError("The suggested analysis type is invalid.")
    column_limits = FOLLOW_UP_COLUMN_LIMITS.get(analysis_type)
    columns = follow_up.get("columns")
    if (
        column_limits is None
        or not isinstance(columns, list)
        or not column_limits[0] <= len(columns) <= column_limits[1]
        or any(not isinstance(column, str) for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("The suggested analysis type or fields are invalid.")
    excluded = set(sensitive_columns or ())
    if any(column in excluded for column in columns):
        raise ValueError("The suggested analysis includes a sensitive field.")

    safe_dataset = dataset.drop(
        columns=[column for column in excluded if column in dataset.columns]
    )
    unknown_columns = [column for column in columns if column not in safe_dataset]
    if unknown_columns:
        raise ValueError("The suggested analysis refers to an unavailable field.")

    title = str(follow_up.get("title", "Suggested analysis"))[:800]
    result = {
        "analysis_id": analysis_id,
        "analysis_type": analysis_type,
        "title": title,
        "columns": list(columns),
        "status": "complete",
        "finding": "",
        "evidence": {},
        "summary": "",
        "table": [],
    }

    if analysis_type == "target_screening":
        rows = screen_target_associations(safe_dataset, columns[0])
        tested_count = sum(row.get("FDR q-value") is not None for row in rows)
        result["finding"] = (
            f"Target screening tested {tested_count} feature association(s)."
        )
        result["evidence"] = {
            "target": columns[0],
            "tested_features": int(tested_count),
            "feature_count": int(len(rows)),
        }
        result["summary"] = (
            f"Screened {tested_count} feature(s) against target '{columns[0]}'. "
            "Associations are exploratory, not causal."
        )
        result["table"] = _table_rows(rows)

    elif analysis_type == "conditional_relationships":
        mapped = map_conditional_target_relationships(
            safe_dataset,
            columns[0],
        )
        rows = mapped["results"]
        tested_count = sum(row.get("FDR q-value") is not None for row in rows)
        result["finding"] = (
            f"Adjusted screening tested {tested_count} feature association(s)."
        )
        result["evidence"] = {
            "target": columns[0],
            "observations": int(mapped["observations"]),
            "tested_features": int(tested_count),
            "supported_edges": int(len(mapped["edges"])),
            "sampled": bool(mapped["sampled"]),
        }
        result["summary"] = (
            f"Estimated adjusted relationships with '{columns[0]}' using "
            f"{mapped['observations']:,} observations and {tested_count} tested "
            "features. These conditional associations are not causal."
        )
        result["table"] = _table_rows(rows)

    elif analysis_type == "numeric_association":
        _numeric_columns(safe_dataset, columns)
        pair = safe_dataset[columns].apply(pd.to_numeric, errors="coerce")
        pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
        sampled = len(pair) > 10_000
        if sampled:
            pair = pair.sample(n=10_000, random_state=42)
        if len(pair) < 3 or any(pair[column].nunique() < 2 for column in columns):
            raise ValueError(
                "At least three complete, non-constant numeric pairs are required."
            )
        correlation, p_value = stats.spearmanr(
            pair[columns[0]].to_numpy(dtype=float),
            pair[columns[1]].to_numpy(dtype=float),
        )
        if not math.isfinite(float(correlation)) or not math.isfinite(float(p_value)):
            raise ValueError("A rank association could not be estimated.")
        correlation = float(correlation)
        p_value = float(p_value)
        result["finding"] = (
            f"Spearman's rho for '{columns[0]}' and '{columns[1]}' is "
            f"{correlation:.4g}."
        )
        result["evidence"] = {
            "spearman_rho": correlation,
            "p_value": p_value,
            "observations": int(len(pair)),
            "sampled": sampled,
        }
        result["summary"] = (
            f"Spearman's rho is {correlation:.4g} (p={p_value:.4g}) across "
            f"{len(pair):,} complete pairs. This measures a monotonic association, "
            "not a causal effect."
        )
        result["table"] = [{
            "Field A": columns[0],
            "Field B": columns[1],
            "Spearman's rho": correlation,
            "P-value": p_value,
            "Observations": int(len(pair)),
            "Sampled": sampled,
        }]

    else:
        _numeric_columns(safe_dataset, columns)
        anomaly_result = multivariate_anomaly_screen(
            safe_dataset,
            columns,
        )
        if anomaly_result.get("status") != "complete":
            raise ValueError(str(anomaly_result.get("status", "Analysis could not run.")))
        flagged_count = int(anomaly_result["anomaly_count"])
        scored_rows = int(anomaly_result["scored_rows"])
        flagged_share = (
            round(flagged_count / scored_rows * 100, 2) if scored_rows else 0.0
        )
        result["finding"] = (
            f"Multivariate screening flagged {flagged_count} candidate record(s)."
        )
        result["evidence"] = {
            "flagged_count": flagged_count,
            "scored_rows": scored_rows,
            "flagged_share_percent": flagged_share,
            "feature_count": int(anomaly_result["feature_count"]),
            "sampled": bool(anomaly_result["sampled"]),
        }
        result["summary"] = (
            f"Flagged {flagged_count:,} candidate record(s) among "
            f"{scored_rows:,} scored records ({flagged_share:.2f}%). Flags are "
            "review candidates, not confirmed errors."
        )
        result["table"] = [{
            "Flagged records": flagged_count,
            "Scored records": scored_rows,
            "Flagged share (%)": flagged_share,
            "Fields used": ", ".join(anomaly_result["features_used"]),
            "Sampled": bool(anomaly_result["sampled"]),
        }]

    return result
