


"""Model-readiness, anomaly, and cohort-comparison diagnostics."""

import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


MAX_ANOMALY_ROWS = 10_000
MAX_ANOMALY_FEATURES = 20
MAX_COHORT_ROWS_PER_GROUP = 5_000
MAX_LEAKAGE_ROWS = 10_000
MAX_LEAKAGE_FEATURES = 50


def _numeric_columns(dataset: pd.DataFrame) -> list[str]:
    return [
        str(column)
        for column in dataset.columns
        if pd.api.types.is_numeric_dtype(dataset[column].dtype)
        and not pd.api.types.is_bool_dtype(dataset[column].dtype)
        and not pd.api.types.is_complex_dtype(dataset[column].dtype)
    ]


def _is_temporal_candidate(column: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return True
    return bool(
        re.search(
            r"date|time|timestamp|closed|closure|cancel|diagnos|"
            r"discharg|death|event",
            column,
            flags=re.IGNORECASE,
        )
    )


def _temporal_leakage_signal(
    dataset: pd.DataFrame,
    feature_column: str,
    reference_column: str | None,
) -> dict | None:
    if reference_column is None or feature_column == reference_column:
        return None
    feature = dataset[feature_column]
    if not _is_temporal_candidate(str(feature_column), feature):
        return None
    feature_dates = pd.to_datetime(feature, errors="coerce", utc=True)
    reference_dates = pd.to_datetime(
        dataset[reference_column], errors="coerce", utc=True
    )
    paired = pd.DataFrame({
        "feature_date": feature_dates,
        "reference_date": reference_dates,
    }).dropna()
    if len(paired) < 20:
        return None
    future_share = float(
        (paired["feature_date"] > paired["reference_date"]).mean()
    )
    if future_share < 0.05:
        return None
    return {
        "future_share": future_share,
        "paired_rows": int(len(paired)),
    }


def _univariate_predictive_signal(
    feature: pd.Series,
    target: pd.Series,
    *,
    feature_name: str,
    classification: bool,
) -> tuple[float, str] | None:
    paired = pd.DataFrame({"feature": feature, "target": target}).dropna(
        subset=["target"]
    )
    if len(paired) < 50:
        return None
    sampled = len(paired) > MAX_LEAKAGE_ROWS
    if sampled:
        paired = paired.sample(n=MAX_LEAKAGE_ROWS, random_state=42)
    if classification:
        class_counts = paired["target"].astype(str).value_counts()
        if len(class_counts) < 2 or class_counts.min() < 2:
            return None
        labels, _ = pd.factorize(paired["target"].astype(str), sort=True)
        stratify = labels
    else:
        numeric_target = pd.to_numeric(paired["target"], errors="coerce")
        paired = paired.loc[numeric_target.notna()].copy()
        paired["target"] = numeric_target.loc[paired.index]
        if len(paired) < 50 or paired["target"].nunique() < 2:
            return None
        labels = paired["target"].to_numpy(dtype=float)
        stratify = None

    values = paired["feature"]
    numeric = (
        pd.api.types.is_numeric_dtype(values.dtype)
        and not pd.api.types.is_bool_dtype(values.dtype)
        and not pd.api.types.is_complex_dtype(values.dtype)
    )
    if numeric:
        feature_values = pd.to_numeric(values, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        median = feature_values.median()
        if pd.isna(median):
            return None
        matrix = feature_values.fillna(median).to_numpy(dtype=float).reshape(-1, 1)
    elif _is_temporal_candidate(feature_name, values):
        feature_dates = pd.to_datetime(values, errors="coerce", utc=True)
        feature_values = pd.Series(
            feature_dates.astype("int64").where(feature_dates.notna(), np.nan),
            index=values.index,
            dtype="float64",
        )
        median = feature_values.median()
        if pd.isna(median):
            return None
        matrix = feature_values.fillna(median).to_numpy(dtype=float).reshape(-1, 1)
    else:
        category_codes, _ = pd.factorize(
            values.astype("object").where(values.notna(), "(missing)"),
            sort=True,
        )
        matrix = category_codes.astype(float).reshape(-1, 1)

    indices = np.arange(len(paired))
    try:
        train_indices, test_indices = train_test_split(
            indices,
            test_size=0.3,
            random_state=42,
            stratify=stratify,
        )
    except ValueError:
        return None
    minimum_leaf = max(2, int(np.ceil(len(train_indices) * 0.01)))
    if classification:
        model = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=minimum_leaf,
            random_state=42,
        )
        model.fit(matrix[train_indices], labels[train_indices])
        score = float(accuracy_score(labels[test_indices], model.predict(matrix[test_indices])))
        metric = "held-out accuracy"
    else:
        model = DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=minimum_leaf,
            random_state=42,
        )
        model.fit(matrix[train_indices], labels[train_indices])
        score = float(r2_score(labels[test_indices], model.predict(matrix[test_indices])))
        metric = "held-out R-squared"
    if sampled:
        metric += f" on a deterministic {MAX_LEAKAGE_ROWS:,}-row sample"
    return score, metric


def model_readiness(
    dataset: pd.DataFrame,
    target_column: str,
    *,
    date_column: str | None = None,
    group_column: str | None = None,
    split_strategy: str = "Random split (assume independent rows)",
) -> dict:
    """Summarize target suitability and pre-model risks; does not train a model."""
    if target_column not in dataset.columns:
        raise ValueError(f"Unknown target column: {target_column}")
    if date_column is not None and date_column not in dataset.columns:
        raise ValueError(f"Unknown date column: {date_column}")
    if group_column is not None and group_column not in dataset.columns:
        raise ValueError(f"Unknown group column: {group_column}")
    valid_strategies = {
        "Random split (assume independent rows)",
        "Chronological split (predict future)",
        "Group split (keep entities together)",
    }
    if split_strategy not in valid_strategies:
        raise ValueError("Unsupported validation strategy.")

    target = dataset[target_column]
    target_missing = int(target.isna().sum())
    target_non_missing = int(target.notna().sum())
    numeric_target = (
        pd.api.types.is_numeric_dtype(target.dtype)
        and not pd.api.types.is_bool_dtype(target.dtype)
        and not pd.api.types.is_complex_dtype(target.dtype)
    )
    if date_column == target_column:
        raise ValueError("The reference date cannot be the target column.")
    target_invalid_numeric = 0
    if numeric_target:
        finite_target = pd.to_numeric(target, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        target_invalid_numeric = int((target.notna() & finite_target.isna()).sum())
        target_non_missing -= target_invalid_numeric
    else:
        finite_target = target
    target_unique = int(finite_target.nunique(dropna=True))
    unique_share = target_unique / target_non_missing if target_non_missing else 0.0
    likely_classification = (
        not numeric_target
        or (
            target_unique <= 20
            and target_unique > 0
            and unique_share < 0.95
        )
    )
    target_summary = {}
    warnings = []
    if target_non_missing == 0:
        task_type = "Cannot infer: target has no non-missing values"
        warnings.append({
            "Severity": "Critical",
            "Area": "Target completeness",
            "Finding": "The selected target is entirely missing.",
            "Recommendation": "Select a usable outcome or resolve the source data.",
        })
    elif likely_classification:
        task_type = "Likely classification"
        counts = finite_target.dropna().astype(str).value_counts()
        target_summary = {
            "type": "categorical",
            "classes": [
                {
                    "class": str(label),
                    "count": int(count),
                    "share_percentage": float(count / counts.sum() * 100),
                }
                for label, count in counts.head(50).items()
            ],
            "classes_omitted": max(0, int(len(counts) - 50)),
        }
        smallest_class = int(counts.min()) if not counts.empty else 0
        largest_share = float(counts.max() / counts.sum()) if counts.sum() else 0
        if target_unique > 50:
            warnings.append({
                "Severity": "Medium",
                "Area": "Target cardinality",
                "Finding": f"The target contains {target_unique:,} observed classes.",
                "Recommendation": "Confirm this is a classification outcome rather than an identifier or high-cardinality response.",
            })
        if target_unique < 2:
            warnings.append({
                "Severity": "Critical",
                "Area": "Target suitability",
                "Finding": "The target has fewer than two observed classes.",
                "Recommendation": "Choose a target with at least two observed outcomes.",
            })
        if smallest_class < 5:
            warnings.append({
                "Severity": "High",
                "Area": "Class support",
                "Finding": f"The smallest observed class has {smallest_class} row(s).",
                "Recommendation": "Collect more examples or use a validation design that preserves rare classes.",
            })
        if largest_share >= 0.9:
            warnings.append({
                "Severity": "Medium",
                "Area": "Class imbalance",
                "Finding": f"The largest class represents {largest_share:.1%} of non-missing target values.",
                "Recommendation": "Compare against class-prior baselines and choose metrics suited to imbalance.",
            })
    else:
        task_type = "Likely regression"
        target_values = pd.to_numeric(target, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        target_summary = {
            "type": "numeric",
            "mean": (
                float(target_values.mean())
                if target_values.notna().any()
                else None
            ),
            "median": (
                float(target_values.median())
                if target_values.notna().any()
                else None
            ),
            "standard_deviation": (
                float(target_values.std())
                if target_values.notna().sum() > 1
                else None
            ),
            "minimum": (
                float(target_values.min())
                if target_values.notna().any()
                else None
            ),
            "maximum": (
                float(target_values.max())
                if target_values.notna().any()
                else None
            ),
            "p01": (
                float(target_values.quantile(0.01))
                if target_values.notna().any()
                else None
            ),
            "p25": (
                float(target_values.quantile(0.25))
                if target_values.notna().any()
                else None
            ),
            "p75": (
                float(target_values.quantile(0.75))
                if target_values.notna().any()
                else None
            ),
            "p99": (
                float(target_values.quantile(0.99))
                if target_values.notna().any()
                else None
            ),
        }
        if target_values.notna().sum() < 10:
            warnings.append({
                "Severity": "High",
                "Area": "Target support",
                "Finding": "Fewer than ten finite target values are available.",
                "Recommendation": "Treat model estimates and holdout metrics as highly uncertain.",
            })
        elif target_unique <= 20:
            warnings.append({
                "Severity": "Medium",
                "Area": "Task definition",
                "Finding": "The numeric target has low cardinality.",
                "Recommendation": "Confirm whether this is an encoded class rather than a continuous outcome.",
            })

    if target_missing:
        missing_share = target_missing / len(dataset) if len(dataset) else 0
        warnings.append({
            "Severity": "High" if missing_share >= 0.2 else "Medium",
            "Area": "Target completeness",
            "Finding": f"{target_missing:,} target value(s) are missing ({missing_share:.1%}).",
            "Recommendation": "Define which rows are eligible for training and investigate whether target missingness is systematic.",
        })
    if target_invalid_numeric:
        warnings.append({
            "Severity": "High",
            "Area": "Target validity",
            "Finding": (
                f"{target_invalid_numeric:,} non-missing target value(s) are "
                "infinite or otherwise non-finite."
            ),
            "Recommendation": "Resolve non-finite target values before training or evaluation.",
        })

    candidate_columns = []
    feature_columns = [
        column for column in dataset.columns if column != target_column
    ]
    classification_target = bool(likely_classification)
    if len(feature_columns) > MAX_LEAKAGE_FEATURES:
        warnings.append({
            "Severity": "Low",
            "Area": "Leakage screening coverage",
            "Finding": (
                f"Predictive leakage checks are limited to the first "
                f"{MAX_LEAKAGE_FEATURES} candidate features."
            ),
            "Recommendation": "Review remaining fields manually, especially features created after the prediction time.",
        })
    for column in feature_columns:
        if column == target_column:
            continue
        series = dataset[column]
        observed = series.dropna()
        uniqueness = (
            float(observed.nunique(dropna=True) / len(observed))
            if len(observed)
            else 0.0
        )
        id_name = bool(
            re.search(r"(^|[_\s-])(id|uuid|key|record|customer|patient)($|[_\s-])",
                      str(column), flags=re.IGNORECASE)
        )
        leakage_name = bool(
            re.search(
                r"(target|label|outcome|result|future|post[_\s-]?event|"
                r"after[_\s-]?outcome|prediction|response)",
                str(column),
                flags=re.IGNORECASE,
            )
        )
        exact_target_copy = False
        aligned = dataset[[column, target_column]].dropna()
        if len(aligned) >= 2:
            try:
                exact_target_copy = bool(
                    aligned[column].astype(str).equals(
                        aligned[target_column].astype(str)
                    )
                )
            except (TypeError, ValueError):
                exact_target_copy = False
        reasons = []
        signal_details = []
        if id_name or uniqueness >= 0.98:
            reasons.append("identifier-like/high uniqueness")
        if leakage_name:
            reasons.append("name suggests target or post-outcome information")
        if exact_target_copy:
            reasons.append("values exactly match the target on complete rows")
        if column in feature_columns[:MAX_LEAKAGE_FEATURES]:
            predictive_signal = _univariate_predictive_signal(
                series,
                finite_target,
                feature_name=str(column),
                classification=classification_target,
            )
            if predictive_signal is not None:
                predictive_score, metric = predictive_signal
                suspicious_threshold = 0.98
                if predictive_score >= suspicious_threshold:
                    reasons.append(
                        f"near-perfect univariate prediction ({metric}: "
                        f"{predictive_score:.3f}) on a held-out split"
                    )
                    signal_details.append({
                        "Metric": metric,
                        "Held-out score": round(predictive_score, 4),
                    })
        temporal_signal = _temporal_leakage_signal(
            dataset,
            str(column),
            date_column,
        )
        if temporal_signal is not None:
            reasons.append(
                f"date values occur after {date_column} in "
                f"{temporal_signal['future_share']:.1%} of paired rows"
            )
            signal_details.append({
                "Metric": f"After {date_column}",
                "Held-out score": round(temporal_signal["future_share"], 4),
            })
        if reasons:
            candidate = {
                "Column": str(column),
                "Unique (%)": round(uniqueness * 100, 2),
                "Risk": "; ".join(reasons),
            }
            if signal_details:
                candidate["Signals"] = "; ".join(
                    f"{detail['Metric']}: {detail['Held-out score']}"
                    for detail in signal_details
                )
            candidate_columns.append(candidate)
            warnings.append({
                "Severity": (
                    "High"
                    if exact_target_copy
                    or any("near-perfect" in reason for reason in reasons)
                    or temporal_signal is not None
                    else "Medium"
                ),
                "Area": "Leakage / identifiers",
                "Finding": f"{column}: {'; '.join(reasons)}.",
                "Recommendation": "Review feature availability at prediction time and exclude IDs or post-outcome fields when inappropriate.",
            })

    if split_strategy.startswith("Chronological"):
        if date_column is None:
            warnings.append({
                "Severity": "High",
                "Area": "Validation design",
                "Finding": "Chronological validation was selected without a date column.",
                "Recommendation": "Choose a valid time field and sort before creating a future holdout.",
            })
        else:
            timestamps = pd.to_datetime(dataset[date_column], errors="coerce", utc=True)
            unique_count = int(timestamps.dropna().nunique())
            if unique_count < 2:
                warnings.append({
                    "Severity": "High",
                    "Area": "Validation design",
                    "Finding": "The selected date field has fewer than two distinct valid timestamps.",
                    "Recommendation": "Select a usable time field or choose another validation design.",
                })
    if split_strategy.startswith("Group"):
        if group_column is None:
            warnings.append({
                "Severity": "High",
                "Area": "Validation design",
                "Finding": "Group-based validation was selected without an entity field.",
                "Recommendation": "Select an entity identifier and keep each entity in only one split.",
            })
        else:
            group_count = int(dataset[group_column].nunique(dropna=True))
            group_missing = int(dataset[group_column].isna().sum())
            if group_count < 2:
                warnings.append({
                    "Severity": "High",
                    "Area": "Validation design",
                    "Finding": f"{group_column} has fewer than two non-missing groups.",
                    "Recommendation": "Choose an entity field with enough independent groups.",
                })
            if group_missing:
                warnings.append({
                    "Severity": "Medium",
                    "Area": "Validation design",
                    "Finding": (
                        f"{group_missing:,} row(s) have no {group_column} value, "
                        "so their group assignment is unknown."
                    ),
                    "Recommendation": "Resolve missing entity IDs or define an explicit policy for ungrouped records.",
                })
    elif split_strategy.startswith("Random"):
        warnings.append({
            "Severity": "Low",
            "Area": "Validation design",
            "Finding": "Random splitting assumes rows are independent and similarly distributed.",
            "Recommendation": "Prefer chronological or group-aware validation when rows share time or entities.",
        })

    if len(dataset) < 50:
        warnings.append({
            "Severity": "High",
            "Area": "Sample size",
            "Finding": f"The dataset contains only {len(dataset):,} rows.",
            "Recommendation": "Use repeated or cross-validation estimates with uncertainty; a single holdout may be unstable.",
        })
    elif len(dataset) < 200:
        warnings.append({
            "Severity": "Medium",
            "Area": "Sample size",
            "Finding": f"The dataset contains {len(dataset):,} rows.",
            "Recommendation": "Use repeated validation and report uncertainty around performance metrics.",
        })

    feature_count = max(0, len(dataset.columns) - 1)
    if feature_count and len(dataset) < feature_count:
        warnings.append({
            "Severity": "Medium",
            "Area": "Feature dimensionality",
            "Finding": f"There are {feature_count} candidate features for {len(dataset)} rows.",
            "Recommendation": "Use regularization/feature selection inside cross-validation and guard against overfitting.",
        })
    if split_strategy.startswith("Chronological"):
        validation_plan = (
            f"Order by {date_column}, reserve a trailing future window, and keep "
            "earlier rows for training. Confirm any time gaps and ensure features "
            "are available before each prediction timestamp."
            if date_column
            else "Select a time field, sort chronologically, and reserve a trailing "
            "future window; do not use a random split for a future-prediction goal."
        )
    elif split_strategy.startswith("Group"):
        validation_plan = (
            f"Split on {group_column}; keep all rows from an entity in one fold and "
            "confirm enough independent groups exist."
            if group_column
            else "Select an entity/group field and keep all rows from each entity "
            "in one fold."
        )
    else:
        validation_plan = (
            "Use a stratified random holdout for classification when each class has "
            "enough support; otherwise use an appropriate repeated or cross-validation "
            "design. This assumes rows are independent."
        )
    return {
        "task_type": task_type,
        "target_column": target_column,
        "row_count": int(len(dataset)),
        "target_non_missing": target_non_missing,
        "target_missing": target_missing,
        "target_invalid_numeric": target_invalid_numeric,
        "target_unique_values": target_unique,
        "target_summary": target_summary,
        "feature_count": feature_count,
        "split_strategy": split_strategy,
        "validation_plan": validation_plan,
        "group_column": group_column,
        "group_count": (
            int(dataset[group_column].nunique(dropna=True))
            if split_strategy.startswith("Group") and group_column is not None
            else None
        ),
        "candidate_risks": candidate_columns,
        "warnings": warnings,
    }


def multivariate_anomaly_screen(
    dataset: pd.DataFrame,
    selected_features: list[str] | None = None,
    *,
    contamination: float = 0.02,
) -> dict:
    """Use Isolation Forest on bounded numeric rows; results are review candidates."""
    if not 0.001 <= contamination <= 0.2:
        raise ValueError("Contamination must be between 0.001 and 0.2.")
    numeric_columns = _numeric_columns(dataset)
    requested_features = selected_features or numeric_columns
    unknown = [column for column in requested_features if column not in numeric_columns]
    if unknown:
        raise ValueError(f"Non-numeric or unknown anomaly feature(s): {unknown}")
    if len(requested_features) < 2:
        return {
            "status": "At least two numeric features are required.",
            "feature_count": len(requested_features),
            "anomalies": pd.DataFrame(),
            "scored_rows": 0,
            "sampled": False,
        }
    if len(requested_features) > MAX_ANOMALY_FEATURES:
        raise ValueError(
            f"Select no more than {MAX_ANOMALY_FEATURES} numeric features."
        )

    values = dataset[requested_features].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    eligible = values.notna().any(axis=1)
    values = values.loc[eligible]
    original_positions = np.flatnonzero(eligible.to_numpy())
    variable_columns = [
        column for column in values.columns
        if values[column].nunique(dropna=True) > 1
    ]
    if len(variable_columns) < 2:
        return {
            "status": "At least two non-constant numeric features are required.",
            "feature_count": len(variable_columns),
            "anomalies": pd.DataFrame(),
            "scored_rows": int(len(values)),
            "sampled": False,
        }
    values = values[variable_columns]
    sampled = len(values) > MAX_ANOMALY_ROWS
    if sampled:
        positions = np.linspace(
            0, len(values) - 1, num=MAX_ANOMALY_ROWS, dtype=int
        )
        values = values.iloc[positions]
        original_positions = original_positions[positions]
    if len(values) < 10:
        return {
            "status": "At least ten eligible rows are required for anomaly screening.",
            "feature_count": len(variable_columns),
            "anomalies": pd.DataFrame(),
            "scored_rows": int(len(values)),
            "sampled": sampled,
        }

    imputed = SimpleImputer(strategy="median").fit_transform(values)
    scaled = RobustScaler().fit_transform(imputed)
    detector = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    labels = detector.fit_predict(scaled)
    scores = detector.decision_function(scaled)
    anomaly_mask = labels == -1
    flagged_positions = original_positions[anomaly_mask]
    flagged = dataset.iloc[flagged_positions].copy()
    flagged.insert(0, "Source row (1-based)", flagged_positions + 1)
    flagged.insert(1, "Anomaly score (lower = more unusual)", scores[anomaly_mask])
    flagged = flagged.sort_values(
        "Anomaly score (lower = more unusual)",
        ascending=True,
    ).head(100)
    return {
        "status": "complete",
        "feature_count": len(variable_columns),
        "features_used": list(variable_columns),
        "anomalies": flagged,
        "anomaly_count": int(anomaly_mask.sum()),
        "scored_rows": int(len(values)),
        "sampled": sampled,
        "contamination": float(contamination),
        "score_note": "Lower Isolation Forest decision scores are more unusual; flags are candidates for review, not confirmed errors.",
    }


def cohort_comparison(
    dataset: pd.DataFrame,
    group_column: str,
    group_a: str,
    group_b: str,
) -> dict:
    """Compare feature coverage and distributions between two selected cohorts."""
    if group_column not in dataset.columns:
        raise ValueError(f"Unknown cohort column: {group_column}")
    if group_a == group_b:
        raise ValueError("Choose two different cohort values.")
    labels = dataset[group_column].astype("string")
    mask_a = labels == group_a
    mask_b = labels == group_b
    group_a_frame = dataset.loc[mask_a]
    group_b_frame = dataset.loc[mask_b]
    if group_a_frame.empty or group_b_frame.empty:
        raise ValueError("Both selected cohorts must contain rows.")
    sampled_a = len(group_a_frame) > MAX_COHORT_ROWS_PER_GROUP
    sampled_b = len(group_b_frame) > MAX_COHORT_ROWS_PER_GROUP
    if sampled_a:
        group_a_frame = group_a_frame.sample(
            n=MAX_COHORT_ROWS_PER_GROUP,
            random_state=42,
        )
    if sampled_b:
        group_b_frame = group_b_frame.sample(
            n=MAX_COHORT_ROWS_PER_GROUP,
            random_state=42,
        )

    results = []
    for column in dataset.columns:
        if column == group_column:
            continue
        left = group_a_frame[column]
        right = group_b_frame[column]
        row = {
            "Feature": str(column),
            "A missing (%)": float(left.isna().mean() * 100),
            "B missing (%)": float(right.isna().mean() * 100),
            "Missingness gap (pp)": float(
                (right.isna().mean() - left.isna().mean()) * 100
            ),
            "Metric": None,
            "Shift": None,
            "Details": "",
        }
        if (
            pd.api.types.is_numeric_dtype(dataset[column].dtype)
            and not pd.api.types.is_bool_dtype(dataset[column].dtype)
            and not pd.api.types.is_complex_dtype(dataset[column].dtype)
        ):
            left_values = pd.to_numeric(left, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            right_values = pd.to_numeric(right, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).dropna()
            if len(left_values) >= 2 and len(right_values) >= 2:
                pooled_std = float(np.sqrt(
                    (
                        (len(left_values) - 1) * left_values.var(ddof=1)
                        + (len(right_values) - 1) * right_values.var(ddof=1)
                    )
                    / (len(left_values) + len(right_values) - 2)
                ))
                if pooled_std > 0:
                    shift = float((right_values.mean() - left_values.mean()) / pooled_std)
                    row["Metric"] = "Standardized mean difference (B - A)"
                    row["Shift"] = shift
                    row["Details"] = (
                        f"A n={len(left_values):,}, mean={left_values.mean():.4g}; "
                        f"B n={len(right_values):,}, mean={right_values.mean():.4g}"
                    )
                else:
                    row["Details"] = "No pooled numeric variance; standardized difference is undefined."
            else:
                row["Details"] = "Insufficient non-missing numeric observations."
        elif (
            pd.api.types.is_object_dtype(dataset[column].dtype)
            or pd.api.types.is_string_dtype(dataset[column].dtype)
            or isinstance(dataset[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dataset[column].dtype)
        ):
            left_counts = left.dropna().astype(str).value_counts(normalize=True)
            right_counts = right.dropna().astype(str).value_counts(normalize=True)
            categories = left_counts.index.union(right_counts.index)
            left_share = left_counts.reindex(categories, fill_value=0)
            right_share = right_counts.reindex(categories, fill_value=0)
            tvd = float((left_share - right_share).abs().sum() / 2)
            top_category_value = (
                (right_share - left_share).abs().idxmax()
                if not categories.empty
                else ""
            )
            top_category = str(top_category_value)
            row["Metric"] = "Total variation distance (0-1)"
            row["Shift"] = tvd
            row["Details"] = (
                f"Top changing category: {top_category}; "
                f"A n={int(left.notna().sum()):,}, B n={int(right.notna().sum()):,}"
            )
        results.append(row)

    return {
        "group_column": group_column,
        "group_a": group_a,
        "group_b": group_b,
        "group_a_rows": int(mask_a.sum()),
        "group_b_rows": int(mask_b.sum()),
        "group_a_sampled": sampled_a,
        "group_b_sampled": sampled_b,
        "comparisons": pd.DataFrame(results),
        "warning": (
            "This compares the selected cohorts only. It cannot establish population "
            "representativeness without an external reference population or known "
            "expected proportions."
        ),
    }
