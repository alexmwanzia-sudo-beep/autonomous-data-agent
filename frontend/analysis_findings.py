"""Collect privacy-filtered, aggregate findings for the final Analysis step."""

import math
from collections.abc import Mapping

import pandas as pd

from analysis_semantics import build_column_meaning_findings
from post_analysis_diagnostics import build_post_analysis_diagnostics


MAX_DYNAMIC_FINDINGS = 100


def _finite_number(value: object) -> float | int | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return int(numeric) if numeric.is_integer() else numeric


def _signature_matches(
    state: Mapping,
    result_key: str,
    signature_key: str,
    dataset_signature: object,
) -> bool:
    if result_key not in state:
        return False
    signature = state.get(signature_key)
    if isinstance(signature, tuple):
        return bool(signature) and signature[0] == dataset_signature
    return signature == dataset_signature


def collect_analysis_findings(
    profile: dict,
    dataset: pd.DataFrame,
    state: Mapping,
    sensitive_columns: set[str] | None = None,
) -> list[dict]:
    """Combine profile signals and completed analyses without exporting row data."""
    if not isinstance(profile, dict):
        raise TypeError("Dynamic analysis requires a structured data profile.")
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("Dynamic analysis requires a pandas DataFrame.")
    if not isinstance(state, Mapping):
        raise TypeError("Analysis results must be provided as a mapping.")

    excluded = set(sensitive_columns or ())
    dataset_signature = state.get("dataset_signature")
    findings = []
    seen_ids = set()

    def add(
        identity: str,
        source: str,
        columns: list[str],
        finding: str,
        evidence: dict,
        interestingness: float,
        next_check: str,
    ) -> None:
        normalized_columns = list(dict.fromkeys(
            name for name in columns
            if isinstance(name, str) and name and name not in excluded
        ))
        if any(isinstance(name, str) and name in excluded for name in columns):
            return
        if not identity or identity in seen_ids:
            return
        seen_ids.add(identity)
        findings.append({
            "id": identity[:160],
            "source": source[:80],
            "columns": normalized_columns[:5],
            "finding": finding[:500],
            "evidence": evidence,
            "interestingness": max(0.0, min(100.0, interestingness)),
            "suggested_next_check": next_check[:500],
        })

    for diagnostic in build_post_analysis_diagnostics(profile):
        columns = diagnostic.get("columns", [])
        if not isinstance(columns, list):
            columns = []
        severity_score = {
            "Critical": 95.0,
            "High": 80.0,
            "Medium": 60.0,
            "Low": 40.0,
        }.get(diagnostic.get("severity"), 50.0)
        add(
            diagnostic["id"],
            diagnostic["source"],
            columns,
            diagnostic["title"],
            {
                "signal": diagnostic["signal"],
                "category": diagnostic["category"],
                "severity": diagnostic["severity"],
            },
            severity_score,
            diagnostic["next_step"],
        )

    for semantic in build_column_meaning_findings(dataset):
        evidence = semantic.get("evidence", {})
        columns = semantic.get("columns", [])
        add(
            semantic["id"],
            "Column meaning",
            columns,
            semantic["signal"],
            {
                "matching_values": evidence.get("matching_values"),
                "non_missing_values": evidence.get("non_missing_values"),
                "coverage_percent": evidence.get("coverage_percent"),
                "detail": evidence.get("detail", ""),
            },
            float(semantic.get("interestingness", 0)),
            semantic.get("suggested_next_check", ""),
        )

    numeric_stats = profile.get("numeric_stats", {})
    if isinstance(numeric_stats, dict):
        for column, stats in numeric_stats.items():
            if column in excluded or not isinstance(stats, dict):
                continue
            skewness = _finite_number(stats.get("skewness"))
            if skewness is not None and abs(skewness) >= 1.5:
                add(
                    f"numeric_skew:{column}",
                    "Numeric diagnostics",
                    [str(column)],
                    "Strongly skewed numeric distribution",
                    {
                        "skewness": skewness,
                        "mean": _finite_number(stats.get("mean")),
                        "median": _finite_number(stats.get("median")),
                        "valid_count": _finite_number(stats.get("valid_count")),
                    },
                    min(100.0, 50.0 + abs(skewness) * 10),
                    "Compare robust summaries and consider a domain-appropriate transformation before modeling.",
                )
            kurtosis = _finite_number(stats.get("kurtosis"))
            if kurtosis is not None and kurtosis >= 3:
                add(
                    f"numeric_kurtosis:{column}",
                    "Numeric diagnostics",
                    [str(column)],
                    "Heavy-tailed numeric distribution",
                    {
                        "excess_kurtosis": kurtosis,
                        "valid_count": _finite_number(stats.get("valid_count")),
                    },
                    min(100.0, 50.0 + kurtosis * 5),
                    "Inspect the distribution and verify extreme observations against domain expectations.",
                )
            zero_percentage = _finite_number(stats.get("zero_percentage"))
            if zero_percentage is not None and zero_percentage >= 50:
                add(
                    f"numeric_zero_inflation:{column}",
                    "Numeric diagnostics",
                    [str(column)],
                    "Many observed numeric values are zero",
                    {
                        "zero_percentage": zero_percentage,
                        "valid_count": _finite_number(stats.get("valid_count")),
                    },
                    zero_percentage,
                    "Confirm whether zero means a real measured value, a placeholder, or an unrecorded event.",
                )

    categorical_stats = profile.get("categorical_stats", {})
    if isinstance(categorical_stats, dict):
        for column, stats in categorical_stats.items():
            if column in excluded or not isinstance(stats, dict):
                continue
            top_values = stats.get("top_values", [])
            if not isinstance(top_values, list) or not top_values:
                continue
            shares = [
                    _finite_number(item.get("percentage_of_non_missing"))
                    for item in top_values
                    if isinstance(item, dict)
            ]
            valid_shares = [share for share in shares if share is not None]
            top_share = max(valid_shares) if valid_shares else None
            if top_share is not None and top_share >= 80:
                add(
                    f"category_concentration:{column}",
                    "Categorical features",
                    [str(column)],
                    "One category dominates the observed values",
                    {
                        "largest_category_share_percent": top_share,
                        "distinct_categories": _finite_number(stats.get("cardinality")),
                        "missing_count": _finite_number(stats.get("missing_count")),
                    },
                    top_share,
                    "Check whether the category balance matches the population and collection process you expect.",
                )

    if _signature_matches(
        state,
        "statistical_screen_results",
        "statistical_screen_result_signature",
        dataset_signature,
    ):
        target = state.get("statistical_screen_result_target")
        results = state.get("statistical_screen_results", [])
        if isinstance(target, str) and isinstance(results, list):
            for result in results:
                if not isinstance(result, dict):
                    continue
                feature = result.get("Feature")
                q_value = _finite_number(result.get("FDR q-value"))
                if not isinstance(feature, str) or q_value is None:
                    continue
                add(
                    f"target_screen:{feature}:{target}",
                    "Target screening",
                    [feature, target],
                    "Exploratory feature-to-target association was tested",
                    {
                        "test": str(result.get("Test", ""))[:100],
                        "effect_metric": str(result.get("Effect metric", ""))[:100],
                        "effect_size": _finite_number(result.get("Effect size")),
                        "p_value": _finite_number(result.get("P-value")),
                        "fdr_q_value": q_value,
                        "observations": _finite_number(result.get("Observations")),
                    },
                    (1 - q_value) * 100,
                    "Interpret effect size and uncertainty in context; validate the association on appropriate data before using it.",
                )

    if _signature_matches(
        state,
        "conditional_target_map",
        "conditional_target_map_signature",
        dataset_signature,
    ):
        result = state.get("conditional_target_map")
        if isinstance(result, dict):
            target = result.get("target")
            for item in result.get("results", []):
                if not isinstance(item, dict):
                    continue
                feature = item.get("Feature")
                q_value = _finite_number(item.get("FDR q-value"))
                if not isinstance(feature, str) or q_value is None or not isinstance(target, str):
                    continue
                add(
                    f"conditional_association:{feature}:{target}",
                    "Conditional relationships",
                    [feature, target],
                    "Adjusted feature-to-target association was tested",
                    {
                        "test": str(item.get("Test", ""))[:100],
                        "effect_metric": str(item.get("Effect metric", ""))[:100],
                        "effect_size": _finite_number(item.get("Effect size")),
                        "fdr_q_value": q_value,
                        "observations": _finite_number(item.get("Observations")),
                    },
                    (1 - q_value) * 100,
                    "Treat this as a conditional association, not a causal effect; review model assumptions and omitted factors.",
                )

    if _signature_matches(
        state,
        "readiness_report",
        "readiness_signature",
        dataset_signature,
    ):
        report = state.get("readiness_report")
        if isinstance(report, dict):
            target = report.get("target_column")
            for index, warning in enumerate(report.get("warnings", [])):
                if not isinstance(warning, dict):
                    continue
                message = str(warning.get("Finding", ""))
                recommendation = str(warning.get("Recommendation", ""))
                if any(name in message or name in recommendation for name in excluded):
                    continue
                add(
                    f"readiness_warning:{index}:{target}",
                    "Model readiness",
                    [target] if isinstance(target, str) else [],
                    "Model-readiness review raised a concern",
                    {
                        "severity": str(warning.get("Severity", ""))[:40],
                        "area": str(warning.get("Area", ""))[:100],
                        "finding": message[:400],
                        "recommendation": recommendation[:400],
                    },
                    80.0 if warning.get("Severity") in {"Critical", "High"} else 55.0,
                    "Confirm the concern against the intended prediction time and validation design.",
                )

    if _signature_matches(
        state,
        "anomaly_result",
        "anomaly_signature",
        dataset_signature,
    ):
        result = state.get("anomaly_result")
        if isinstance(result, dict) and result.get("status") == "complete":
            features = result.get("features_used", [])
            if isinstance(features, list) and all(
                isinstance(name, str) and name not in excluded for name in features
            ):
                scored = _finite_number(result.get("scored_rows")) or 0
                anomaly_count = _finite_number(result.get("anomaly_count")) or 0
                add(
                    "multivariate_anomaly_screen",
                    "Anomalies",
                    features,
                    "Multivariate anomaly screen flagged candidate records",
                    {
                        "flagged_count": anomaly_count,
                        "scored_rows": scored,
                        "flagged_share_percent": (
                            round(anomaly_count / scored * 100, 2) if scored else 0
                        ),
                        "feature_count": _finite_number(result.get("feature_count")),
                        "sampled": bool(result.get("sampled")),
                    },
                    min(100.0, 50.0 + (anomaly_count / scored * 100 if scored else 0)),
                    "Review flagged cases against source records and domain rules; anomaly flags are not confirmed errors.",
                )

    if _signature_matches(
        state,
        "cohort_result",
        "cohort_signature",
        dataset_signature,
    ):
        result = state.get("cohort_result")
        if (
            isinstance(result, dict)
            and result.get("group_a_rows", 0) >= 5
            and result.get("group_b_rows", 0) >= 5
        ):
            group_column = result.get("group_column")
            comparisons = result.get("comparisons")
            if (
                isinstance(group_column, str)
                and group_column not in excluded
                and isinstance(comparisons, pd.DataFrame)
            ):
                safe_comparisons = comparisons.loc[
                    ~comparisons["Feature"].isin(excluded)
                ].copy()
                if not safe_comparisons.empty:
                    safe_comparisons["_shift"] = pd.to_numeric(
                        safe_comparisons["Shift"], errors="coerce"
                    ).abs()
                    safe_comparisons["_missing_gap"] = pd.to_numeric(
                        safe_comparisons["Missingness gap (pp)"], errors="coerce"
                    ).abs()
                    for _, item in safe_comparisons.nlargest(5, "_shift").iterrows():
                        feature = str(item["Feature"])
                        shift = _finite_number(item.get("Shift"))
                        missing_gap = _finite_number(item.get("Missingness gap (pp)"))
                        add(
                            f"cohort_difference:{group_column}:{feature}",
                            "Cohort comparison",
                            [group_column, feature],
                            "Selected cohorts differ on an observed feature",
                            {
                                "metric": str(item.get("Metric", ""))[:100],
                                "shift": shift,
                                "missingness_gap_percentage_points": missing_gap,
                                "group_a_rows": int(result["group_a_rows"]),
                                "group_b_rows": int(result["group_b_rows"]),
                            },
                            min(100.0, abs(shift or 0) * 50 + abs(missing_gap or 0)),
                            "Check whether the group difference reflects collection coverage or a meaningful population difference.",
                        )

    if _signature_matches(
        state,
        "analysis_time_series_result",
        "analysis_time_series_signature",
        dataset_signature,
    ):
        result = state.get("analysis_time_series_result")
        if isinstance(result, dict):
            columns = result.get("columns", [])
            if (
                isinstance(columns, list)
                and all(isinstance(name, str) and name not in excluded for name in columns)
            ):
                trend = result.get("trend", {})
                if isinstance(trend, dict) and trend.get("status") == "complete":
                    p_value = _finite_number(trend.get("p_value"))
                    add(
                        "time_series_trend",
                        "Time & target",
                        columns,
                        "A monotonic trend was estimated across time periods",
                        {
                            "metric": str(result.get("metric", ""))[:100],
                            "frequency": str(result.get("frequency", ""))[:40],
                            "observations": _finite_number(result.get("observations")),
                            "slope_per_period": _finite_number(
                                trend.get("slope_per_period")
                            ),
                            "kendall_tau": _finite_number(trend.get("kendall_tau")),
                            "p_value": p_value,
                            "period_count": _finite_number(trend.get("period_count")),
                        },
                        (1 - p_value) * 100 if p_value is not None else 50,
                        "Review the time window, serial dependence, and possible breaks before interpreting this as a persistent trend.",
                    )

                drift = result.get("numeric_drift", {})
                if isinstance(drift, dict) and drift.get("status") == "complete":
                    p_value = _finite_number(drift.get("p_value"))
                    add(
                        "time_series_numeric_drift",
                        "Time & target",
                        columns,
                        "The early and late time windows differ on the selected numeric measure",
                        {
                            "metric": str(result.get("metric", ""))[:100],
                            "test": str(drift.get("test", ""))[:100],
                            "effect_metric": str(drift.get("effect_metric", ""))[:100],
                            "effect_size": _finite_number(drift.get("effect_size")),
                            "p_value": p_value,
                            "early_count": _finite_number(drift.get("early_count")),
                            "late_count": _finite_number(drift.get("late_count")),
                            "early_median": _finite_number(drift.get("early_median")),
                            "late_median": _finite_number(drift.get("late_median")),
                        },
                        (1 - p_value) * 100 if p_value is not None else 50,
                        "Check whether the windows reflect comparable coverage and whether a change point or external event could explain the difference.",
                    )

                seasonality = result.get("seasonality", {})
                if isinstance(seasonality, dict):
                    for period, summary in seasonality.items():
                        if not isinstance(summary, dict) or summary.get("status") != "complete":
                            continue
                        p_value = _finite_number(summary.get("p_value"))
                        add(
                            f"time_series_seasonality:{period}",
                            "Time & target",
                            columns,
                            f"Values differ across {str(period).replace('_', ' ')} groups",
                            {
                                "metric": str(result.get("metric", ""))[:100],
                                "period": str(period)[:40],
                                "test": str(summary.get("test", ""))[:100],
                                "effect_size": _finite_number(
                                    summary.get("effect_size")
                                ),
                                "p_value": p_value,
                                "group_count": _finite_number(
                                    summary.get("group_count")
                                ),
                                "observations": _finite_number(
                                    summary.get("observations")
                                ),
                            },
                            (1 - p_value) * 100 if p_value is not None else 50,
                            "Confirm that repeated calendar cycles are available and that the observed difference is practically meaningful.",
                        )

                category_drift = result.get("categorical_drift", {})
                if (
                    isinstance(category_drift, dict)
                    and category_drift.get("status") == "complete"
                ):
                    p_value = _finite_number(category_drift.get("p_value"))
                    add(
                        "time_series_category_drift",
                        "Time & target",
                        columns,
                        "The selected category distribution differs between early and late periods",
                        {
                            "test": str(category_drift.get("test", ""))[:100],
                            "effect_metric": str(
                                category_drift.get("effect_metric", "")
                            )[:100],
                            "effect_size": _finite_number(
                                category_drift.get("effect_size")
                            ),
                            "p_value": p_value,
                            "early_count": _finite_number(
                                category_drift.get("early_count")
                            ),
                            "late_count": _finite_number(
                                category_drift.get("late_count")
                            ),
                            "low_expected_cells": _finite_number(
                                category_drift.get("low_expected_cells")
                            ),
                        },
                        (1 - p_value) * 100 if p_value is not None else 50,
                        "Check category coverage and expected cell counts before interpreting the distribution shift.",
                    )

    if _signature_matches(
        state,
        "business_validation_findings",
        "business_validation_signature",
        dataset_signature,
    ):
        rule_findings = state.get("business_validation_findings", [])
        if isinstance(rule_findings, list):
            for index, item in enumerate(rule_findings):
                if not isinstance(item, dict):
                    continue
                columns = [
                    name.strip()
                    for name in str(item.get("Column(s)", "")).split(",")
                    if name.strip()
                ]
                add(
                    f"business_validation:{index}:{item.get('Rule', '')}",
                    "Business validation",
                    columns,
                    "A user-defined validation rule was violated",
                    {
                        "rule": str(item.get("Rule", ""))[:100],
                        "affected_rows": _finite_number(item.get("Affected rows")),
                        "affected_percent": _finite_number(item.get("Affected (%)")),
                    },
                    80.0,
                    "Review the configured rule and confirm it reflects an agreed business requirement.",
                )

    result_scope = (
        dataset_signature,
        tuple(sorted(excluded)),
    )
    run_results = state.get("dynamic_analysis_results", {})
    if (
        state.get("dynamic_analysis_results_scope") == result_scope
        and isinstance(run_results, Mapping)
    ):
        for analysis_id, result in run_results.items():
            if (
                not isinstance(analysis_id, str)
                or not isinstance(result, dict)
                or result.get("status") != "complete"
            ):
                continue
            columns = result.get("columns", [])
            evidence = result.get("evidence", {})
            if (
                not isinstance(columns, list)
                or not isinstance(evidence, dict)
                or any(not isinstance(value, (str, int, float, bool)) and value is not None
                       for value in evidence.values())
            ):
                continue
            add(
                f"executed_follow_up:{analysis_id}",
                f"Executed {str(result.get('analysis_type', 'follow-up'))[:80]}",
                columns,
                str(result.get("finding", "A suggested analysis was executed.")),
                evidence,
                75.0,
                "Use the aggregate result to choose and validate the next analysis.",
            )

    if not findings:
        missing_cells = int(dataset.isna().to_numpy().sum())
        total_cells = int(dataset.size)
        add(
            "dataset_overview",
            "Dataset profile",
            [],
            "No additional issue signals were recorded in the completed analyses",
            {
                "rows": int(len(dataset)),
                "columns": int(len(dataset.columns)),
                "missing_cells": missing_cells,
                "total_cells": total_cells,
                "exact_duplicate_rows": int(dataset.duplicated().sum()),
            },
            25.0,
            "Choose a target, group, or time field and run the relevant analysis before requesting a deeper synthesis.",
        )

    findings.sort(key=lambda item: (-item["interestingness"], item["id"]))
    return findings[:MAX_DYNAMIC_FINDINGS]
