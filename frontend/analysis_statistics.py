"""Statistical feature screening for the Streamlit analysis workflow."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


MAX_ROWS_PER_TEST = 10_000
MAX_CATEGORIES_PER_TEST = 50


def _is_numeric(series: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
        and not pd.api.types.is_complex_dtype(series.dtype)
    )


def _is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _sample_pairs(pair: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    if len(pair) <= MAX_ROWS_PER_TEST:
        return pair, False
    return pair.sample(n=MAX_ROWS_PER_TEST, random_state=42), True


def _kruskal_test(values: pd.Series, groups: pd.Series) -> tuple[float, float, int, str]:
    paired = pd.DataFrame({"value": values, "group": groups}).dropna()
    grouped_values = [
        group["value"].to_numpy(dtype=float)
        for _, group in paired.groupby("group", observed=True, sort=False)
    ]
    if len(grouped_values) < 2:
        raise ValueError("At least two non-empty groups are required.")
    if any(len(group) < 2 for group in grouped_values):
        raise ValueError("Each group must contain at least two observations.")
    if all(np.all(group == grouped_values[0][0]) for group in grouped_values):
        raise ValueError("All compared values are identical.")
    statistic, p_value = stats.kruskal(*grouped_values)
    observations = sum(len(group) for group in grouped_values)
    group_count = len(grouped_values)
    denominator = observations - group_count
    effect_size = (
        max(0.0, min(1.0, (float(statistic) - group_count + 1) / denominator))
        if denominator > 0
        else 0.0
    )
    return float(p_value), effect_size, observations, f"{group_count} groups"


def _corrected_cramers_v(contingency: pd.DataFrame) -> float | None:
    observed = contingency.to_numpy(dtype=float)
    sample_count = observed.sum()
    row_count, column_count = observed.shape
    denominator = sample_count * min(row_count - 1, column_count - 1)
    if denominator <= 0:
        return None
    chi_squared = float(stats.chi2_contingency(observed, correction=False)[0])
    phi_squared = chi_squared / sample_count
    corrected_phi_squared = max(
        0.0,
        phi_squared - ((column_count - 1) * (row_count - 1)) / (sample_count - 1),
    ) if sample_count > 1 else 0.0
    corrected_rows = row_count - ((row_count - 1) ** 2) / (sample_count - 1)
    corrected_columns = column_count - ((column_count - 1) ** 2) / (sample_count - 1)
    corrected_denominator = min(corrected_rows - 1, corrected_columns - 1)
    if corrected_denominator <= 0:
        return 0.0
    return float(np.sqrt(corrected_phi_squared / corrected_denominator))


def screen_target_associations(
    dataset: pd.DataFrame,
    target_column: str,
    *,
    max_categories: int = MAX_CATEGORIES_PER_TEST,
) -> list[dict]:
    """Screen feature/target associations, correcting tested p-values with BH-FDR."""
    if target_column not in dataset.columns:
        raise ValueError(f"Unknown target column: {target_column}")
    if max_categories < 2:
        raise ValueError("max_categories must be at least 2.")

    target = dataset[target_column]
    target_is_numeric = _is_numeric(target)
    if not target_is_numeric and not _is_categorical(target):
        return [{
            "Feature": target_column,
            "Test": "Not tested",
            "Effect metric": None,
            "Effect size": None,
            "P-value": None,
            "FDR q-value": None,
            "Observations": 0,
            "Status": "Target type is not supported; choose a numeric or categorical field.",
        }]

    target_cardinality = target.nunique(dropna=True)
    if not target_is_numeric and target_cardinality > max_categories:
        return [{
            "Feature": target_column,
            "Test": "Not tested",
            "Effect metric": None,
            "Effect size": None,
            "P-value": None,
            "FDR q-value": None,
            "Observations": int(target.notna().sum()),
            "Status": (
                f"Target has {target_cardinality} categories; reduce/confirm the "
                f"target levels (limit {max_categories}) before inferential screening."
            ),
        }]

    results = []
    tested_indices = []
    for feature_column in dataset.columns:
        if feature_column == target_column:
            continue
        feature = dataset[feature_column]
        result = {
            "Feature": str(feature_column),
            "Test": "Not tested",
            "Effect metric": None,
            "Effect size": None,
            "P-value": None,
            "FDR q-value": None,
            "Observations": 0,
            "Status": "",
            "_p_value": None,
        }
        feature_is_numeric = _is_numeric(feature)
        feature_is_categorical = _is_categorical(feature)

        if not (feature_is_numeric or feature_is_categorical):
            result["Status"] = "Unsupported feature type."
        elif not target_is_numeric and not feature_is_numeric and not feature_is_categorical:
            result["Status"] = "Unsupported feature type."
        elif feature_is_categorical and feature.nunique(dropna=True) > max_categories:
            result["Status"] = (
                f"Feature has more than {max_categories} categories; not tested "
                "to avoid unreliable/high-cost contingency analysis."
            )
        else:
            pair = pd.DataFrame({
                "target": target,
                "feature": feature,
            }).replace([np.inf, -np.inf], np.nan).dropna()
            pair, was_sampled = _sample_pairs(pair)
            result["Observations"] = int(len(pair))
            sampling_note = (
                f"Deterministic sample of {MAX_ROWS_PER_TEST:,} paired rows."
                if was_sampled
                else ""
            )
            try:
                if target_is_numeric and feature_is_numeric:
                    if len(pair) < 3:
                        raise ValueError("At least three complete numeric pairs are required.")
                    coefficient, p_value = stats.spearmanr(
                        pair["feature"].to_numpy(dtype=float),
                        pair["target"].to_numpy(dtype=float),
                    )
                    if not np.isfinite(coefficient) or not np.isfinite(p_value):
                        raise ValueError("A rank correlation could not be estimated.")
                    result["Test"] = "Spearman rank correlation"
                    result["Effect metric"] = "Spearman's rho"
                    result["Effect size"] = float(coefficient)
                    result["_p_value"] = float(p_value)
                    result["Status"] = sampling_note
                elif target_is_numeric and feature_is_categorical:
                    if pair["feature"].nunique() > max_categories:
                        raise ValueError(
                            f"Paired data contains more than {max_categories} groups."
                        )
                    p_value, effect_size, observations, group_note = _kruskal_test(
                        pair["target"], pair["feature"]
                    )
                    result["Test"] = "Kruskal-Wallis"
                    result["Effect metric"] = "Epsilon-squared"
                    result["Effect size"] = effect_size
                    result["_p_value"] = p_value
                    result["Observations"] = observations
                    result["Status"] = "; ".join(
                        item for item in (group_note, sampling_note) if item
                    )
                elif not target_is_numeric and feature_is_numeric:
                    p_value, effect_size, observations, group_note = _kruskal_test(
                        pair["feature"], pair["target"]
                    )
                    result["Test"] = "Kruskal-Wallis"
                    result["Effect metric"] = "Epsilon-squared"
                    result["Effect size"] = effect_size
                    result["_p_value"] = p_value
                    result["Observations"] = observations
                    result["Status"] = "; ".join(
                        item for item in (group_note, sampling_note) if item
                    )
                else:
                    contingency = pd.crosstab(pair["feature"], pair["target"])
                    if min(contingency.shape) < 2:
                        raise ValueError("At least two levels per field are required.")
                    if max(contingency.shape) > max_categories:
                        raise ValueError(
                            f"Paired data exceeds the {max_categories}-level category limit."
                        )
                    chi_squared, chi_p_value, _, expected = stats.chi2_contingency(
                        contingency.to_numpy(),
                        correction=False,
                    )
                    if (
                        contingency.shape == (2, 2)
                        and (expected < 5).any()
                    ):
                        _, p_value = stats.fisher_exact(contingency.to_numpy())
                        test_name = "Fisher exact test"
                    else:
                        p_value = chi_p_value
                        test_name = "Chi-square test of independence"
                    result["Test"] = test_name
                    result["Effect metric"] = "Bias-corrected Cramer's V"
                    result["Effect size"] = _corrected_cramers_v(contingency)
                    result["_p_value"] = float(p_value)
                    low_expected = int((expected < 5).sum())
                    status_parts = [sampling_note] if sampling_note else []
                    if low_expected and test_name.startswith("Chi-square"):
                        status_parts.append(
                            f"{low_expected} expected cell(s) below 5; chi-square "
                            "approximation may be unreliable."
                        )
                    result["Status"] = "; ".join(status_parts)
            except (ValueError, TypeError, FloatingPointError) as error:
                result["Status"] = str(error)

        results.append(result)
        if result["_p_value"] is not None:
            tested_indices.append(len(results) - 1)

    if tested_indices:
        p_values = [results[index]["_p_value"] for index in tested_indices]
        _, adjusted, _, _ = multipletests(p_values, method="fdr_bh")
        for index, q_value in zip(tested_indices, adjusted):
            results[index]["P-value"] = results[index].pop("_p_value")
            results[index]["FDR q-value"] = float(q_value)
    for result in results:
        result.pop("_p_value", None)
    results.sort(
        key=lambda item: (
            item["FDR q-value"] is None,
            item["FDR q-value"] if item["FDR q-value"] is not None else 1.0,
        )
    )
    return results
