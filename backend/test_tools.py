import json

import numpy as np
import pandas as pd

from tools import DataProfiler


def test_full_profile_contains_required_sections_and_is_json_serializable():
    frame = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "constant": ["same", "same", "same", "same"],
        "mostly_same": ["x", "x", "x", "other"],
        "amount": [0.0, 1.0, 2.0, 100.0],
        "amount_copy": [0.0, 2.0, 4.0, 200.0],
        "label": [" Yes", "Yes ", "No", "No"],
        "currency": ["$1,000", "$2,000", "$3,000", None],
        "flag": ["Y", "N", "Y", "N"],
        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
    })

    profile = DataProfiler().run_full_profile(frame)

    assert set(profile) == {
        "metadata",
        "data_quality",
        "numeric_stats",
        "categorical_stats",
        "boolean_stats",
        "datetime_stats",
        "semantic_inference",
        "feature_dynamics",
    }
    assert profile["metadata"]["row_count"] == 4
    assert profile["metadata"]["column_count"] == 9
    assert profile["data_quality"]["duplicate_row_count"] == 0
    assert profile["data_quality"]["zero_variance_columns"] == ["constant"]
    assert profile["data_quality"]["primary_key_candidates"] == [
        "id",
        "amount",
        "amount_copy",
    ]
    assert profile["data_quality"]["all_missing_columns"] == []
    assert profile["numeric_stats"]["amount"]["outlier_count"] == 1
    assert profile["numeric_stats"]["amount"]["zero_percentage"] == 25.0
    assert profile["categorical_stats"]["label"]["has_whitespace_anomalies"] is True
    assert profile["semantic_inference"]["hidden_numerics"] == ["currency"]
    assert profile["semantic_inference"]["hidden_booleans"] == [
        "mostly_same",
        "label",
        "flag",
    ]
    assert profile["semantic_inference"]["hidden_datetimes"] == ["date"]
    assert profile["feature_dynamics"]["high_correlation_pairs"][0]["correlation"] > 0.85
    assert profile["data_quality"]["quality_finding_counts"]["low"] > 0
    assert any(
        finding["rule"] == "surrounding_whitespace"
        for finding in profile["data_quality"]["quality_findings"]
    )
    json.dumps(profile, allow_nan=False)


def test_quality_findings_apply_documented_completeness_severity_thresholds():
    frame = pd.DataFrame({
        "critical_missing": [None] * 50 + list(range(50)),
        "high_missing": [None] * 20 + list(range(80)),
        "medium_missing": [None] * 5 + list(range(95)),
        "low_missing": [None] + list(range(99)),
    })

    quality = DataProfiler().run_full_profile(frame)["data_quality"]
    findings = {
        finding["column"]: finding
        for finding in quality["quality_findings"]
        if finding["rule"] == "missing_values"
    }

    assert findings["critical_missing"]["severity"] == "critical"
    assert findings["high_missing"]["severity"] == "high"
    assert findings["medium_missing"]["severity"] == "medium"
    assert findings["low_missing"]["severity"] == "low"
    assert quality["quality_assessment_notes"]


def test_profile_handles_empty_data_and_non_finite_numeric_values():
    frame = pd.DataFrame({
        "empty": pd.Series([pd.NA, pd.NA], dtype="object"),
        "numbers": [np.inf, -np.inf],
    })

    profile = DataProfiler().run_full_profile(frame)

    assert profile["data_quality"]["missingness"]["empty"] == {
        "count": 2,
        "percentage": 100.0,
    }
    assert profile["numeric_stats"]["numbers"]["mean"] is None
    assert profile["numeric_stats"]["numbers"]["zero_percentage"] is None
    json.dumps(profile, allow_nan=False)


def test_empty_dataframe_returns_valid_profile():
    profile = DataProfiler().run_full_profile(pd.DataFrame())

    assert profile["metadata"]["row_count"] == 0
    assert profile["metadata"]["column_count"] == 0
    assert profile["data_quality"]["duplicate_row_count"] == 0
    json.dumps(profile, allow_nan=False)


def test_duplicate_column_names_are_preserved_with_stable_keys():
    frame = pd.DataFrame(
        [[1, 10], [2, 20], [3, 30]],
        columns=["value", "value"],
    )

    profile = DataProfiler().run_full_profile(frame)

    assert profile["metadata"]["dtypes"] == {
        "value [column 1]": "int64",
        "value [column 2]": "int64",
    }
    assert set(profile["numeric_stats"]) == {
        "value [column 1]",
        "value [column 2]",
    }
    json.dumps(profile, allow_nan=False)


def test_profiles_categorical_boolean_datetime_and_dirty_semantic_values():
    frame = pd.DataFrame({
        "category": pd.Series(["red", "blue", "red"], dtype="category"),
        "native_bool": [True, False, True],
        "native_date": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
        "mixed_types": pd.Series([1, "2", None], dtype="object"),
        "locale_amount": ["€1.234,50", "€2.000,00", "bad"],
        "mostly_dates": ["2024-01-01", "not-a-date", "2024-01-03"],
        "all_missing": [None, None, None],
    })

    profile = DataProfiler().run_full_profile(frame)

    assert profile["categorical_stats"]["category"]["cardinality"] == 2
    assert profile["boolean_stats"]["native_bool"]["true_count"] == 2
    assert profile["datetime_stats"]["native_date"]["valid_count"] == 2
    assert profile["data_quality"]["all_missing_columns"] == ["all_missing"]
    assert profile["data_quality"]["mixed_type_columns"] == [
        {"column": "mixed_types", "types": ["int (1)", "str (1)"]}
    ]
    assert "locale_amount" in profile["semantic_inference"]["hidden_numerics"]
    assert profile["semantic_inference"]["detection_details"]["mostly_dates"][
        "datetime"
    ]["parseable_ratio"] == 2 / 3
    json.dumps(profile, allow_nan=False)


def test_correlation_work_is_bounded_and_reports_sampling():
    frame = pd.DataFrame({
        "first": range(20),
        "second": [value * 2 for value in range(20)],
        "third": [value * 3 for value in range(20)],
    })

    dynamics = DataProfiler(
        correlation_max_columns=2,
        correlation_sample_size=5,
    ).run_full_profile(frame)["feature_dynamics"]

    assert dynamics["columns_profiled"] == 2
    assert dynamics["columns_omitted"] == 1
    assert dynamics["rows_sampled"] == 5
    assert dynamics["was_sampled"] is True
    assert dynamics["high_correlation_pairs"][0]["pair_count"] == 5


def test_correlation_detection_includes_strong_negative_relationships():
    frame = pd.DataFrame({
        "increasing": range(10),
        "decreasing": range(9, -1, -1),
    })

    pairs = DataProfiler().run_full_profile(frame)["feature_dynamics"][
        "high_correlation_pairs"
    ]

    assert len(pairs) == 1
    assert pairs[0]["correlation"] < -0.99


def test_profiler_rejects_invalid_correlation_limits():
    import pytest

    with pytest.raises(ValueError):
        DataProfiler(correlation_max_columns=1)


def test_nullable_numeric_dtypes_and_locale_currency_codes_are_supported():
    frame = pd.DataFrame({
        "nullable": pd.Series([1, pd.NA, 3], dtype="Int64"),
        "currency_code": ["USD 1,000", "2,500 EUR", "bad"],
    })

    profile = DataProfiler().run_full_profile(frame)

    assert profile["numeric_stats"]["nullable"]["valid_count"] == 2
    assert profile["numeric_stats"]["nullable"]["missing_count"] == 1
    assert profile["semantic_inference"]["hidden_numerics"] == ["currency_code"]
    json.dumps(profile, allow_nan=False)
