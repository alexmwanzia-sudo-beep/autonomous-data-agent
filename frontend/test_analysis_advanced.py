import numpy as np
import pandas as pd
import pytest

from analysis_advanced import (
    cohort_comparison,
    model_readiness,
    multivariate_anomaly_screen,
)


def test_model_readiness_flags_imbalanced_target_and_leakage_candidates():
    frame = pd.DataFrame({
        "customer_id": range(100),
        "revenue": np.arange(100, dtype=float),
        "post_outcome_result": ["no"] * 90 + ["yes"] * 10,
        "target": ["no"] * 90 + ["yes"] * 10,
    })

    report = model_readiness(frame, "target")

    assert report["task_type"] == "Likely classification"
    assert report["target_non_missing"] == 100
    risk_columns = {entry["Column"] for entry in report["candidate_risks"]}
    assert "customer_id" in risk_columns
    assert "post_outcome_result" in risk_columns
    warning_areas = {entry["Area"] for entry in report["warnings"]}
    assert "Class imbalance" in warning_areas
    assert "Leakage / identifiers" in warning_areas


def test_model_readiness_requires_explicit_time_or_group_validation_context():
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=20),
        "value": np.arange(20, dtype=float),
    })

    report = model_readiness(
        frame,
        "value",
        date_column="date",
        split_strategy="Chronological split (predict future)",
    )
    assert report["task_type"] == "Likely regression"
    assert report["split_strategy"].startswith("Chronological")
    assert not any(
        "without a date column" in warning["Finding"]
        for warning in report["warnings"]
    )
    with pytest.raises(ValueError, match="Unknown target"):
        model_readiness(frame, "missing")


def test_model_readiness_reports_non_finite_targets_and_group_counts():
    frame = pd.DataFrame({
        "entity": ["a", "a", "b", "b", "c", "c"],
        "target": [1.0, 2.0, 3.0, 4.0, np.inf, np.nan],
    })
    report = model_readiness(
        frame,
        "target",
        group_column="entity",
        split_strategy="Group split (keep entities together)",
    )
    assert report["target_invalid_numeric"] == 1
    assert report["target_missing"] == 1
    assert report["group_count"] == 3
    assert any(warning["Area"] == "Target validity" for warning in report["warnings"])


def test_model_readiness_flags_near_perfect_single_feature_prediction():
    rng = np.random.default_rng(42)
    target = np.array(["no"] * 250 + ["yes"] * 250)
    predictor = target.copy()
    flipped = rng.choice(len(target), size=3, replace=False)
    predictor[flipped] = np.where(predictor[flipped] == "yes", "no", "yes")
    frame = pd.DataFrame({
        "target": target,
        "status_code": predictor,
        "noise": rng.normal(size=len(target)),
    })

    report = model_readiness(frame, "target")
    candidate = next(
        entry for entry in report["candidate_risks"]
        if entry["Column"] == "status_code"
    )

    assert "near-perfect univariate prediction" in candidate["Risk"]
    assert "held-out accuracy" in candidate["Signals"]
    assert any(
        warning["Area"] == "Leakage / identifiers"
        and "near-perfect" in warning["Finding"]
        for warning in report["warnings"]
    )


def test_model_readiness_flags_date_features_after_prediction_reference():
    frame = pd.DataFrame({
        "prediction_date": pd.date_range("2025-01-01", periods=40),
        "account_closure_date": pd.date_range("2025-02-01", periods=40),
        "target": ["churned", "active"] * 20,
        "feature": np.arange(40, dtype=float),
    })

    report = model_readiness(
        frame,
        "target",
        date_column="prediction_date",
    )
    candidate = next(
        entry for entry in report["candidate_risks"]
        if entry["Column"] == "account_closure_date"
    )

    assert "after prediction_date in 100.0% of paired rows" in candidate["Risk"]
    assert "After prediction_date" in candidate["Signals"]


def test_multivariate_anomaly_screen_flags_jointly_unusual_row():
    rng = np.random.default_rng(17)
    values = rng.normal(size=(200, 2))
    values = np.vstack([values, [[6.0, 6.0]]])
    frame = pd.DataFrame(values, columns=["x", "y"])

    result = multivariate_anomaly_screen(
        frame,
        contamination=0.01,
    )

    assert result["status"] == "complete"
    assert result["anomaly_count"] >= 1
    assert 201 in result["anomalies"]["Source row (1-based)"].tolist()


def test_multivariate_anomaly_screen_handles_constant_columns_and_invalid_settings():
    frame = pd.DataFrame({
        "constant": [1.0] * 20,
        "x": list(range(20)),
        "y": list(range(20, 40)),
    })
    result = multivariate_anomaly_screen(frame)
    assert result["status"] == "complete"
    assert "constant" not in result["features_used"]
    with pytest.raises(ValueError, match="Contamination"):
        multivariate_anomaly_screen(frame, contamination=0.5)
    too_many_features = pd.DataFrame({
        f"feature_{index}": np.arange(20, dtype=float) + index
        for index in range(21)
    })
    with pytest.raises(ValueError, match="no more than 20"):
        multivariate_anomaly_screen(too_many_features)


def test_cohort_comparison_reports_numeric_categorical_and_missingness_shift():
    frame = pd.DataFrame({
        "region": ["A"] * 40 + ["B"] * 40,
        "spend": list(np.arange(40, dtype=float))
        + list(np.arange(40, dtype=float) + 100),
        "channel": ["web"] * 35 + ["store"] * 5 + ["store"] * 35 + ["web"] * 5,
        "incomplete": [1.0] * 40 + [None] * 20 + [2.0] * 20,
    })

    result = cohort_comparison(frame, "region", "A", "B")
    by_feature = result["comparisons"].set_index("Feature")

    assert by_feature.loc["spend", "Metric"].startswith("Standardized")
    assert by_feature.loc["spend", "Shift"] > 0
    assert by_feature.loc["channel", "Metric"].startswith("Total variation")
    assert by_feature.loc["incomplete", "Missingness gap (pp)"] == 50.0
    assert "external reference" in result["warning"]


def test_cohort_categorical_shift_includes_categories_outside_top_50():
    frame = pd.DataFrame({
        "group": ["A"] * 60 + ["B"] * 60,
        "category": [f"a-{value}" for value in range(60)]
        + [f"b-{value}" for value in range(60)],
    })
    result = cohort_comparison(frame, "group", "A", "B")
    shift = result["comparisons"].set_index("Feature").loc["category", "Shift"]
    assert shift == pytest.approx(1.0)
