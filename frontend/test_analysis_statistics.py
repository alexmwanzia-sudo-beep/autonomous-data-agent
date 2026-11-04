import pandas as pd
import pytest

from analysis_statistics import screen_target_associations


def test_numeric_target_screens_rank_correlations_and_corrects_for_multiple_tests():
    frame = pd.DataFrame({
        "target": range(30),
        "increasing": range(30),
        "decreasing": range(29, -1, -1),
        "unrelated": [value % 4 for value in range(30)],
    })

    results = screen_target_associations(frame, "target")
    by_feature = {result["Feature"]: result for result in results}

    assert by_feature["increasing"]["Test"] == "Spearman rank correlation"
    assert by_feature["increasing"]["Effect size"] == 1.0
    assert by_feature["increasing"]["FDR q-value"] <= 0.05
    assert by_feature["decreasing"]["Effect size"] == -1.0
    assert by_feature["increasing"]["FDR q-value"] >= by_feature["increasing"]["P-value"]


def test_categorical_target_reports_group_and_contingency_effect_sizes():
    frame = pd.DataFrame({
        "target": ["A"] * 20 + ["B"] * 20,
        "numeric": list(range(20)) + list(range(20, 40)),
        "cat
        
        "
        ""
        "egory": ["x"] * 20 + ["y"] * 20,
    })

    results = screen_target_associations(frame, "target")
    by_feature = {result["Feature"]: result for result in results}

    assert by_feature["numeric"]["Test"] == "Kruskal-Wallis"
    assert by_feature["numeric"]["Effect metric"] == "Epsilon-squared"
    assert by_feature["category"]["Test"] in {
        "Chi-square test of independence",
        "Fisher exact test",
    }
    assert by_feature["category"]["Effect metric"] == "Bias-corrected Cramer's V"
    assert by_feature["category"]["Effect size"] == pytest.approx(1.0)


def test_insufficient_groups_and_high_cardinality_are_reported_not_silenced():
    small_groups = pd.DataFrame({
        "target": ["A", "A", "B"],
        "measurement": [1.0, 2.0, 3.0],
    })
    result = screen_target_associations(small_groups, "target")[0]
    assert result["FDR q-value"] is None
    assert "at least two observations" in result["Status"]

    many_levels = pd.DataFrame({
        "target": [f"id-{value}" for value in range(60)],
        "measurement": range(60),
    })
    skipped = screen_target_associations(many_levels, "target")
    assert "60 categories" in skipped[0]["Status"]


def test_numeric_infinities_and_missing_rows_are_excluded_from_pair_counts():
    frame = pd.DataFrame({
        "target": [1.0, 2.0, 3.0, float("inf"), None],
        "feature": [2.0, 4.0, 6.0, 8.0, 10.0],
    })

    result = screen_target_associations(frame, "target")[0]

    assert result["Observations"] == 3
    assert result["Test"] == "Spearman rank correlation"
    assert result["Effect size"] == 1.0
