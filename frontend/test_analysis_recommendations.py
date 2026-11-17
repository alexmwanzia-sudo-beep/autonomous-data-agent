import pandas as pd
import pytest

from analysis_recommendations import build_analysis_recommendations


def test_recommends_time_outcome_segments_and_quality_from_dataset_signals():
    frame = pd.DataFrame(
        {
            "order_date": pd.date_range("2025-01-01", periods=30, freq="D"),
            "revenue": range(30),
            "region": ["North", "South"] * 15,
            "customer_id": [f"customer-{value}" for value in range(30)],
            "note": [None] * 5 + ["ok"] * 25,
        }
    )
    frame.loc[2, "revenue"] = None
    frame.loc[1] = frame.loc[0]

    report = build_analysis_recommendations(frame)
    titles = {item["title"] for item in report["recommendations"]}

    assert "Explore change over time" in titles
    assert "Screen fields against a possible outcome" in titles
    assert "Compare groups and their coverage" in titles
    assert "Check data quality signals" in titles
    assert "Review identifier-like fields before modeling" in titles
    assert report["signals"]["candidate_outcomes"][0]["column"] == "revenue"
    assert report["signals"]["exact_duplicate_rows"] == 1


def test_avoids_inventing_outcome_and_flags_small_data_limits():
    report = build_analysis_recommendations(
        pd.DataFrame({"first": [1, 2, 3], "second": ["a", "b", "c"]})
    )

    assert report["signals"]["candidate_outcomes"] == []
    assert any(
        item["priority"] == "Data limitation"
        for item in report["recommendations"]
    )


def test_detects_string_dates_but_does_not_treat_numeric_fields_as_dates():
    frame = pd.DataFrame(
        {
            "period": pd.date_range("2024-01-01", periods=10).strftime("%Y-%m-%d"),
            "measurement": list(range(10)),
        }
    )

    report = build_analysis_recommendations(frame)

    assert [item["column"] for item in report["signals"]["date_fields"]] == ["period"]


def test_empty_dataset_returns_no_analysis_recommendations():
    report = build_analysis_recommendations(pd.DataFrame())
    assert report["recommendations"] == []
    assert "no rows or fields" in report["summary"]


def test_rejects_non_dataframe_input():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        build_analysis_recommendations([{"value": 1}])
