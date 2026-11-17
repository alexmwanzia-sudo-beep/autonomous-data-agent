import pandas as pd
import pytest

from collection_preparation import (
    build_phase3_dictionary,
    profile_collection_data,
    read_phase3_upload,
)


def test_phase3_dictionary_suggests_entities_and_kpis_with_unique_names():
    phase1 = {
        "problem_and_decision": {"entities": ["Customer", "Customer"]},
        "success_metrics": [{"KPI": "Repeat purchase"}, {"KPI": "Repeat purchase"}],
    }
    dictionary = build_phase3_dictionary(phase1, None)

    assert [row["Field name"] for row in dictionary] == [
        "entity_customer",
        "entity_customer_2",
        "metric_repeat_purchase",
        "metric_repeat_purchase_2",
    ]
    assert all(row["Required?"] is False for row in dictionary)
    assert all(
        row["Source / collection method (draft)"]
        == "Confirm against Phase 2 source audit."
        for row in dictionary
    )


def test_phase3_dictionary_carries_phase2_source_references():
    phase2 = {
        "sources": [{"Source or dataset": "Daily inventory ledger"}],
        "primary_collection_plan": "Use a daily stock count.",
    }

    dictionary = build_phase3_dictionary(
        {
            "problem_and_decision": {"entities": ["Product"]},
            "success_metrics": [],
        },
        phase2,
    )

    assert (
        dictionary[0]["Source / collection method (draft)"]
        == "Daily inventory ledger"
    )


def test_pilot_report_checks_only_first_ten_and_flags_schema_and_quality():
    frame = pd.DataFrame(
        {
            "visit_date": ["2026-01-01"] * 10 + ["invalid"],
            "sales": ["1"] * 9 + ["bad", "1000"],
            "extra": ["x"] * 11,
        }
    )
    dictionary = [
        {
            "Field name": "visit_date",
            "Data type": "Date / time",
            "Required?": True,
        },
        {"Field name": "sales", "Data type": "Number", "Required?": True},
    ]

    report = profile_collection_data(frame, dictionary, "pilot")

    assert report["rows_reviewed"] == 10
    assert report["unexpected_columns"] == ["extra"]
    assert report["field_report"][1]["Invalid non-empty values"] == 1
    assert report["ready_for_next_step"] is False


def test_expanded_report_requires_pilot_schema_match_and_row_threshold():
    frame = pd.DataFrame({"count": list(range(20)), "unexpected": ["x"] * 20})
    dictionary = [{"Field name": "count", "Data type": "Number", "Required?": True}]

    report = profile_collection_data(
        frame,
        dictionary,
        "expanded",
        baseline_columns=["count"],
    )

    assert report["rows_reviewed"] == 20
    assert report["schema_matches_baseline"] is False
    assert "Column schema matches the pilot baseline" in report["checks"]
    assert report["ready_for_next_step"] is False


def test_expanded_report_allows_same_fields_in_a_different_column_order():
    frame = pd.DataFrame({"value": [1] * 20, "date": ["2026-01-01"] * 20})
    dictionary = [
        {"Field name": "date", "Data type": "Date / time", "Required?": True},
        {"Field name": "value", "Data type": "Number", "Required?": True},
    ]

    report = profile_collection_data(
        frame,
        dictionary,
        "expanded",
        baseline_columns=["date", "value"],
    )

    assert report["schema_matches_baseline"] is True


def test_read_phase3_upload_rejects_unsupported_file():
    with pytest.raises(ValueError, match="CSV or .xlsx"):
        read_phase3_upload(b"data", "data.txt")
