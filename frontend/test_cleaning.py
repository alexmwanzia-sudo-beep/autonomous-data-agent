import numpy as np
import pandas as pd
import pytest

from cleaning import apply_cleaning_actions


def test_cleaning_actions_apply_only_selected_changes_and_return_counts():
    frame = pd.DataFrame({
        "name": [" Ada ", "Ada", None, None],
        "score": [10.0, 10.0, np.inf, np.nan],
        "empty": [None, None, None, None],
    })

    cleaned, counts = apply_cleaning_actions(
        frame,
        trim_columns=["name"],
        replace_non_finite_columns=["score"],
        remove_empty_columns=True,
        remove_duplicate_rows=True,
        missing_actions={"score": "Fill"},
        missing_fill_values={"score": "0"},
    )

    assert cleaned.to_dict("records") == [
        {"name": "Ada", "score": 10.0},
        {"name": None, "score": 0.0},
    ]
    assert counts == {
        "trimmed_values": 1,
        "replaced_non_finite_values": 1,
        "removed_empty_rows": 0,
        "removed_empty_columns": 1,
        "removed_duplicate_rows": 2,
        "removed_missing_rows": 0,
        "filled_missing_values": 2,
    }


def test_cleaning_actions_can_drop_rows_missing_a_selected_value():
    frame = pd.DataFrame({"required": [1, None, 3], "optional": ["a", "b", None]})

    cleaned, counts = apply_cleaning_actions(
        frame,
        missing_actions={"required": "Drop rows"},
    )

    assert cleaned.to_dict("records") == [
        {"required": 1.0, "optional": "a"},
        {"required": 3.0, "optional": None},
    ]
    assert counts["removed_missing_rows"] == 1
    assert counts["filled_missing_values"] == 0


def test_cleaning_actions_validate_numeric_fill_values_and_selected_columns():
    frame = pd.DataFrame({"amount": [1.0, np.nan]})

    with pytest.raises(ValueError, match="must be numeric"):
        apply_cleaning_actions(
            frame,
            missing_actions={"amount": "Fill"},
            missing_fill_values={"amount": "unknown"},
        )
    with pytest.raises(ValueError, match="unknown columns"):
        apply_cleaning_actions(frame, trim_columns=["missing"])
