import unittest

import pandas as pd

from cleaning import (
    apply_stage1_actions,
    apply_reviewed_action,
    build_baseline_report,
    detect_stage_issues,
    detect_stage1_issues,
    quality_metrics,
)


class CleaningStageTests(unittest.TestCase):
    def test_baseline_report_counts_missingness_duplicates_and_types(self):
        dataset = pd.DataFrame(
            {"Amount": [1, 1, None], "Name": ["A", "A", "B"]}
        )

        report = build_baseline_report(dataset)

        self.assertEqual(report["row_count"], 3)
        self.assertEqual(report["column_count"], 2)
        self.assertEqual(report["missing_cells"], 1)
        self.assertAlmostEqual(report["missing_percentage"], 100 / 6)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(
            report["data_types"],
            [
                {"column": "Amount", "position": 0, "type": "float64"},
                {"column": "Name", "position": 1, "type": "object"},
            ],
        )

    def test_detects_stage1_issues_without_changing_dataset(self):
        dataset = pd.DataFrame(
            [
                ["  A ", "B"],
                [" First Name ", "first-name"],
                [None, None],
                ["Total", None],
            ],
            columns=[" First Name ", "first-name"],
        )
        original = dataset.copy(deep=True)

        issues = detect_stage1_issues(dataset)

        self.assertEqual(issues["standardized_names"], ["first_name", "first_name_2"])
        self.assertEqual(issues["trim_whitespace"], 2)
        self.assertEqual(issues["remove_empty_rows"], 1)
        self.assertEqual(issues["remove_empty_columns"], 0)
        self.assertEqual(issues["remove_repeated_headers"], [1])
        self.assertEqual(issues["remove_total_rows"], [3])
        pd.testing.assert_frame_equal(dataset, original)

    def test_applies_only_approved_actions_and_preserves_duplicate_index_rows(self):
        dataset = pd.DataFrame(
            [
                [" A ", "B"],
                [" First Name ", "first-name"],
                [None, None],
                ["Total", None],
            ],
            columns=[" First Name ", "first-name"],
            index=[4, 4, 8, 8],
        )

        cleaned, counts = apply_stage1_actions(
            dataset,
            {"trim_whitespace", "remove_repeated_headers"},
        )

        self.assertEqual(list(cleaned.columns), [" First Name ", "first-name"])
        self.assertEqual(cleaned.iloc[:, 0].tolist(), ["A", None, "Total"])
        self.assertEqual(counts["trim_whitespace"], 2)
        self.assertEqual(counts["remove_repeated_headers"], 1)
        self.assertEqual(counts["remove_empty_rows"], 0)
        self.assertEqual(len(dataset), 4)

    def test_applies_approved_structural_removals_and_unique_column_names(self):
        dataset = pd.DataFrame(
            [["x", "y", None], ["Total", None, None], [None, None, None]],
            columns=["A A", "A-A", "Blank"],
        )

        cleaned, counts = apply_stage1_actions(
            dataset,
            {
                "standardize_column_names",
                "remove_empty_rows",
                "remove_empty_columns",
                "remove_total_rows",
            },
        )

        self.assertEqual(list(cleaned.columns), ["a_a", "a_a_2"])
        self.assertEqual(cleaned.values.tolist(), [["x", "y"]])
        self.assertEqual(counts["standardize_column_names"], 3)
        self.assertEqual(counts["remove_empty_rows"], 1)
        self.assertEqual(counts["remove_empty_columns"], 1)
        self.assertEqual(counts["remove_total_rows"], 1)

    def test_rejects_unknown_stage1_actions(self):
        with self.assertRaisesRegex(ValueError, "Unknown Stage 1 actions"):
            apply_stage1_actions(pd.DataFrame({"value": [1]}), {"fill_missing"})

    def test_numeric_conversion_reports_invalid_values_and_requires_a_policy(self):
        dataset = pd.DataFrame({"price": ["KES 1,200", "bad", "500"]})

        preserved, preserve_impact = apply_reviewed_action(
            dataset,
            "convert_numeric",
            {"column": "price", "invalid_policy": "preserve"},
        )
        as_missing, missing_impact = apply_reviewed_action(
            dataset,
            "convert_numeric",
            {"column": "price", "invalid_policy": "missing"},
        )

        self.assertEqual(preserve_impact["failed_values"], ["bad"])
        self.assertEqual(preserve_impact["cells_affected"], 2)
        self.assertEqual(preserved["price"].iloc[0], 1200)
        self.assertEqual(preserved["price"].iloc[1], "bad")
        self.assertTrue(pd.isna(as_missing["price"].iloc[1]))
        self.assertEqual(missing_impact["cells_affected"], 3)
        pd.testing.assert_frame_equal(dataset, pd.DataFrame(
            {"price": ["KES 1,200", "bad", "500"]}
        ))

    def test_missing_value_fill_can_add_a_reversible_missing_flag(self):
        dataset = pd.DataFrame({"amount": [10.0, None, 30.0]})

        cleaned, impact = apply_reviewed_action(
            dataset,
            "fill_median",
            {"column": "amount", "add_missing_flag": True},
        )

        self.assertEqual(cleaned["amount"].tolist(), [10.0, 20.0, 30.0])
        self.assertEqual(cleaned["amount_was_missing"].tolist(), [False, True, False])
        self.assertEqual(impact["cells_affected"], 1)
        self.assertEqual(impact["details"]["flag_column"], "amount_was_missing")

    def test_unit_conversion_requires_user_supplied_factors(self):
        dataset = pd.DataFrame({"weight": ["1 kg", "500 g"]})

        cleaned, impact = apply_reviewed_action(
            dataset,
            "convert_units",
            {
                "column": "weight",
                "target_unit": "kg",
                "factors": {"kg": 1.0, "g": 0.001},
                "invalid_policy": "preserve",
            },
        )

        self.assertEqual(cleaned["weight"].tolist(), [1.0, 0.5])
        self.assertEqual(impact["cells_affected"], 2)
        self.assertEqual(impact["details"]["target_unit"], "kg")

    def test_stage_detection_and_quality_metrics_are_deterministic(self):
        dataset = pd.DataFrame({
            "price": ["KES 1,200", "1,300", "900"],
            "city": [" Nairobi ", "nairobi", "Nairobi"],
        })

        type_issues = detect_stage_issues(dataset, 2)
        category_issues = detect_stage_issues(dataset, 3)
        metrics = quality_metrics(dataset)

        self.assertTrue(any(issue["action"] == "convert_numeric" for issue in type_issues))
        self.assertTrue(any(issue["action"] == "normalize_categories" for issue in category_issues))
        self.assertEqual(metrics["rows"], 3)
        self.assertEqual(metrics["quality_score"], 100)


if __name__ == "__main__":
    unittest.main()
