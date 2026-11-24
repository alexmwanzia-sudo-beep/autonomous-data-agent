import unittest

import pandas as pd

from descriptive_analysis import build_descriptive_summary


class DescriptiveAnalysisTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2024-01-01", periods=90, freq="D").repeat(2)
        self.dataset = pd.DataFrame(
            {
                "date": dates,
                "category": ["A", "B"] * len(pd.date_range("2024-01-01", periods=90)),
                "sales": [10, 5] * len(pd.date_range("2024-01-01", periods=90)),
            }
        )

    def test_summarizes_periods_and_group_changes_without_modifying_input(self):
        original_columns = list(self.dataset.columns)

        summary = build_descriptive_summary(
            self.dataset,
            metric_column="sales",
            aggregation="Sum",
            date_column="date",
            frequency="Month",
            group_columns=["category"],
        )

        self.assertEqual(summary["overview"]["records_in_summary"], 180)
        self.assertEqual(summary["overview"]["overall_value"], 1350)
        self.assertEqual(len(summary["time_series"]["points"]), 3)
        self.assertTrue(
            summary["time_series"]["comparison"]["segment_changes"]
        )
        self.assertEqual(
            summary["segments"]["top_groups"][0]["dimensions"]["category"],
            "A",
        )
        self.assertEqual(list(self.dataset.columns), original_columns)

    def test_count_rows_supports_time_and_dimension_summaries(self):
        summary = build_descriptive_summary(
            self.dataset,
            metric_column=None,
            aggregation="Count rows",
            date_column="date",
            frequency="Week",
            group_columns=["category"],
        )

        self.assertEqual(summary["overview"]["metric"], "Rows")
        self.assertEqual(summary["overview"]["overall_value"], 180)
        self.assertTrue(summary["time_series"]["seasonality"]["day_of_week"])

    def test_rejects_more_than_two_group_dimensions(self):
        dataset = self.dataset.assign(region="North", channel="Store")
        with self.assertRaises(ValueError):
            build_descriptive_summary(
                dataset,
                metric_column="sales",
                aggregation="Sum",
                group_columns=["category", "region", "channel"],
            )

    def test_ignores_invalid_dates_and_non_finite_measures_with_duplicate_index(self):
        dataset = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-02", "invalid", "2024-01-04"],
                "category": ["A", "B", "A", "B"],
                "sales": [1.0, float("inf"), 2.0, 3.0],
            },
            index=[7, 7, 9, 9],
        )

        summary = build_descriptive_summary(
            dataset,
            metric_column="sales",
            aggregation="Sum",
            date_column="date",
            group_columns=["category"],
        )

        self.assertEqual(summary["overview"]["records_in_summary"], 2)
        self.assertEqual(summary["overview"]["overall_value"], 4)
        self.assertEqual(summary["time_series"]["points"][0]["value"], 4)

    def test_seasonality_requires_minimum_repeat_coverage(self):
        for days, expected_weekday_coverage in ((49, False), (56, True)):
            dataset = pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=days, freq="D"),
                    "sales": [1] * days,
                }
            )
            summary = build_descriptive_summary(
                dataset,
                metric_column="sales",
                aggregation="Sum",
                date_column="date",
            )
            self.assertEqual(
                bool(summary["time_series"]["seasonality"]["day_of_week"]),
                expected_weekday_coverage,
            )

    def test_month_of_year_pattern_requires_two_years(self):
        for months, expected_monthly_coverage in ((23, False), (24, True)):
            dataset = pd.DataFrame(
                {
                    "date": pd.date_range(
                        "2022-01-01",
                        periods=months,
                        freq="MS",
                    ),
                    "sales": [1] * months,
                }
            )
            summary = build_descriptive_summary(
                dataset,
                metric_column="sales",
                aggregation="Sum",
                date_column="date",
            )
            self.assertEqual(
                bool(summary["time_series"]["seasonality"]["month_of_year"]),
                expected_monthly_coverage,
            )

    def test_group_fields_may_match_summary_internal_names(self):
        dataset = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=4, freq="D"),
                "sales": [10, 20, 30, 40],
                "value": ["A", "B", "A", "B"],
                "period": ["P1", "P1", "P2", "P2"],
            }
        )

        summary = build_descriptive_summary(
            dataset,
            metric_column="sales",
            aggregation="Sum",
            date_column="date",
            group_columns=["value", "period"],
        )

        self.assertEqual(summary["overview"]["overall_value"], 100)
        self.assertEqual(
            summary["segments"]["top_groups"][0],
            {
                "dimensions": {"value": "B", "period": "P2"},
                "value": 40,
                "records": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
