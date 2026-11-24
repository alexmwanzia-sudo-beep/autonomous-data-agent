import unittest

import pandas as pd

from analysis_recommendations import (
    build_analysis_recommendations,
    coerce_currency_columns,
    coerce_year_columns,
    data_readiness_score,
    parse_analysis_dates,
)
from descriptive_analysis import descriptive_date_columns


class AnalysisInferenceTests(unittest.TestCase):
    def test_infers_currency_text_as_a_numeric_outcome_without_mutating_input(self):
        source = pd.DataFrame(
            {
                "YEAR": list(range(2020, 2028)),
                "Gross": [
                    "$1,200.50",
                    "$900.00",
                    "($75.25)",
                    "$1,000",
                    "$1,100",
                    "$1,300",
                    "$1,500",
                    "$1,800",
                ],
                "Region": ["North", "South", "West", "East"] * 2,
            }
        )

        inferred, columns = coerce_currency_columns(source)
        inferred, year_columns = coerce_year_columns(inferred)

        self.assertEqual(columns, ["Gross"])
        self.assertEqual(year_columns, ["YEAR"])
        self.assertEqual(inferred["Gross"].tolist()[:3], [1200.5, 900.0, -75.25])
        self.assertEqual(source["Gross"].iloc[:3].tolist(), ["$1,200.50", "$900.00", "($75.25)"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(inferred["YEAR"].dtype))
        report = build_analysis_recommendations(inferred)
        self.assertEqual(report["signals"]["numeric_measure_fields"], ["Gross"])
        self.assertIn("Gross", [item["column"] for item in report["signals"]["candidate_outcomes"]])
        self.assertIn("YEAR", [item["column"] for item in report["signals"]["date_fields"]])
        self.assertIn("YEAR", descriptive_date_columns(inferred, {}))

    def test_parses_numeric_years_as_calendar_dates(self):
        dates = parse_analysis_dates(
            pd.Series([2022, 2023, 2024, None]),
            "YEAR",
        )

        self.assertEqual(str(dates.iloc[0].date()), "2022-01-01")
        self.assertTrue(pd.isna(dates.iloc[3]))

    def test_readiness_score_is_bounded_and_penalizes_quality_issues(self):
        clean = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
        issues = pd.DataFrame({"value": [1.0, float("inf"), 1.0]})

        self.assertEqual(data_readiness_score(clean), 100)
        self.assertLess(data_readiness_score(issues), 100)
        self.assertGreaterEqual(data_readiness_score(issues), 0)


if __name__ == "__main__":
    unittest.main()
