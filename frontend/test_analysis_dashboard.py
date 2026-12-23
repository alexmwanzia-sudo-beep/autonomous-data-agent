import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from analysis_dashboard import apply_dashboard_filters, build_automatic_insights


def _dashboard_streamlit_smoke():
    import pandas as pd

    from analysis_dashboard import render_dashboard

    dataset = pd.DataFrame(
        {
            "record_date": pd.date_range("2025-01-01", periods=5).astype(str),
            "revenue": [10, 12, 14, 11, 18],
            "units": [2, 3, 4, 3, 5],
            "segment": ["A", "B", "A", "B", "A"],
        }
    )
    render_dashboard(dataset, "streamlit-smoke")


class AnalysisDashboardTests(unittest.TestCase):
    def test_dashboard_renders_automatic_insights(self):
        app = AppTest.from_function(_dashboard_streamlit_smoke).run(timeout=30)

        self.assertFalse(app.exception)

    def test_search_is_literal_and_matches_any_column(self):
        dataset = pd.DataFrame(
            {
                "label": ["a+b", "axb", "other"],
                "amount": [10, 20, 30],
            }
        )

        result = apply_dashboard_filters(dataset, search="a+b")

        self.assertEqual(result.index.tolist(), [0])

    def test_numeric_and_category_filters_compose_and_can_include_missing(self):
        dataset = pd.DataFrame(
            {
                "amount": [10, 20, 30, 40],
                "region": ["north", None, "south", "north"],
            }
        )
        filters = {
            "amount": {"kind": "range", "value": (15, 35)},
            "region": {
                "kind": "values",
                "value": {"selected": ["north"], "include_missing": True},
            },
        }

        result = apply_dashboard_filters(dataset, filters=filters)

        self.assertEqual(result.index.tolist(), [1])

    def test_date_range_excludes_invalid_and_out_of_range_dates(self):
        dataset = pd.DataFrame(
            {
                "date": ["2025-01-01", "2025-01-15", "invalid"],
                "value": [1, 2, 3],
            }
        )
        filters = {
            "date": {
                "kind": "date_range",
                "value": (pd.Timestamp("2025-01-10").date(), pd.Timestamp("2025-01-31").date()),
            }
        }

        result = apply_dashboard_filters(dataset, filters=filters)

        self.assertEqual(result.index.tolist(), [1])

    def test_query_conditions_support_all_and_any_matching(self):
        dataset = pd.DataFrame(
            {
                "age": [20, 30, 40, None],
                "region": ["west", "east", "west", "west"],
            }
        )
        conditions = [
            {"column": "age", "operator": "At least", "value": 30},
            {"column": "region", "operator": "Equals", "value": "EAST"},
        ]

        all_matches = apply_dashboard_filters(
            dataset,
            conditions=conditions,
            match_all=True,
        )
        any_matches = apply_dashboard_filters(
            dataset,
            conditions=conditions,
            match_all=False,
        )

        self.assertEqual(all_matches.index.tolist(), [1])
        self.assertEqual(any_matches.index.tolist(), [1, 2])

    def test_text_operators_are_literal_case_insensitive_and_handle_empty_values(self):
        dataset = pd.DataFrame(
            {
                "notes": ["A+B account", "axb account", None, ""],
                "amount": [1, 2, 3, 4],
            }
        )
        matching = apply_dashboard_filters(
            dataset,
            conditions=[
                {"column": "notes", "operator": "Contains", "value": "a+b"}
            ],
        )
        empty = apply_dashboard_filters(
            dataset,
            conditions=[{"column": "notes", "operator": "Is empty"}],
        )

        self.assertEqual(matching.index.tolist(), [0])
        self.assertEqual(empty.index.tolist(), [2, 3])

    def test_automatic_insights_summarize_quality_and_skip_identifier_correlations(self):
        dataset = pd.DataFrame(
            {
                "sales": [1.0, 2.0, 3.0, 100.0],
                "units": [2.0, 4.0, 6.0, 8.0],
                "customer_id": [101, 102, 103, 104],
                "region": ["north", "south", "north", "south"],
                "note": ["ok", None, "review", "ok"],
            }
        )

        insights = build_automatic_insights(dataset)

        self.assertIn("sales", insights["numeric_columns"])
        self.assertNotIn("customer_id", insights["numeric_columns"])
        self.assertIn("region", insights["category_columns"])
        self.assertNotIn("customer_id", insights["category_columns"])
        self.assertEqual(
            insights["correlations"]["Fields"].tolist(),
            ["sales ↔ units"],
        )
        field_summary = insights["fields"].set_index("Field")
        self.assertEqual(field_summary.loc["note", "Missing rows"], 1)


if __name__ == "__main__":
    unittest.main()
