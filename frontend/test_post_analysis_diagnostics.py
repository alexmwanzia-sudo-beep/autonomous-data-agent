import unittest

from post_analysis_diagnostics import build_post_analysis_diagnostics


class PostAnalysisDiagnosticsTests(unittest.TestCase):
    def test_builds_review_leads_from_profile_summaries(self):
        profile = {
            "data_quality": {
                "quality_findings": [
                    {
                        "id": "missing_values:orders",
                        "dimension": "completeness",
                        "rule": "missing_values",
                        "severity": "medium",
                        "column": "orders",
                        "summary": "orders contains missing values.",
                        "evidence": "2 of 10 rows are missing (20%).",
                        "recommendation": "Confirm how missing values should be handled.",
                    }
                ]
            },
            "numeric_stats": {
                "amount": {"outlier_count": 1},
            },
            "feature_dynamics": {
                "high_correlation_pairs": [
                    {
                        "column_1": "amount",
                        "column_2": "units",
                        "correlation": 0.9,
                        "pair_count": 10,
                    }
                ]
            },
        }

        diagnostics = build_post_analysis_diagnostics(profile)

        self.assertEqual(len(diagnostics), 3)
        self.assertIn("20%", diagnostics[0]["signal"])
        self.assertIn("does not establish cause", diagnostics[2]["interpretation"])
        self.assertEqual(diagnostics[1]["severity"], "Review")

    def test_ignores_invalid_profile_entries(self):
        profile = {
            "data_quality": {"quality_findings": [None, "invalid"]},
            "feature_dynamics": {"high_correlation_pairs": [{"correlation": "unknown"}]},
        }

        self.assertEqual(build_post_analysis_diagnostics(profile), [])

    def test_requires_a_profile_object(self):
        with self.assertRaises(TypeError):
            build_post_analysis_diagnostics(None)


if __name__ == "__main__":
    unittest.main()
