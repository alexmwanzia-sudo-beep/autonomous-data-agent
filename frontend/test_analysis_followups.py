import unittest

import numpy as np
import pandas as pd

from analysis_followups import run_dynamic_follow_up


class AnalysisFollowUpTests(unittest.TestCase):
    def test_runs_numeric_association_and_returns_aggregate_result(self):
        dataset = pd.DataFrame({
            "sales": np.arange(20, dtype=float),
            "units": np.arange(20, dtype=float) * 3,
        })

        result = run_dynamic_follow_up(
            dataset,
            {
                "analysis_type": "numeric_association",
                "title": "Check sales and units",
                "columns": ["sales", "units"],
            },
            "follow-up-1",
        )

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["analysis_id"], "follow-up-1")
        self.assertEqual(result["evidence"]["observations"], 20)
        self.assertAlmostEqual(result["evidence"]["spearman_rho"], 1.0)
        self.assertNotIn("raw_rows", result)

    def test_target_screening_excludes_sensitive_fields(self):
        dataset = pd.DataFrame({
            "target": np.arange(30, dtype=float),
            "feature": np.arange(30, dtype=float) * 2,
            "email": [f"person-{index}@example.com" for index in range(30)],
        })

        result = run_dynamic_follow_up(
            dataset,
            {
                "analysis_type": "target_screening",
                "title": "Screen target",
                "columns": ["target"],
            },
            "follow-up-2",
            {"email"},
        )

        self.assertEqual(result["status"], "complete")
        self.assertTrue(all(row["Feature"] != "email" for row in result["table"]))
        self.assertNotIn("person-", str(result))

    def test_anomaly_screening_returns_counts_without_flagged_rows(self):
        dataset = pd.DataFrame({
            "x": [float(value) for value in range(30)],
            "y": [float(value * value) for value in range(30)],
            "private_note": [f"record-{value}" for value in range(30)],
        })

        result = run_dynamic_follow_up(
            dataset,
            {
                "analysis_type": "multivariate_anomaly_screening",
                "title": "Screen for unusual records",
                "columns": ["x", "y"],
            },
            "follow-up-3",
            {"private_note"},
        )

        self.assertEqual(result["status"], "complete")
        self.assertIn("flagged_count", result["evidence"])
        self.assertNotIn("anomalies", result)
        self.assertNotIn("record-", str(result))

    def test_rejects_sensitive_or_unsupported_analysis(self):
        dataset = pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 3.0]})
        follow_up = {
            "analysis_type": "numeric_association",
            "title": "Check fields",
            "columns": ["x", "y"],
        }
        with self.assertRaisesRegex(ValueError, "sensitive"):
            run_dynamic_follow_up(dataset, follow_up, "follow-up-4", {"x"})

        follow_up["analysis_type"] = "run_generated_code"
        with self.assertRaisesRegex(ValueError, "type or fields"):
            run_dynamic_follow_up(dataset, follow_up, "follow-up-5")


if __name__ == "__main__":
    unittest.main()
