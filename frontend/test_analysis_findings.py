import json
import unittest

import pandas as pd

from analysis_findings import collect_analysis_findings


class AnalysisFindingsTests(unittest.TestCase):
    def test_collects_aggregate_findings_and_excludes_sensitive_values(self):
        dataset = pd.DataFrame({
            "sales": [10.0, 20.0, 90.0, 30.0],
            "channel": ["web", "web", "store", "web"],
            "email": [
                "person@example.com",
                "other@example.com",
                "third@example.com",
                "fourth@example.com",
            ],
        })
        profile = {
            "data_quality": {
                "quality_findings": [{
                    "id": "missing_values:email",
                    "rule": "missing_values",
                    "severity": "high",
                    "column": "email",
                    "summary": "Email has missing values",
                    "evidence": "Two rows are missing",
                    "recommendation": "Review coverage",
                }]
            },
            "numeric_stats": {
                "sales": {
                    "skewness": 2.4,
                    "kurtosis": 4.0,
                    "mean": 37.5,
                    "median": 25.0,
                    "valid_count": 4,
                }
            },
            "categorical_stats": {
                "channel": {
                    "cardinality": 2,
                    "missing_count": 0,
                    "top_values": [{
                        "value": "private category example",
                        "percentage_of_non_missing": 80.0,
                    }],
                }
            },
            "feature_dynamics": {
                "high_correlation_pairs": [{
                    "column_1": "sales",
                    "column_2": "channel",
                    "correlation": 0.9,
                    "pair_count": 4,
                }]
            },
        }
        state = {
            "dataset_signature": "dataset-1",
            "statistical_screen_result_signature": "dataset-1",
            "statistical_screen_result_target": "sales",
            "statistical_screen_results": [{
                "Feature": "channel",
                "Test": "Kruskal-Wallis",
                "Effect metric": "Epsilon-squared",
                "Effect size": 0.4,
                "P-value": 0.02,
                "FDR q-value": 0.04,
                "Observations": 4,
            }],
            "anomaly_signature": ("dataset-1", ("sales", "email"), 0.02),
            "anomaly_result": {
                "status": "complete",
                "features_used": ["sales", "email"],
                "scored_rows": 4,
                "anomaly_count": 1,
                "feature_count": 2,
                "contamination": 0.02,
                "sampled": False,
                "anomalies": pd.DataFrame({
                    "email": ["person@example.com"],
                }),
            },
        }

        findings = collect_analysis_findings(
            profile,
            dataset,
            state,
            {"email"},
        )
        serialized = json.dumps(findings, allow_nan=False)

        self.assertIn("Strongly skewed numeric distribution", serialized)
        self.assertIn("One category dominates", serialized)
        self.assertIn("Exploratory feature-to-target association", serialized)
        self.assertNotIn("email", serialized)
        self.assertNotIn("person@example.com", serialized)
        self.assertNotIn("private category example", serialized)
        self.assertNotIn("anomaly_count", serialized)
        self.assertTrue(all(
            set(item) == {
                "id",
                "source",
                "columns",
                "finding",
                "evidence",
                "interestingness",
                "suggested_next_check",
            }
            for item in findings
        ))

    def test_ignores_analysis_results_from_a_different_dataset(self):
        findings = collect_analysis_findings(
            {"metadata": {}},
            pd.DataFrame({"value": [1, 2, 3]}),
            {
                "dataset_signature": "new-dataset",
                "statistical_screen_result_signature": "old-dataset",
                "statistical_screen_result_target": "value",
                "statistical_screen_results": [{
                    "Feature": "old_feature",
                    "FDR q-value": 0.01,
                    "P-value": 0.01,
                    "Observations": 100,
                }],
            },
        )

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["id"], "dataset_overview")

    def test_includes_only_aggregate_results_from_current_follow_up_runs(self):
        state = {
            "dataset_signature": "current",
            "dynamic_analysis_results_scope": ("current", ("email",)),
            "dynamic_analysis_results": {
                "run-1": {
                    "status": "complete",
                    "analysis_type": "numeric_association",
                    "columns": ["sales", "units"],
                    "finding": "Sales and units have a strong rank association.",
                    "evidence": {
                        "spearman_rho": 0.95,
                        "p_value": 0.001,
                        "observations": 50,
                    },
                    "table": [{"Field A": "sales", "Field B": "units"}],
                }
            },
        }

        findings = collect_analysis_findings(
            {"metadata": {}},
            pd.DataFrame({
                "sales": [1, 2, 3],
                "units": [2, 4, 6],
                "email": ["a@example.com", "b@example.com", "c@example.com"],
            }),
            state,
            {"email"},
        )

        self.assertEqual(findings[0]["id"], "executed_follow_up:run-1")
        self.assertEqual(findings[0]["evidence"]["observations"], 50)
        self.assertNotIn("table", str(findings))
        self.assertNotIn("email", str(findings))

    def test_requires_structured_inputs(self):
        with self.assertRaises(TypeError):
            collect_analysis_findings(None, pd.DataFrame(), {})


if __name__ == "__main__":
    unittest.main()
