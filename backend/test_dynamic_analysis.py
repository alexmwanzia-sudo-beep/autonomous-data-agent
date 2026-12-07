import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nodes import dynamic_analysis_node


class DynamicAnalysisTests(unittest.TestCase):
    def test_synthesizes_findings_and_validates_follow_up_references(self):
        findings = [{
            "id": "correlation:sales:units",
            "source": "Correlation",
            "columns": ["sales", "units"],
            "finding": "Two numeric fields move together",
            "evidence": {"correlation": 0.91, "pair_count": 120},
            "interestingness": 91.0,
            "suggested_next_check": "Check if one field is derived from the other.",
        }]
        response = {
            "executive_summary": "Sales and units move together in the observed data.",
            "findings": [],
            "recommended_next_steps": [],
            "questions_to_validate": ["Are the two fields independently recorded?"],
            "limitations": ["The association does not establish cause."],
            "follow_up_analyses": [{
                "title": "Check whether the relationship differs over time",
                "analysis_type": "numeric_association",
                "based_on_findings": ["correlation:sales:units"],
                "question": "Does the association change between periods?",
                "approach": "Compare the relationship across time windows.",
                "columns": ["sales", "units"],
                "expected_insight": "This may show whether the relationship is stable.",
            }],
        }
        with patch(
            "nodes._invoke_gemini",
            return_value=SimpleNamespace(content=json.dumps(response)),
        ) as invoke:
            result = dynamic_analysis_node(
                findings,
                "Understand revenue patterns.",
            )

        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            result["follow_up_analyses"][0]["based_on_findings"],
            ["correlation:sales:units"],
        )
        self.assertIn("COLLECTED ANALYSIS FINDINGS", invoke.call_args.args[0])
        self.assertIn("do not claim to have seen", invoke.call_args.args[0])
        self.assertNotIn("SANITIZED ANALYSIS PROFILE:", invoke.call_args.args[0])

    def test_rejects_follow_up_analysis_using_unknown_column(self):
        findings = [{
            "id": "finding-1",
            "source": "Numeric diagnostics",
            "columns": ["sales"],
            "finding": "Sales is skewed",
            "evidence": {"skewness": 2.5},
            "interestingness": 75.0,
            "suggested_next_check": "Review the distribution.",
        }]
        response = {
            "executive_summary": "The input contains one finding.",
            "findings": [],
            "recommended_next_steps": [],
            "questions_to_validate": ["Is the skew expected?"],
            "limitations": ["No raw rows were supplied."],
            "follow_up_analyses": [{
                "title": "Analyze costs",
                "analysis_type": "target_screening",
                "based_on_findings": ["finding-1"],
                "question": "Are costs associated with sales?",
                "approach": "Compare costs and sales.",
                "columns": ["costs"],
                "expected_insight": "This could reveal a relationship.",
            }],
        }
        with patch(
            "nodes._invoke_gemini",
            return_value=SimpleNamespace(content=json.dumps(response)),
        ):
            with self.assertRaisesRegex(ValueError, "supplied columns"):
                dynamic_analysis_node(findings)

    def test_follow_up_columns_must_belong_to_cited_findings(self):
        findings = [
            {
                "id": "finding-sales",
                "source": "Numeric diagnostics",
                "columns": ["sales"],
                "finding": "Sales is skewed",
                "evidence": {"skewness": 2.5},
                "interestingness": 75.0,
                "suggested_next_check": "Review its distribution.",
            },
            {
                "id": "finding-units",
                "source": "Numeric diagnostics",
                "columns": ["units"],
                "finding": "Units is skewed",
                "evidence": {"skewness": 2.1},
                "interestingness": 70.0,
                "suggested_next_check": "Review its distribution.",
            },
        ]
        response = {
            "executive_summary": "Two numeric fields show skew.",
            "findings": [],
            "recommended_next_steps": [],
            "questions_to_validate": ["Are the values expected?"],
            "limitations": ["The results are descriptive."],
            "follow_up_analyses": [{
                "title": "Screen sales",
                "analysis_type": "target_screening",
                "based_on_findings": ["finding-sales"],
                "question": "What other fields relate to sales?",
                "approach": "Screen eligible fields against sales.",
                "columns": ["units"],
                "expected_insight": "This may identify associated fields.",
            }],
        }
        with patch(
            "nodes._invoke_gemini",
            return_value=SimpleNamespace(content=json.dumps(response)),
        ):
            with self.assertRaisesRegex(ValueError, "supplied columns"):
                dynamic_analysis_node(findings)

    def test_rejects_non_scalar_evidence(self):
        finding = {
            "id": "finding-1",
            "source": "Numeric diagnostics",
            "columns": ["sales"],
            "finding": "Sales is skewed",
            "evidence": {"row_values": [1, 2, 3]},
            "interestingness": 75.0,
            "suggested_next_check": "Review the distribution.",
        }
        with patch("nodes._invoke_gemini") as invoke:
            with self.assertRaisesRegex(ValueError, "scalar values"):
                dynamic_analysis_node([finding])
        invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
