import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nodes import descriptive_narrative_node


class DescriptiveNarrativeTests(unittest.TestCase):
    def test_retries_invalid_json_and_preserves_aggregate_context(self):
        response = {
            "executive_summary": "Sales increased across the observed periods.",
            "trends": ["Sales rose from January to March."],
            "segment_drivers": [],
            "seasonality": [],
            "business_implications": ["Review the products driving the increase."],
            "next_questions": ["Did sales rise across all regions?"],
            "limitations": ["The summary does not establish causality."],
        }
        summary = {
            "overview": {"metric": "sales", "overall_value": 1350},
            "time_series": {"points": [{"period": "2024-01", "value": 450}]},
        }
        with patch(
            "nodes._invoke_gemini",
            side_effect=[
                SimpleNamespace(content="not json"),
                SimpleNamespace(content=f"```json\n{json.dumps(response)}\n```"),
            ],
        ) as invoke:
            result = descriptive_narrative_node(
                summary,
                "Understand what drove monthly sales changes.",
            )

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["executive_summary"], response["executive_summary"])
        self.assertEqual(invoke.call_count, 2)
        for call in invoke.call_args_list:
            self.assertIn("Understand what drove monthly sales changes.", call.args[0])
            self.assertIn('"overall_value": 1350', call.args[0])


if __name__ == "__main__":
    unittest.main()
