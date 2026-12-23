import unittest

import pandas as pd

from modeling_workflow import (
    build_problem_card,
    date_column_candidates,
    suggest_task_type,
)


class ModelingWorkflowTests(unittest.TestCase):
    def test_builds_classification_problem_card_with_class_balance(self):
        dataset = pd.DataFrame({
            "outcome": ["no", "yes", "no", "yes", "no", "yes"],
            "age": [20, 30, 40, 50, 60, 70],
        })

        card = build_problem_card(
            dataset,
            target_column="outcome",
            task_type="Classification",
            metric="F1",
            validation_strategy="Stratified",
            validation_column=None,
            wrong_prediction_cost="A missed positive case delays support.",
            dataset_signature="sample",
        )

        self.assertEqual(card["problem"]["target"], "outcome")
        self.assertEqual(card["problem"]["metric"], "F1")
        self.assertEqual(card["target_summary"]["distinct_values"], 2)
        self.assertEqual(
            [item["share"] for item in card["target_summary"]["class_balance"]],
            [0.5, 0.5],
        )

    def test_suggests_task_but_card_requires_a_supported_metric(self):
        numeric_target = pd.Series(range(20))

        self.assertEqual(suggest_task_type(numeric_target), "Regression")
        with self.assertRaisesRegex(ValueError, "not a supported metric"):
            build_problem_card(
                pd.DataFrame({"target": numeric_target}),
                target_column="target",
                task_type="Regression",
                metric="F1",
                validation_strategy="Random",
                validation_column=None,
                wrong_prediction_cost="A wrong estimate changes a budget decision.",
                dataset_signature="sample",
            )

    def test_rejects_missing_or_constant_targets(self):
        with self.assertRaisesRegex(ValueError, "missing value"):
            build_problem_card(
                pd.DataFrame({"target": ["yes", None, "no"]}),
                target_column="target",
                task_type="Classification",
                metric="F1",
                validation_strategy="Random",
                validation_column=None,
                wrong_prediction_cost="A false negative delays treatment.",
                dataset_signature="sample",
            )
        with self.assertRaisesRegex(ValueError, "two distinct"):
            build_problem_card(
                pd.DataFrame({"target": ["yes", "yes"]}),
                target_column="target",
                task_type="Classification",
                metric="F1",
                validation_strategy="Random",
                validation_column=None,
                wrong_prediction_cost="A false negative delays treatment.",
                dataset_signature="sample",
            )

    def test_time_and_group_validation_require_valid_non_target_fields(self):
        dataset = pd.DataFrame({
            "target": ["a", "b", "a"],
            "period": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "team": ["east", "west", "north"],
        })

        self.assertEqual(date_column_candidates(dataset), ["period"])
        with self.assertRaisesRegex(ValueError, "different from the target"):
            build_problem_card(
                dataset,
                target_column="target",
                task_type="Classification",
                metric="F1",
                validation_strategy="Group-based",
                validation_column="target",
                wrong_prediction_cost="A false positive wastes an inspection.",
                dataset_signature="sample",
            )
        card = build_problem_card(
            dataset,
            target_column="target",
            task_type="Classification",
            metric="F1",
            validation_strategy="Time-based",
            validation_column="period",
            wrong_prediction_cost="A false positive wastes an inspection.",
            dataset_signature="sample",
        )
        self.assertEqual(card["problem"]["validation_column"], "period")

    def test_rejects_roc_auc_for_multiclass_targets(self):
        dataset = pd.DataFrame({"target": ["a", "b", "c"]})

        with self.assertRaisesRegex(ValueError, "binary classification"):
            build_problem_card(
                dataset,
                target_column="target",
                task_type="Classification",
                metric="ROC-AUC",
                validation_strategy="Random",
                validation_column=None,
                wrong_prediction_cost="The wrong route can delay delivery.",
                dataset_signature="sample",
            )


if __name__ == "__main__":
    unittest.main()
