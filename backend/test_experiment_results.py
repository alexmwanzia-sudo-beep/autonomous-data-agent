import unittest

from pydantic import ValidationError

from experiment_results import ExperimentResults


def valid_results() -> dict:
    return {
        "schema_version": "1.0.0",
        "experiment_id": "exp-2026-001",
        "generated_at": "2026-12-06T08:00:00Z",
        "dataset": {
            "sha256": "a" * 64,
            "row_count": 1200,
            "feature_count": 18,
        },
        "environment": {
            "python_version": "3.12.1",
            "packages": {
                "scikit-learn": "1.5.2",
                "pandas": "2.2.3",
                "numpy": "1.26.4",
            },
        },
        "problem": {
            "objective": "Predict whether a customer will renew.",
            "task_type": "classification",
            "target": "renewed",
            "primary_metric": "f1_macro",
            "validation": {
                "strategy": "stratified_k_fold",
                "fold_count": 5,
            },
            "random_seed": 42,
        },
        "runs": [{
            "run_id": "tuned-tree-001",
            "model_name": "RandomForestClassifier",
            "model_role": "tuned_tree",
            "status": "complete",
            "parameters": {
                "n_estimators": 300,
                "max_depth": 8,
                "class_weight": "balanced",
            },
            "preprocessing": [{
                "transformer": "median_imputer",
                "columns": ["tenure", "monthly_spend"],
                "parameters": {"strategy": "median"},
                "fit_scope": "training_data_only",
            }],
            "train_metrics": {"f1_macro": 0.94},
            "validation_metrics": {"f1_macro": 0.82},
            "test_metrics": {"f1_macro": 0.81},
            "folds": [{
                "fold": 1,
                "train_rows": 960,
                "validation_rows": 240,
                "train_metrics": {"f1_macro": 0.93},
                "validation_metrics": {"f1_macro": 0.80},
                "fit_seconds": 1.25,
            }],
            "learning_curve": [{
                "training_rows": 480,
                "train_metrics": {"f1_macro": 0.88},
                "validation_metrics": {"f1_macro": 0.77},
            }],
            "prediction_summary": {
                "prediction_count": 240,
                "class_counts": [
                    {"label": "no", "count": 160},
                    {"label": "yes", "count": 80},
                ],
                "class_metrics": [{
                    "label": "yes",
                    "precision": 0.79,
                    "recall": 0.76,
                    "f1": 0.77,
                    "support": 80,
                }],
                "residual_metrics": {},
            },
            "feature_importances": [{
                "feature": "tenure",
                "method": "permutation",
                "importance": 0.18,
            }],
            "slice_metrics": [{
                "slice_column": "region",
                "slice_value": "north",
                "row_count": 45,
                "metrics": {"f1_macro": 0.74},
            }],
            "duration_seconds": 12.5,
        }],
    }


class ExperimentResultsTests(unittest.TestCase):
    def test_validates_versioned_aggregate_results_and_exports_json(self):
        results = ExperimentResults.model_validate(valid_results())

        self.assertEqual(results.schema_version, "1.0.0")
        self.assertEqual(results.runs[0].folds[0].validation_rows, 240)
        self.assertEqual(results.runs[0].prediction_summary.prediction_count, 240)
        self.assertIn('"schema_version":"1.0.0"', results.model_dump_json())
        self.assertEqual(
            ExperimentResults.model_json_schema()["additionalProperties"],
            False,
        )

    def test_rejects_row_level_predictions_and_unrecognized_fields(self):
        payload = valid_results()
        payload["runs"][0]["predictions"] = [
            {"actual": "yes", "predicted": "no"}
        ]

        with self.assertRaises(ValidationError):
            ExperimentResults.model_validate(payload)

    def test_requires_split_parameters_for_validation_strategy(self):
        payload = valid_results()
        payload["problem"]["validation"] = {
            "strategy": "group_k_fold",
            "fold_count": 5,
        }

        with self.assertRaises(ValidationError):
            ExperimentResults.model_validate(payload)

    def test_rejects_non_finite_metric_values(self):
        payload = valid_results()
        payload["runs"][0]["validation_metrics"]["f1_macro"] = float("nan")

        with self.assertRaises(ValidationError):
            ExperimentResults.model_validate(payload)


if __name__ == "__main__":
    unittest.main()
