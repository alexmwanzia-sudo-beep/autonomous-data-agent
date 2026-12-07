import unittest

import pandas as pd

from analysis_semantics import build_column_meaning_findings


class ColumnMeaningTests(unittest.TestCase):
    def test_detects_common_text_encoded_meanings_without_mutation(self):
        source = pd.DataFrame({
            "YEAR": ["(2010–2022)", "(2013– )", "(2020)"],
            "release_date": ["2020-01-05", "2021-06-10", "2022-12-31"],
            "GENRE": ["Comedy, Drama", "Action, Comedy", "Drama, Thriller"],
            "range_text": ["10–20", "5–12", "1–9"],
            "VOTES": ["120", "35", "7"],
            "Gross": ["$0.01M", "$2.5M", "$0.7M"],
            "active": ["yes", "no", "yes"],
            "id": ["1", "2", "3"],
            "account_id": ["a1", "a2", "a3"],
            "rating_band": ["1", "2", "1"],
        })
        before = source.copy(deep=True)

        findings = build_column_meaning_findings(source)
        by_column = {}
        for finding in findings:
            by_column.setdefault(finding["columns"][0], set()).add(finding["signal"])

        self.assertIn("year or year-range text", by_column["YEAR"])
        self.assertIn("date-like text", by_column["release_date"])
        self.assertIn("multi-value cells", by_column["GENRE"])
        self.assertIn("numeric ranges stored as text", by_column["range_text"])
        self.assertIn("numeric values stored as text", by_column["VOTES"])
        self.assertIn("numeric values with units", by_column["Gross"])
        self.assertIn("boolean-like values", by_column["active"])
        self.assertIn("identifier-like field", by_column["id"])
        self.assertIn("identifier-like field", by_column["account_id"])
        self.assertIn("number-like categories", by_column["rating_band"])
        pd.testing.assert_frame_equal(source, before)

    def test_emits_standardized_evidence_and_next_check(self):
        findings = build_column_meaning_findings(
            pd.DataFrame({"codes": ["001", "002", "003", "004"]})
        )

        self.assertTrue(findings)
        finding = findings[0]
        self.assertEqual(
            set(finding),
            {
                "id",
                "columns",
                "signal",
                "evidence",
                "interestingness",
                "suggested_next_check",
            },
        )
        self.assertEqual(finding["evidence"]["matching_values"], 4)
        self.assertEqual(finding["evidence"]["non_missing_values"], 4)
        self.assertTrue(finding["suggested_next_check"])

    def test_empty_data_has_no_findings(self):
        self.assertEqual(
            build_column_meaning_findings(pd.DataFrame({"empty": [None, None]})),
            [],
        )


if __name__ == "__main__":
    unittest.main()
