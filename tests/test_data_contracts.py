
import copy
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from normalize_fields import normalize_field, comparison_text
from validate_predictions import PredictionValidator


class NormalizationTests(unittest.TestCase):
    def test_currency_amount(self):
        self.assertEqual(
            normalize_field("amount_due", "$15,726.56"),
            "15726.56",
        )

    def test_amount_trailing_zero(self):
        self.assertEqual(
            normalize_field("total_amount", "200"),
            "200.00",
        )

    def test_negative_amount(self):
        self.assertEqual(
            normalize_field("total_amount", "($1,200.50)"),
            "-1200.50",
        )

    def test_invalid_amount(self):
        self.assertIsNone(
            normalize_field("total_amount", "unknown")
        )

    def test_invalid_grouping(self):
        self.assertIsNone(
            normalize_field("total_amount", "1,2,3")
        )

    def test_preserve_leading_zeros(self):
        self.assertEqual(
            normalize_field("invoice_number", "001234"),
            "001234",
        )

    def test_purchase_order(self):
        self.assertEqual(
            normalize_field(
                "purchase_order",
                "M10874-M-193",
            ),
            "M10874-M-193",
        )

    def test_numeric_date(self):
        self.assertEqual(
            normalize_field("invoice_date", "12/16/88"),
            "1988-12-16",
        )

    def test_month_name_date(self):
        self.assertEqual(
            normalize_field("invoice_date", "MAR25/85"),
            "1985-03-25",
        )

    def test_textual_date(self):
        self.assertEqual(
            normalize_field(
                "invoice_date",
                "February 18, 1986",
            ),
            "1986-02-18",
        )

    def test_invalid_date(self):
        self.assertIsNone(
            normalize_field("invoice_date", "02/30/98")
        )

    def test_raw_fallback(self):
        self.assertEqual(
            comparison_text("invoice_date", "unknown"),
            "unknown",
        )


class PredictionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = PredictionValidator()

        cls.document_id = sorted(
            cls.validator.split_ids["development"]
        )[0]

    def setUp(self):
        self.prediction = {
            "schema_version": "1.0",
            "document_id": self.document_id,
            "dataset_split": "development",
            "method": "baseline",
            "status": "success",
            "processing_time_seconds": 0.5,
            "pages_processed": [1],
            "fields": [
                {
                    "field_name": "invoice_number",
                    "raw_text": "SYNTHETIC-001",
                    "normalized_text": "SYNTHETIC-001",
                    "page_number": 1,
                    "bbox": {
                        "xmin": 10,
                        "ymin": 10,
                        "xmax": 100,
                        "ymax": 30,
                    },
                    "confidence": 0.9,
                }
            ],
            "errors": [],
        }

    def test_valid_prediction(self):
        self.assertEqual(
            self.validator.validate(self.prediction),
            [],
        )

    def test_missing_fields_allowed(self):
        self.prediction["fields"] = []

        self.assertEqual(
            self.validator.validate(self.prediction),
            [],
        )

    def test_invalid_bbox_order(self):
        self.prediction["fields"][0]["bbox"]["xmax"] = 5

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_out_of_bounds_bbox(self):
        self.prediction["fields"][0]["bbox"]["xmax"] = 100000

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_wrong_split(self):
        self.prediction["dataset_split"] = "test"

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_unselected_field(self):
        self.prediction["fields"][0]["field_name"] = "due_date"

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_invalid_confidence(self):
        self.prediction["fields"][0]["confidence"] = 1.5

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_duplicate_field(self):
        self.prediction["fields"].append(
            copy.deepcopy(self.prediction["fields"][0])
        )

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_valid_failure_record(self):
        self.prediction["status"] = "failed"
        self.prediction["fields"] = []
        self.prediction["pages_processed"] = []
        self.prediction["errors"] = ["Synthetic OCR failure"]

        self.assertEqual(
            self.validator.validate(self.prediction),
            [],
        )

    def test_failure_requires_error(self):
        self.prediction["status"] = "failed"
        self.prediction["fields"] = []
        self.prediction["errors"] = []

        self.assertTrue(
            self.validator.validate(self.prediction)
        )

    def test_incomplete_batch(self):
        errors = self.validator.validate_batch(
            [self.prediction],
            expected_split="development",
            expected_method="baseline",
            require_complete=True,
        )

        self.assertTrue(errors)

    def test_duplicate_document_record(self):
        errors = self.validator.validate_batch(
            [
                self.prediction,
                copy.deepcopy(self.prediction),
            ],
            expected_split="development",
            expected_method="baseline",
        )

        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
