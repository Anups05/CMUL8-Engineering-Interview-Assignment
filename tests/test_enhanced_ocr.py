
import sys
import unittest

from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from enhanced_ocr import (
    build_variants,
    weighted_confidence,
    compare_fields,
    run_experiment,
)


class TestEnhancedOCR(unittest.TestCase):

    def test_variant_count(self):
        self.assertEqual(
            len(build_variants(3)),
            7,
        )

    def test_unique_variant_names(self):
        variants = build_variants(3)

        self.assertEqual(
            len({v.name for v in variants}),
            len(variants),
        )

    def test_control_uses_baseline_psm(self):
        control = build_variants(3)[0]

        self.assertEqual(control.name, "control")
        self.assertEqual(control.psm, 3)
        self.assertEqual(
            control.preprocessing,
            "original",
        )

    def test_sparse_text_psm(self):
        variants = {
            v.name: v
            for v in build_variants(3)
        }

        self.assertEqual(
            variants["sparse_text"].psm,
            11,
        )

    def test_uniform_text_psm(self):
        variants = {
            v.name: v
            for v in build_variants(3)
        }

        self.assertEqual(
            variants["uniform_text"].psm,
            6,
        )

    def test_empty_confidence(self):
        self.assertEqual(
            weighted_confidence({"words": []}),
            0.0,
        )

    def test_weighted_confidence(self):
        result = {
            "words": [
                {
                    "text": "ABC",
                    "confidence": 90,
                },
                {
                    "text": "D",
                    "confidence": 50,
                },
            ]
        }

        self.assertEqual(
            weighted_confidence(result),
            80.0,
        )

    def test_unchanged_fields(self):
        fields = [{
            "field_name": "invoice_number",
            "normalized_text": "12345",
        }]

        comparison = compare_fields(
            fields,
            fields,
        )

        self.assertEqual(
            len(comparison["unchanged_values"]),
            1,
        )

        self.assertEqual(
            comparison["added_values"],
            [],
        )

        self.assertEqual(
            comparison["removed_values"],
            [],
        )

    def test_added_fields(self):
        fields = [{
            "field_name": "purchase_order",
            "normalized_text": "PO123",
        }]

        comparison = compare_fields(
            [],
            fields,
        )

        self.assertEqual(
            len(comparison["added_values"]),
            1,
        )

    def test_removed_fields(self):
        fields = [{
            "field_name": "invoice_number",
            "normalized_text": "12345",
        }]

        comparison = compare_fields(
            fields,
            [],
        )

        self.assertEqual(
            len(comparison["removed_values"]),
            1,
        )

    def test_changed_field_value(self):
        control = [{
            "field_name": "invoice_number",
            "normalized_text": "12345",
        }]

        alternative = [{
            "field_name": "invoice_number",
            "normalized_text": "12346",
        }]

        comparison = compare_fields(
            control,
            alternative,
        )

        self.assertEqual(
            len(comparison["added_values"]),
            1,
        )

        self.assertEqual(
            len(comparison["removed_values"]),
            1,
        )

    def test_comparison_not_ground_truth(self):
        comparison = compare_fields([], [])

        self.assertFalse(
            comparison[
                "comparison_is_ground_truth_evaluation"
            ]
        )

    def test_invalid_run_id(self):
        with self.assertRaises(ValueError):
            run_experiment(
                ["dev_document"],
                "../invalid",
            )

    @patch(
        "enhanced_ocr.load_development_ids",
        return_value={"dev_document"},
    )
    def test_reject_non_development_document(
        self,
        mock_ids,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "Only development documents",
        ):
            run_experiment(
                ["test_document"],
                "test_run",
            )

    @patch(
        "enhanced_ocr.load_development_ids",
        return_value={"dev_document"},
    )
    def test_reject_duplicate_documents(
        self,
        mock_ids,
    ):
        with self.assertRaisesRegex(
            ValueError,
            "Duplicate document IDs",
        ):
            run_experiment(
                ["dev_document", "dev_document"],
                "test_run",
            )


if __name__ == "__main__":
    unittest.main()
