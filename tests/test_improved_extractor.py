
from __future__ import annotations

import sys
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


from improved_extractor import (
    ImprovedConfig,
    ImprovedExtractor,
    build_prediction,
)


DOCUMENT_ID = "development_sample"


def make_ocr_result():
    return {
        "document_id": DOCUMENT_ID,
        "dataset_split": "development",
        "page_number": 1,
        "image_width": 1000,
        "image_height": 1500,
        "ocr_completed": True,
        "cache_hit": True,
        "status": "success",
        "words": [{"text": "12345"}],
    }


def make_field():
    return {
        "field_name": "invoice_number",
        "raw_text": "12345",
        "normalized_text": "12345",
        "page_number": 1,
        "confidence": 0.95,
        "bbox": {
            "xmin": 100,
            "ymin": 100,
            "xmax": 200,
            "ymax": 130,
        },
    }


class ImprovedConfigTests(unittest.TestCase):

    def test_default_sources(self):
        config = ImprovedConfig()

        self.assertEqual(
            config.alternative_sources,
            ("contrast", "sparse_text"),
        )

    def test_control_only(self):
        config = ImprovedConfig(
            alternative_sources=()
        )

        self.assertEqual(
            config.alternative_sources, ()
        )

    def test_duplicate_sources_rejected(self):
        with self.assertRaises(ValueError):
            ImprovedConfig(
                alternative_sources=(
                    "contrast", "contrast"
                )
            )

    def test_unknown_source_rejected(self):
        with self.assertRaises(ValueError):
            ImprovedConfig(
                alternative_sources=("invalid",)
            )

    def test_refinement_enabled_by_default(self):
        self.assertTrue(
            ImprovedConfig().enable_bbox_refinement
        )

    def test_refinement_can_be_disabled(self):
        config = ImprovedConfig(
            enable_bbox_refinement=False
        )

        self.assertFalse(
            config.enable_bbox_refinement
        )


class PredictionConstructionTests(unittest.TestCase):

    def test_success_prediction(self):
        prediction = build_prediction(
            DOCUMENT_ID,
            [make_field()],
            1.25,
            [],
            True,
        )

        self.assertEqual(
            prediction["status"], "success"
        )

        self.assertEqual(
            prediction["method"], "improved"
        )

        self.assertEqual(
            prediction["dataset_split"],
            "development",
        )

        self.assertEqual(
            prediction["pages_processed"], [1]
        )

        self.assertEqual(
            len(prediction["fields"]), 1
        )

    def test_partial_prediction(self):
        prediction = build_prediction(
            DOCUMENT_ID,
            [make_field()],
            1.0,
            ["Alternative OCR failed"],
            True,
        )

        self.assertEqual(
            prediction["status"], "partial"
        )

        self.assertEqual(
            len(prediction["fields"]), 1
        )

    def test_failed_prediction_removes_fields(self):
        prediction = build_prediction(
            DOCUMENT_ID,
            [make_field()],
            1.0,
            ["OCR failed"],
            False,
            failed=True,
        )

        self.assertEqual(
            prediction["status"], "failed"
        )

        self.assertEqual(
            prediction["fields"], []
        )

        self.assertEqual(
            prediction["pages_processed"], []
        )

    def test_failed_prediction_requires_error(self):
        with self.assertRaises(ValueError):
            build_prediction(
                DOCUMENT_ID,
                [],
                1.0,
                [],
                False,
                failed=True,
            )

    def test_success_requires_processed_page(self):
        with self.assertRaises(ValueError):
            build_prediction(
                DOCUMENT_ID,
                [],
                1.0,
                [],
                False,
            )

    def test_runtime_rounding(self):
        prediction = build_prediction(
            DOCUMENT_ID,
            [],
            1.123456789,
            [],
            True,
        )

        self.assertEqual(
            prediction["processing_time_seconds"],
            1.123457,
        )

    def test_empty_fields_allowed(self):
        prediction = build_prediction(
            DOCUMENT_ID,
            [],
            1.0,
            [],
            True,
        )

        self.assertEqual(
            prediction["status"], "success"
        )

        self.assertEqual(
            prediction["fields"], []
        )


class ImprovedExtractorTests(unittest.TestCase):

    def setUp(self):
        self.engine = Mock()

        self.engine.variants = [
            SimpleNamespace(name="contrast"),
            SimpleNamespace(name="sparse_text"),
        ]

        self.engine.engine.recognize.return_value = (
            make_ocr_result()
        )

        self.engine.recognize_variant.side_effect = (
            lambda *args: {
                "result": make_ocr_result()
            }
        )

        self.validator = Mock()

        self.split_patch = patch(
            "improved_extractor.load_development_ids",
            return_value=[DOCUMENT_ID],
        )

        self.generator_patch = patch(
            "improved_extractor.SpatialCandidateGenerator"
        )

        self.split_patch.start()
        self.generator_class = (
            self.generator_patch.start()
        )

        self.addCleanup(self.split_patch.stop)
        self.addCleanup(self.generator_patch.stop)

    def create_extractor(self, config=None):
        return ImprovedExtractor(
            config=config,
            engine=self.engine,
            validator=self.validator,
        )

    def test_development_document_allowed(self):
        extractor = self.create_extractor()

        extractor.validate_document(DOCUMENT_ID)

    def test_non_development_document_rejected(self):
        extractor = self.create_extractor()

        with self.assertRaises(ValueError):
            extractor.validate_document("held_out")

    def test_non_development_predict_rejected(self):
        extractor = self.create_extractor()

        with self.assertRaises(ValueError):
            extractor.predict("held_out")

        self.engine.engine.recognize.assert_not_called()

    def test_missing_variant_rejected(self):
        self.engine.variants = []

        with self.assertRaises(RuntimeError):
            self.create_extractor()

    def test_configuration_serialization(self):
        extractor = self.create_extractor()

        config = extractor.configuration()

        self.assertIn("pipeline", config)
        self.assertIn("spatial", config)
        self.assertIn("scoring", config)
        self.assertIn("refinement", config)

    def test_collect_all_sources(self):
        extractor = self.create_extractor()

        results, reports, errors = (
            extractor.collect_ocr(DOCUMENT_ID)
        )

        self.assertEqual(
            set(results),
            {"control", "contrast", "sparse_text"},
        )

        self.assertEqual(len(reports), 3)
        self.assertEqual(errors, [])

        self.assertEqual(
            self.engine.recognize_variant.call_count,
            2,
        )

    def test_control_only_skips_alternatives(self):
        extractor = self.create_extractor(
            ImprovedConfig(
                alternative_sources=()
            )
        )

        results, _, errors = (
            extractor.collect_ocr(DOCUMENT_ID)
        )

        self.assertEqual(
            set(results), {"control"}
        )

        self.assertEqual(errors, [])

        self.engine.recognize_variant.assert_not_called()

    def test_missing_cache_hit_rejected(self):
        result = make_ocr_result()
        result["cache_hit"] = False

        self.engine.engine.recognize.return_value = (
            result
        )

        extractor = self.create_extractor()

        with self.assertRaises(RuntimeError):
            extractor.collect_ocr(DOCUMENT_ID)

    def test_incomplete_original_ocr_rejected(self):
        result = make_ocr_result()
        result["ocr_completed"] = False

        self.engine.engine.recognize.return_value = (
            result
        )

        extractor = self.create_extractor()

        with self.assertRaises(RuntimeError):
            extractor.collect_ocr(DOCUMENT_ID)

    def test_empty_original_words_reported(self):
        result = make_ocr_result()
        result["words"] = []

        self.engine.engine.recognize.return_value = (
            result
        )

        extractor = self.create_extractor()

        _, _, errors = extractor.collect_ocr(
            DOCUMENT_ID
        )

        self.assertTrue(errors)

    def test_alternative_failure_preserves_control(self):
        self.engine.recognize_variant.side_effect = (
            RuntimeError("OCR unavailable")
        )

        extractor = self.create_extractor()

        results, reports, errors = (
            extractor.collect_ocr(DOCUMENT_ID)
        )

        self.assertEqual(
            set(results), {"control"}
        )

        self.assertEqual(len(errors), 2)

        self.assertEqual(
            reports["contrast"]["status"],
            "failed",
        )

    def test_alternative_identity_mismatch(self):
        result = make_ocr_result()
        result["document_id"] = "wrong_document"

        self.engine.recognize_variant.side_effect = (
            None
        )

        self.engine.recognize_variant.return_value = {
            "result": result
        }

        extractor = self.create_extractor()

        results, _, errors = (
            extractor.collect_ocr(DOCUMENT_ID)
        )

        self.assertEqual(
            set(results), {"control"}
        )

        self.assertEqual(len(errors), 2)

    def test_alternative_dimension_mismatch(self):
        result = make_ocr_result()
        result["image_width"] = 2000

        self.engine.recognize_variant.side_effect = (
            None
        )

        self.engine.recognize_variant.return_value = {
            "result": result
        }

        extractor = self.create_extractor()

        results, _, errors = (
            extractor.collect_ocr(DOCUMENT_ID)
        )

        self.assertEqual(
            set(results), {"control"}
        )

        self.assertEqual(len(errors), 2)

    def test_missing_control_result_rejected(self):
        extractor = self.create_extractor()

        with self.assertRaises(ValueError):
            extractor.extract_from_ocr({})

    def test_successful_prediction(self):
        extractor = self.create_extractor()

        with patch.object(
            extractor,
            "extract_from_ocr",
            return_value={
                "fields": [make_field()]
            },
        ):
            prediction, report = extractor.predict(
                DOCUMENT_ID
            )

        self.assertEqual(
            prediction["status"], "success"
        )

        self.assertEqual(
            report["field_count"], 1
        )

        self.assertFalse(
            report["ground_truth_used"]
        )

        self.validator.validate_or_raise.assert_called_once()

    def test_partial_prediction_after_ocr_failure(self):
        extractor = self.create_extractor()

        self.engine.recognize_variant.side_effect = (
            RuntimeError("OCR unavailable")
        )

        with patch.object(
            extractor,
            "extract_from_ocr",
            return_value={
                "fields": [make_field()]
            },
        ):
            prediction, _ = extractor.predict(
                DOCUMENT_ID
            )

        self.assertEqual(
            prediction["status"], "partial"
        )

        self.assertEqual(
            len(prediction["fields"]), 1
        )

    def test_extraction_failure_preserved(self):
        extractor = self.create_extractor()

        with patch.object(
            extractor,
            "extract_from_ocr",
            side_effect=RuntimeError(
                "Extraction failed"
            ),
        ):
            prediction, report = extractor.predict(
                DOCUMENT_ID
            )

        self.assertEqual(
            prediction["status"], "failed"
        )

        self.assertEqual(
            prediction["fields"], []
        )

        self.assertTrue(report["errors"])

    def test_validator_failure_not_silenced(self):
        extractor = self.create_extractor()

        self.validator.validate_or_raise.side_effect = (
            ValueError("Invalid prediction")
        )

        with patch.object(
            extractor,
            "extract_from_ocr",
            return_value={"fields": []},
        ):
            with self.assertRaises(ValueError):
                extractor.predict(DOCUMENT_ID)

    @patch("improved_extractor.to_prediction_fields")
    @patch("improved_extractor.refine_selected_candidates")
    @patch("improved_extractor.rank_and_select")
    @patch("improved_extractor.serialize_candidate")
    def test_candidate_accounting(
        self,
        serialize,
        rank,
        refine,
        convert,
    ):
        extractor = self.create_extractor()

        extractor.generator.generate_multiple.return_value = [
            {"candidate": 1},
            {"candidate": 2},
        ]

        serialize.side_effect = lambda item: item

        rank.return_value = {
            "selected": [{"candidate": 1}],
            "rejected": [{"candidate": 2}],
            "ambiguous_alternatives": [],
        }

        refine.return_value = [
            {"candidate": 1}
        ]

        convert.return_value = [make_field()]

        result = extractor.extract_from_ocr({
            "control": make_ocr_result()
        })

        self.assertEqual(
            result["candidate_count"], 2
        )

        self.assertEqual(
            result["selected_count"], 1
        )

        self.assertEqual(
            result["rejected_count"], 1
        )

        self.assertEqual(
            len(result["fields"]), 1
        )

    @patch("improved_extractor.rank_and_select")
    @patch("improved_extractor.serialize_candidate")
    def test_invalid_candidate_accounting_rejected(
        self,
        serialize,
        rank,
    ):
        extractor = self.create_extractor()

        extractor.generator.generate_multiple.return_value = [
            {"candidate": 1}
        ]

        serialize.side_effect = lambda item: item

        rank.return_value = {
            "selected": [],
            "rejected": [],
            "ambiguous_alternatives": [],
        }

        with self.assertRaises(RuntimeError):
            extractor.extract_from_ocr({
                "control": make_ocr_result()
            })

    @patch("improved_extractor.to_prediction_fields")
    @patch("improved_extractor.refine_selected_candidates")
    @patch("improved_extractor.rank_and_select")
    @patch("improved_extractor.serialize_candidate")
    def test_refinement_can_be_disabled(
        self,
        serialize,
        rank,
        refine,
        convert,
    ):
        extractor = self.create_extractor(
            ImprovedConfig(
                enable_bbox_refinement=False
            )
        )

        extractor.generator.generate_multiple.return_value = [
            {"candidate": 1}
        ]

        serialize.side_effect = lambda item: item

        rank.return_value = {
            "selected": [{"candidate": 1}],
            "rejected": [],
            "ambiguous_alternatives": [],
        }

        convert.return_value = [make_field()]

        extractor.extract_from_ocr({
            "control": make_ocr_result()
        })

        refine.assert_not_called()

    @patch("improved_extractor.to_prediction_fields")
    @patch("improved_extractor.refine_selected_candidates")
    @patch("improved_extractor.rank_and_select")
    @patch("improved_extractor.serialize_candidate")
    def test_duplicate_fields_removed(
        self,
        serialize,
        rank,
        refine,
        convert,
    ):
        extractor = self.create_extractor()

        candidates = [
            {"candidate": 1},
            {"candidate": 2},
        ]

        extractor.generator.generate_multiple.return_value = (
            candidates
        )

        serialize.side_effect = lambda item: item

        rank.return_value = {
            "selected": candidates,
            "rejected": [],
            "ambiguous_alternatives": [],
        }

        refine.return_value = candidates

        convert.return_value = [
            make_field(),
            make_field(),
        ]

        result = extractor.extract_from_ocr({
            "control": make_ocr_result()
        })

        self.assertEqual(
            len(result["fields"]), 1
        )

        self.assertEqual(
            result["duplicate_fields_removed"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
