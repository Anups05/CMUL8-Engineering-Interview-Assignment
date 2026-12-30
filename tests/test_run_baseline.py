import copy
import json
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src"),
)

from run_baseline import (
    EXPECTED_FIELDS,
    compare_integration_predictions,
    create_failure_prediction,
    process_document,
    publish_artifacts,
    stable_prediction,
    summarize_predictions,
    validate_batch_coverage,
    validate_prediction_identity,
    validate_run_id,
    validate_split,
)

from validate_predictions import PredictionValidator


def make_field(
    field_name="invoice_number",
    confidence=0.9,
):
    return {
        "field_name": field_name,
        "raw_text": "12345",
        "normalized_text": "12345",
        "page_number": 1,
        "bbox": {
            "xmin": 10,
            "ymin": 20,
            "xmax": 100,
            "ymax": 40,
        },
        "confidence": confidence,
    }


def make_prediction(
    document_id="dev001",
    fields=None,
    status="success",
):
    if fields is None:
        fields = [make_field()]

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "development",
        "method": "baseline",
        "status": status,
        "processing_time_seconds": 0.01,
        "pages_processed": [1],
        "fields": fields,
        "errors": [],
    }


def make_document_report(
    prediction,
    cache_status="hit",
):
    return {
        "document_id":
            prediction["document_id"],
        "status":
            prediction["status"],
        "field_count":
            len(prediction["fields"]),
        "field_names": [
            field["field_name"]
            for field in prediction["fields"]
        ],
        "cache_status":
            cache_status,
        "ocr_status":
            "completed",
        "recognized_words":
            100,
        "ocr_retrieval_seconds":
            0.1,
        "extraction_wall_seconds":
            0.01,
        "prediction_processing_seconds":
            prediction["processing_time_seconds"],
        "pipeline_wall_seconds":
            0.12,
        "error_stage":
            None,
        "error_type":
            None,
    }


def make_split():
    return {
        "development": [
            f"dev{index:03d}"
            for index in range(200)
        ],
        "test": [
            f"test{index:03d}"
            for index in range(150)
        ],
    }


def make_ocr_result(
    document_id="dev001",
):
    return {
        "document_id": document_id,
        "dataset_split": "development",
        "page_number": 1,
        "ocr_completed": True,
        "cache_status": "hit",
        "status": "completed",
        "words": [
            {"text": "Invoice"},
            {"text": "12345"},
        ],
    }


class TestRunID(unittest.TestCase):

    def test_valid_run_id(self):
        validate_run_id(
            "baseline_dev_v1"
        )

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id(
                "../invalid"
            )

    def test_empty_run_id_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("")

    def test_spaces_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id(
                "baseline run"
            )

    def test_long_run_id_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id(
                "a" * 81
            )


class TestSplitValidation(unittest.TestCase):

    def test_valid_split(self):
        document_ids = validate_split(
            make_split()
        )

        self.assertEqual(
            len(document_ids),
            200,
        )

    def test_sorted_document_ids(self):
        split = make_split()

        split["development"].reverse()

        result = validate_split(split)

        self.assertEqual(
            result,
            sorted(result),
        )

    def test_incomplete_development_split(self):
        split = make_split()

        split["development"].pop()

        with self.assertRaises(ValueError):
            validate_split(split)

    def test_incomplete_test_split(self):
        split = make_split()

        split["test"].pop()

        with self.assertRaises(ValueError):
            validate_split(split)

    def test_duplicate_development_id(self):
        split = make_split()

        split["development"][1] = (
            split["development"][0]
        )

        with self.assertRaises(ValueError):
            validate_split(split)

    def test_split_overlap_rejected(self):
        split = make_split()

        split["test"][0] = (
            split["development"][0]
        )

        with self.assertRaises(ValueError):
            validate_split(split)


class TestFailurePrediction(unittest.TestCase):

    def test_failure_record(self):
        prediction = create_failure_prediction(
            "dev001",
            0.25,
            "ocr_failed: RuntimeError",
        )

        self.assertEqual(
            prediction["status"],
            "failed",
        )

        self.assertEqual(
            prediction["fields"],
            [],
        )

        self.assertEqual(
            prediction["pages_processed"],
            [],
        )

        self.assertEqual(
            len(prediction["errors"]),
            1,
        )

    def test_failure_after_ocr(self):
        prediction = create_failure_prediction(
            "dev001",
            0.25,
            "extraction_failed: RuntimeError",
            pages_processed=[1],
        )

        self.assertEqual(
            prediction["pages_processed"],
            [1],
        )

    def test_negative_runtime_rejected(self):
        with self.assertRaises(ValueError):
            create_failure_prediction(
                "dev001",
                -1,
                "error",
            )

    def test_nonfinite_runtime_rejected(self):
        with self.assertRaises(ValueError):
            create_failure_prediction(
                "dev001",
                float("nan"),
                "error",
            )

    def test_empty_error_rejected(self):
        with self.assertRaises(ValueError):
            create_failure_prediction(
                "dev001",
                0.1,
                "",
            )

    def test_real_validator_accepts_failure(self):
        validator = PredictionValidator()

        document_id = sorted(
            validator.split_ids["development"]
        )[0]

        prediction = create_failure_prediction(
            document_id,
            0.1,
            "ocr_failed: RuntimeError",
        )

        validator.validate_or_raise(
            prediction
        )

    def test_real_validator_accepts_extraction_failure(self):
        validator = PredictionValidator()

        document_id = sorted(
            validator.split_ids["development"]
        )[0]

        prediction = create_failure_prediction(
            document_id,
            0.1,
            "extraction_failed: RuntimeError",
            pages_processed=[1],
        )

        validator.validate_or_raise(
            prediction
        )


class TestPredictionIdentity(unittest.TestCase):

    def test_valid_prediction_identity(self):
        validate_prediction_identity(
            make_prediction(),
            "dev001",
        )

    def test_wrong_document_rejected(self):
        with self.assertRaises(ValueError):
            validate_prediction_identity(
                make_prediction(),
                "dev002",
            )

    def test_wrong_split_rejected(self):
        prediction = make_prediction()

        prediction["dataset_split"] = "test"

        with self.assertRaises(ValueError):
            validate_prediction_identity(
                prediction,
                "dev001",
            )

    def test_wrong_method_rejected(self):
        prediction = make_prediction()

        prediction["method"] = "improved"

        with self.assertRaises(ValueError):
            validate_prediction_identity(
                prediction,
                "dev001",
            )

    def test_wrong_page_rejected(self):
        prediction = make_prediction()

        prediction["pages_processed"] = [2]

        with self.assertRaises(ValueError):
            validate_prediction_identity(
                prediction,
                "dev001",
            )

    def test_duplicate_field_rejected(self):
        prediction = make_prediction(
            fields=[
                make_field(),
                make_field(),
            ],
        )

        with self.assertRaises(ValueError):
            validate_prediction_identity(
                prediction,
                "dev001",
            )


class TestDocumentProcessing(unittest.TestCase):

    def setUp(self):
        self.engine = Mock()
        self.extractor = Mock()
        self.validator = Mock()

        self.engine.recognize.return_value = (
            make_ocr_result()
        )

        self.extractor.predict.return_value = (
            make_prediction()
        )

    def test_successful_processing(self):
        prediction, report = process_document(
            "dev001",
            self.engine,
            self.extractor,
            self.validator,
        )

        self.assertEqual(
            prediction["status"],
            "success",
        )

        self.assertEqual(
            report["cache_status"],
            "hit",
        )

        self.assertEqual(
            report["recognized_words"],
            2,
        )

        self.engine.recognize.assert_called_once_with(
            "dev001",
            page_number=1,
        )

        self.validator.validate_or_raise.assert_called_once_with(
            prediction
        )

    def test_ocr_failure_recorded(self):
        self.engine.recognize.side_effect = (
            RuntimeError("Synthetic OCR failure")
        )

        prediction, report = process_document(
            "dev001",
            self.engine,
            self.extractor,
            self.validator,
        )

        self.assertEqual(
            prediction["status"],
            "failed",
        )

        self.assertEqual(
            prediction["pages_processed"],
            [],
        )

        self.assertEqual(
            report["error_stage"],
            "ocr",
        )

        self.extractor.predict.assert_not_called()

    def test_extraction_failure_recorded(self):
        self.extractor.predict.side_effect = (
            RuntimeError("Synthetic extraction failure")
        )

        prediction, report = process_document(
            "dev001",
            self.engine,
            self.extractor,
            self.validator,
        )

        self.assertEqual(
            prediction["status"],
            "failed",
        )

        self.assertEqual(
            prediction["pages_processed"],
            [1],
        )

        self.assertEqual(
            report["error_stage"],
            "extraction",
        )

    def test_invalid_document_rejected_before_ocr(self):
        self.engine.validate_document.side_effect = (
            ValueError("Non-development document")
        )

        with self.assertRaises(ValueError):
            process_document(
                "test001",
                self.engine,
                self.extractor,
                self.validator,
            )

        self.engine.recognize.assert_not_called()

    def test_invalid_prediction_aborts(self):
        self.validator.validate_or_raise.side_effect = (
            ValueError("Invalid prediction")
        )

        with self.assertRaises(ValueError):
            process_document(
                "dev001",
                self.engine,
                self.extractor,
                self.validator,
            )

    def test_success_without_fields_preserved(self):
        self.extractor.predict.return_value = (
            make_prediction(fields=[])
        )

        prediction, report = process_document(
            "dev001",
            self.engine,
            self.extractor,
            self.validator,
        )

        self.assertEqual(
            prediction["status"],
            "success",
        )

        self.assertEqual(
            report["field_count"],
            0,
        )

    def test_partial_prediction_preserved(self):
        self.extractor.predict.return_value = (
            make_prediction(
                status="partial",
                fields=[],
            )
        )

        prediction, report = process_document(
            "dev001",
            self.engine,
            self.extractor,
            self.validator,
        )

        self.assertEqual(
            prediction["status"],
            "partial",
        )

        self.assertEqual(
            report["status"],
            "partial",
        )


class TestBatchCoverage(unittest.TestCase):

    def test_complete_coverage(self):
        predictions = [
            make_prediction("dev001"),
            make_prediction("dev002"),
        ]

        validate_batch_coverage(
            predictions,
            ["dev001", "dev002"],
            {"test001"},
        )

    def test_missing_document_rejected(self):
        with self.assertRaises(ValueError):
            validate_batch_coverage(
                [make_prediction("dev001")],
                ["dev001", "dev002"],
                {"test001"},
            )

    def test_duplicate_document_rejected(self):
        predictions = [
            make_prediction("dev001"),
            make_prediction("dev001"),
        ]

        with self.assertRaises(ValueError):
            validate_batch_coverage(
                predictions,
                ["dev001", "dev002"],
                {"test001"},
            )

    def test_held_out_document_rejected(self):
        with self.assertRaises(ValueError):
            validate_batch_coverage(
                [make_prediction("test001")],
                ["test001"],
                {"test001"},
            )

    def test_unsorted_predictions_rejected(self):
        predictions = [
            make_prediction("dev002"),
            make_prediction("dev001"),
        ]

        with self.assertRaises(ValueError):
            validate_batch_coverage(
                predictions,
                ["dev001", "dev002"],
                {"test001"},
            )


class TestIntegrationComparison(unittest.TestCase):

    def test_runtime_difference_ignored(self):
        first = make_prediction()

        second = copy.deepcopy(first)

        second["processing_time_seconds"] = 5.0

        self.assertEqual(
            stable_prediction(first),
            stable_prediction(second),
        )

    def test_original_prediction_unchanged(self):
        prediction = make_prediction()

        original = copy.deepcopy(
            prediction
        )

        stable_prediction(prediction)

        self.assertEqual(
            prediction,
            original,
        )

    def test_matching_prediction(self):
        prediction = make_prediction()

        results = compare_integration_predictions(
            [prediction],
            [copy.deepcopy(prediction)],
        )

        self.assertTrue(
            results[0]["prediction_matches"]
        )

    def test_changed_value_detected(self):
        first = make_prediction()

        second = copy.deepcopy(first)

        second["fields"][0]["normalized_text"] = (
            "99999"
        )

        results = compare_integration_predictions(
            [first],
            [second],
        )

        self.assertFalse(
            results[0]["prediction_matches"]
        )

    def test_missing_sample_detected(self):
        results = compare_integration_predictions(
            [],
            [make_prediction()],
        )

        self.assertFalse(
            results[0]["prediction_matches"]
        )


class TestBatchStatistics(unittest.TestCase):

    def test_field_counts(self):
        predictions = [
            make_prediction("dev001"),
            make_prediction(
                "dev002",
                fields=[
                    make_field(
                        "purchase_order"
                    )
                ],
            ),
        ]

        reports = [
            make_document_report(prediction)
            for prediction in predictions
        ]

        summary = summarize_predictions(
            predictions,
            reports,
        )

        self.assertEqual(
            summary["total_extracted_fields"],
            2,
        )

        self.assertEqual(
            summary["field_prediction_counts"][
                "invoice_number"
            ],
            1,
        )

        self.assertEqual(
            summary["field_prediction_counts"][
                "purchase_order"
            ],
            1,
        )

    def test_all_selected_fields_reported(self):
        prediction = make_prediction()

        summary = summarize_predictions(
            [prediction],
            [make_document_report(prediction)],
        )

        self.assertEqual(
            set(summary["field_prediction_counts"]),
            set(EXPECTED_FIELDS),
        )

    def test_empty_success_counted(self):
        prediction = make_prediction(
            fields=[]
        )

        summary = summarize_predictions(
            [prediction],
            [make_document_report(prediction)],
        )

        self.assertEqual(
            summary["documents_without_fields"],
            1,
        )

        self.assertEqual(
            summary[
                "successful_documents_without_fields"
            ],
            1,
        )

    def test_empty_confidence_statistics(self):
        prediction = make_prediction(
            fields=[]
        )

        summary = summarize_predictions(
            [prediction],
            [make_document_report(prediction)],
        )

        self.assertIsNone(
            summary["mean_prediction_confidence"]
        )

    def test_low_confidence_count(self):
        prediction = make_prediction(
            fields=[
                make_field(
                    confidence=0.25
                )
            ]
        )

        summary = summarize_predictions(
            [prediction],
            [make_document_report(prediction)],
        )

        self.assertEqual(
            summary["low_confidence_predictions"],
            1,
        )

        self.assertEqual(
            summary["total_extracted_fields"],
            1,
        )

    def test_mean_confidence(self):
        predictions = [
            make_prediction(
                "dev001",
                fields=[
                    make_field(
                        confidence=0.2
                    )
                ],
            ),
            make_prediction(
                "dev002",
                fields=[
                    make_field(
                        confidence=0.8
                    )
                ],
            ),
        ]

        reports = [
            make_document_report(prediction)
            for prediction in predictions
        ]

        summary = summarize_predictions(
            predictions,
            reports,
        )

        self.assertAlmostEqual(
            summary["mean_prediction_confidence"],
            0.5,
        )

    def test_failed_document_counted(self):
        prediction = create_failure_prediction(
            "dev001",
            0.1,
            "ocr_failed: RuntimeError",
        )

        report = make_document_report(
            prediction,
            cache_status="unavailable",
        )

        report["error_stage"] = "ocr"
        report["error_type"] = "RuntimeError"

        summary = summarize_predictions(
            [prediction],
            [report],
        )

        self.assertEqual(
            summary["status_counts"]["failed"],
            1,
        )

        self.assertEqual(
            summary["error_counts"][
                "ocr:RuntimeError"
            ],
            1,
        )

    def test_report_count_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            summarize_predictions(
                [make_prediction()],
                [],
            )

    def test_report_identity_mismatch_rejected(self):
        prediction = make_prediction(
            "dev001"
        )

        report = make_document_report(
            make_prediction("dev002")
        )

        with self.assertRaises(ValueError):
            summarize_predictions(
                [prediction],
                [report],
            )

    def test_cache_statistics(self):
        predictions = [
            make_prediction("dev001"),
            make_prediction("dev002"),
        ]

        reports = [
            make_document_report(
                predictions[0],
                cache_status="hit",
            ),
            make_document_report(
                predictions[1],
                cache_status="miss",
            ),
        ]

        summary = summarize_predictions(
            predictions,
            reports,
        )

        self.assertEqual(
            summary["cache_status_counts"],
            {
                "hit": 1,
                "miss": 1,
            },
        )


class TestArtifactPublishing(unittest.TestCase):

    def test_publish_predictions_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary_root = Path(directory)

            output_dir = (
                temporary_root / "run"
            )

            predictions = [
                make_prediction()
            ]

            summary = {
                "run_id": "run",
            }

            with patch(
                "run_baseline.ROOT",
                temporary_root,
            ):
                publish_artifacts(
                    output_dir,
                    predictions,
                    summary,
                )

            self.assertTrue(
                (output_dir / "predictions.json")
                .is_file()
            )

            self.assertTrue(
                (output_dir / "summary.json")
                .is_file()
            )

            saved = json.loads(
                (output_dir / "predictions.json")
                .read_text(encoding="utf-8")
            )

            self.assertEqual(
                saved,
                predictions,
            )

            self.assertIn(
                "prediction_sha256",
                summary,
            )

    def test_existing_output_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)

            with self.assertRaises(ValueError):
                publish_artifacts(
                    output_dir,
                    [],
                    {},
                )

    def test_failed_publish_cleans_temporary_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary_root = Path(directory)

            output_dir = (
                temporary_root / "run"
            )

            with patch(
                "run_baseline.save_json",
                side_effect=OSError(
                    "Synthetic write failure"
                ),
            ):
                with self.assertRaises(OSError):
                    publish_artifacts(
                        output_dir,
                        [],
                        {},
                    )

            self.assertFalse(
                output_dir.exists()
            )

            self.assertEqual(
                list(temporary_root.iterdir()),
                [],
            )


if __name__ == "__main__":
    unittest.main()