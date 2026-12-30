
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


from run_improved import (
    EXPECTED_FIELD_HASH,
    EXPECTED_SPLIT_HASH,
    fingerprints,
    run_improved,
    save_json,
    sha256_file,
    summarize_predictions,
    validate_document_ids,
    validate_run_id,
    verify_frozen_inputs,
)


def make_prediction(
    document_id="doc1",
    status="success",
    fields=None,
    runtime=1.0,
):
    return {
        "document_id": document_id,
        "status": status,
        "fields": (
            [{"field_name": "invoice_number"}]
            if fields is None
            else fields
        ),
        "processing_time_seconds": runtime,
    }


def make_diagnostics(
    document_id="doc1",
    candidates=2,
    selected=1,
    rejected=1,
    duplicates=0,
):
    return {
        "document_id": document_id,
        "extraction": {
            "candidate_count": candidates,
            "selected_count": selected,
            "rejected_count": rejected,
            "duplicate_fields_removed": duplicates,
            "changed_bbox_count": selected,
            "ambiguous_count": 0,
        },
        "ocr_sources": {
            "control": {
                "cache_hit": True,
                "status": "success",
            },
            "contrast": {
                "status": "success",
            },
        },
    }


class RunIDTests(unittest.TestCase):

    def test_valid_run_id(self):
        validate_run_id("improved_dev_v1")

    def test_valid_hyphen(self):
        validate_run_id("improved-dev-v1")

    def test_empty_run_id_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("")

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("../outside")

    def test_absolute_path_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("/tmp/output")

    def test_whitespace_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("invalid run")

    def test_long_run_id_rejected(self):
        with self.assertRaises(ValueError):
            validate_run_id("a" * 81)


class DocumentValidationTests(unittest.TestCase):

    def setUp(self):
        self.development = {"doc1", "doc2", "doc3"}

    def test_valid_documents_sorted(self):
        result = validate_document_ids(
            ["doc3", "doc1"],
            self.development,
        )

        self.assertEqual(
            result, ["doc1", "doc3"]
        )

    def test_empty_documents_rejected(self):
        with self.assertRaises(ValueError):
            validate_document_ids(
                [], self.development
            )

    def test_duplicate_documents_rejected(self):
        with self.assertRaises(ValueError):
            validate_document_ids(
                ["doc1", "doc1"],
                self.development,
            )

    def test_held_out_document_rejected(self):
        with self.assertRaises(ValueError):
            validate_document_ids(
                ["doc1", "test_doc"],
                self.development,
            )


class ArtifactTests(unittest.TestCase):

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.txt"

            path.write_bytes(b"sample")

            expected = hashlib.sha256(
                b"sample"
            ).hexdigest()

            self.assertEqual(
                sha256_file(path), expected
            )

    def test_save_json_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = (
                Path(folder)
                / "nested"
                / "sample.json"
            )

            expected = {
                "document_id": "doc1",
                "value": 123,
            }

            save_json(path, expected)

            actual = json.loads(
                path.read_text(encoding="utf-8")
            )

            self.assertEqual(actual, expected)

    def test_save_json_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.json"

            save_json(path, {"value": 1})

            self.assertFalse(
                path.with_suffix(".json.tmp").exists()
            )

    def test_fingerprints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            path = root / "sample.txt"
            path.write_bytes(b"sample")

            with patch("run_improved.ROOT", root):
                result = fingerprints(
                    ["sample.txt"]
                )

            self.assertEqual(
                result["sample.txt"],
                sha256_file(path),
            )

    @patch("run_improved.fingerprints")
    def test_frozen_inputs_accepted(self, mocked):
        mocked.return_value = {
            "artifacts/dataset_split.json":
                EXPECTED_SPLIT_HASH,
            "schemas/field_config.json":
                EXPECTED_FIELD_HASH,
        }

        self.assertEqual(
            verify_frozen_inputs(),
            mocked.return_value,
        )

    @patch("run_improved.fingerprints")
    def test_changed_split_rejected(self, mocked):
        mocked.return_value = {
            "artifacts/dataset_split.json": "wrong",
            "schemas/field_config.json":
                EXPECTED_FIELD_HASH,
        }

        with self.assertRaises(RuntimeError):
            verify_frozen_inputs()

    @patch("run_improved.fingerprints")
    def test_changed_field_config_rejected(
        self, mocked
    ):
        mocked.return_value = {
            "artifacts/dataset_split.json":
                EXPECTED_SPLIT_HASH,
            "schemas/field_config.json": "wrong",
        }

        with self.assertRaises(RuntimeError):
            verify_frozen_inputs()


class BatchStatisticsTests(unittest.TestCase):

    def test_single_document_statistics(self):
        result = summarize_predictions(
            [make_prediction()],
            [make_diagnostics()],
        )

        self.assertEqual(
            result["document_count"], 1
        )

        self.assertEqual(
            result["total_predicted_fields"], 1
        )

        self.assertEqual(
            result["candidate_count"], 2
        )

        self.assertEqual(
            result["selected_count"], 1
        )

        self.assertEqual(
            result["rejected_count"], 1
        )

    def test_status_counts(self):
        result = summarize_predictions(
            [
                make_prediction("doc1"),
                make_prediction(
                    "doc2",
                    status="partial",
                ),
                make_prediction(
                    "doc3",
                    status="failed",
                    fields=[],
                ),
            ],
            [
                make_diagnostics("doc1"),
                make_diagnostics("doc2"),
                {"document_id": "doc3"},
            ],
        )

        self.assertEqual(
            result["status_counts"],
            {
                "success": 1,
                "partial": 1,
                "failed": 1,
            },
        )

    def test_processing_time_statistics(self):
        result = summarize_predictions(
            [
                make_prediction(
                    "doc1", runtime=1.0
                ),
                make_prediction(
                    "doc2", runtime=3.0
                ),
            ],
            [
                make_diagnostics("doc1"),
                make_diagnostics("doc2"),
            ],
        )

        self.assertEqual(
            result["total_processing_seconds"], 4.0
        )

        self.assertEqual(
            result["mean_processing_seconds"], 2.0
        )

        self.assertEqual(
            result["maximum_processing_seconds"],
            3.0,
        )

    def test_cache_hit_count(self):
        result = summarize_predictions(
            [make_prediction()],
            [make_diagnostics()],
        )

        self.assertEqual(
            result["baseline_cache_hits"], 1
        )

    def test_ocr_source_count(self):
        result = summarize_predictions(
            [make_prediction()],
            [make_diagnostics()],
        )

        self.assertEqual(
            result["ocr_source_counts"],
            {"control": 1, "contrast": 1},
        )

    def test_failed_ocr_source_not_counted(self):
        diagnostics = make_diagnostics()

        diagnostics["ocr_sources"]["contrast"] = {
            "status": "failed"
        }

        result = summarize_predictions(
            [make_prediction()],
            [diagnostics],
        )

        self.assertEqual(
            result["ocr_source_counts"],
            {"control": 1},
        )

    def test_mismatched_record_counts_rejected(self):
        with self.assertRaises(ValueError):
            summarize_predictions(
                [make_prediction()],
                [],
            )

    def test_mismatched_document_identity_rejected(
        self,
    ):
        with self.assertRaises(ValueError):
            summarize_predictions(
                [make_prediction("doc1")],
                [make_diagnostics("doc2")],
            )

    def test_invalid_candidate_accounting_rejected(
        self,
    ):
        with self.assertRaises(RuntimeError):
            summarize_predictions(
                [make_prediction()],
                [
                    make_diagnostics(
                        candidates=5,
                        selected=1,
                        rejected=1,
                    )
                ],
            )

    def test_invalid_field_accounting_rejected(self):
        with self.assertRaises(RuntimeError):
            summarize_predictions(
                [make_prediction()],
                [
                    make_diagnostics(
                        candidates=3,
                        selected=2,
                        rejected=1,
                    )
                ],
            )

    def test_duplicate_removal_accounting(self):
        result = summarize_predictions(
            [make_prediction()],
            [
                make_diagnostics(
                    candidates=3,
                    selected=2,
                    rejected=1,
                    duplicates=1,
                )
            ],
        )

        self.assertEqual(
            result["duplicate_fields_removed"], 1
        )

        self.assertEqual(
            result["total_predicted_fields"], 1
        )

    def test_empty_batch_statistics(self):
        result = summarize_predictions([], [])

        self.assertEqual(
            result["document_count"], 0
        )

        self.assertEqual(
            result["mean_processing_seconds"], 0
        )

    def test_all_field_categories_present(self):
        result = summarize_predictions(
            [make_prediction()],
            [make_diagnostics()],
        )

        self.assertEqual(
            set(result["field_counts"]),
            {
                "invoice_date",
                "invoice_number",
                "total_amount",
                "amount_due",
                "purchase_order",
            },
        )


class BatchGuardTests(unittest.TestCase):

    def setUp(self):
        self.ids = [
            f"doc{i:03d}"
            for i in range(200)
        ]

    def test_invalid_run_id_rejected_before_execution(
        self,
    ):
        with self.assertRaises(ValueError):
            run_improved("../invalid")

    @patch("run_improved.load_development_ids")
    def test_invalid_development_size_rejected(
        self, mocked
    ):
        mocked.return_value = ["doc1"]

        with self.assertRaises(RuntimeError):
            run_improved("sample")

    @patch("run_improved.load_development_ids")
    def test_non_development_batch_rejected(
        self, mocked
    ):
        mocked.return_value = self.ids

        with self.assertRaises(ValueError):
            run_improved(
                "sample",
                document_ids=["test_document"],
            )

    @patch("run_improved.load_development_ids")
    def test_existing_output_rejected(
        self, mocked
    ):
        mocked.return_value = self.ids

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)

            (output / "existing").mkdir()

            with patch(
                "run_improved.OUTPUT_ROOT",
                output,
            ):
                with self.assertRaises(
                    FileExistsError
                ):
                    run_improved(
                        "existing",
                        document_ids=[self.ids[0]],
                    )

    @patch("run_improved.load_development_ids")
    @patch("run_improved.verify_frozen_inputs")
    @patch("run_improved.fingerprints")
    @patch("run_improved.cache_snapshot")
    def test_incomplete_cache_rejected(
        self,
        cache,
        hashes,
        frozen,
        split,
    ):
        split.return_value = self.ids
        frozen.return_value = {}
        hashes.return_value = {}
        cache.return_value = {}

        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "run_improved.OUTPUT_ROOT",
                Path(folder),
            ):
                with self.assertRaises(RuntimeError):
                    run_improved(
                        "sample",
                        document_ids=[self.ids[0]],
                    )


if __name__ == "__main__":
    unittest.main()
