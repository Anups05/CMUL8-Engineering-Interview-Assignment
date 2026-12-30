
import copy
import json
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

import ocr_engine as engine
import verify_ocr as core


DOCUMENT_ID = "synthetic_document"
PAGE_NUMBER = 1
WIDTH = 1000
HEIGHT = 1000


def make_tsv(rows):
    header = "\t".join(core.TSV_COLUMNS)

    return (
        header + "\n"
        + "\n".join(
            "\t".join(str(value) for value in row)
            for row in rows
        )
        + "\n"
    ).encode("utf-8")


def word_row(
    text="12345",
    confidence=90,
    left=100,
    top=100,
    width=50,
    height=20,
    word_number=1,
):
    return [
        5, 1, 1, 1, 1, word_number,
        left, top, width, height,
        confidence, text,
    ]


def make_result():
    raw_tsv = make_tsv([
        word_row("INVOICE", 95),
        word_row(
            "12345",
            85,
            left=160,
            word_number=2,
        ),
    ])

    words, counts, issues = core.extract_words(
        raw_tsv,
        DOCUMENT_ID,
        PAGE_NUMBER,
        WIDTH,
        HEIGHT,
    )

    text = core.reconstruct_text(words)

    return {
        "document_id": DOCUMENT_ID,
        "dataset_split": "development",
        "page_number": PAGE_NUMBER,
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "coordinate_space": "rendered_image_pixels",
        "coordinate_convention": "top_left_origin_xyxy",
        "confidence_scale": "0-100",
        "status": "completed",
        "ocr_completed": True,
        "word_count": len(words),
        "character_count": len(text),
        "text": text,
        "words": words,
        "token_statistics": counts,
        "row_issues": issues,
        "confidence_statistics": core.confidence_statistics(words),
        "ocr_runtime_seconds": 0.1,
    }


def make_identity():
    return engine.build_cache_identity(
        document_id=DOCUMENT_ID,
        page_number=PAGE_NUMBER,
        image_sha256="image_hash",
        input_sha256="input_hash",
        split_sha256="split_hash",
        metadata_sha256="metadata_hash",
        environment={
            "tesseract_version": "synthetic_version",
            "tesseract_executable_sha256": "engine_hash",
            "traineddata_sha256": "language_hash",
            "pillow_version": "synthetic_pillow",
            "python_version": "3.11",
        },
        configuration=dict(engine.CONFIG),
        implementation={
            "ocr_engine_sha256": "module_hash",
            "verification_core_sha256": "parser_hash",
        },
    )


class TestTSVParsing(unittest.TestCase):
    def parse(self, rows):
        return core.extract_words(
            make_tsv(rows),
            DOCUMENT_ID,
            PAGE_NUMBER,
            WIDTH,
            HEIGHT,
        )

    def test_valid_word_coordinates(self):
        words, counts, issues = self.parse([word_row()])

        self.assertEqual(len(words), 1)
        self.assertEqual(counts["valid_word_count"], 1)
        self.assertEqual(issues, [])

        self.assertEqual(
            words[0]["bbox"],
            {
                "xmin": 100,
                "ymin": 100,
                "xmax": 150,
                "ymax": 120,
            },
        )

    def test_non_word_rows_are_excluded(self):
        page_row = [
            1, 1, 0, 0, 0, 0,
            0, 0, WIDTH, HEIGHT, -1, "",
        ]

        words, counts, _ = self.parse([
            page_row,
            word_row(),
        ])

        self.assertEqual(len(words), 1)
        self.assertEqual(counts["non_word_rows"], 1)

    def test_empty_words_are_excluded(self):
        words, counts, _ = self.parse([
            word_row(text=" "),
        ])

        self.assertEqual(words, [])
        self.assertEqual(counts["empty_word_rows"], 1)

    def test_low_confidence_words_are_retained(self):
        words, _, _ = self.parse([
            word_row(confidence=2.5),
        ])

        self.assertEqual(len(words), 1)
        self.assertEqual(words[0]["confidence"], 2.5)

    def test_invalid_confidence_is_rejected(self):
        words, counts, issues = self.parse([
            word_row(confidence=101),
        ])

        self.assertEqual(words, [])
        self.assertEqual(counts["invalid_word_rows"], 1)
        self.assertEqual(
            issues[0]["reason"],
            "invalid_confidence",
        )

    def test_non_finite_confidence_is_rejected(self):
        words, counts, _ = self.parse([
            word_row(confidence="nan"),
        ])

        self.assertEqual(words, [])
        self.assertEqual(counts["invalid_word_rows"], 1)

    def test_out_of_bounds_box_is_rejected(self):
        words, counts, issues = self.parse([
            word_row(left=990, width=50),
        ])

        self.assertEqual(words, [])
        self.assertEqual(counts["invalid_word_rows"], 1)
        self.assertEqual(
            issues[0]["reason"],
            "invalid_bounding_box",
        )

    def test_duplicate_hierarchy_is_rejected(self):
        words, counts, _ = self.parse([
            word_row(),
            word_row(),
        ])

        self.assertEqual(len(words), 1)
        self.assertEqual(counts["invalid_word_rows"], 1)

    def test_invalid_header_is_rejected(self):
        with self.assertRaises(ValueError):
            core.extract_words(
                b"invalid header\n",
                DOCUMENT_ID,
                PAGE_NUMBER,
                WIDTH,
                HEIGHT,
            )

    def test_text_reconstruction(self):
        result = make_result()

        self.assertEqual(
            result["text"],
            "INVOICE 12345",
        )

    def test_confidence_statistics(self):
        result = make_result()
        stats = result["confidence_statistics"]

        self.assertEqual(
            stats["mean_word_confidence"],
            90.0,
        )

        self.assertEqual(
            stats["high_confidence_word_count"],
            2,
        )

        self.assertEqual(
            stats["low_confidence_word_count"],
            0,
        )


class TestResultValidation(unittest.TestCase):
    def validate(self, result):
        return engine.validate_ocr_result(
            result,
            DOCUMENT_ID,
            PAGE_NUMBER,
            WIDTH,
            HEIGHT,
        )

    def test_valid_result(self):
        self.assertTrue(self.validate(make_result()))

    def test_wrong_document_is_rejected(self):
        result = make_result()
        result["document_id"] = "another_document"

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_wrong_page_is_rejected(self):
        result = make_result()
        result["page_number"] = 2

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_wrong_word_count_is_rejected(self):
        result = make_result()
        result["word_count"] = 999

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_invalid_bbox_is_rejected(self):
        result = make_result()
        result["words"][0]["bbox"]["xmax"] = 5000

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_invalid_token_uid_is_rejected(self):
        result = make_result()
        result["words"][0]["token_uid"] = "invalid"

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_modified_text_is_rejected(self):
        result = make_result()
        result["text"] = "modified text"

        with self.assertRaises(ValueError):
            self.validate(result)

    def test_modified_statistics_are_rejected(self):
        result = make_result()

        result["confidence_statistics"][
            "mean_word_confidence"
        ] = 10

        with self.assertRaises(ValueError):
            self.validate(result)


class TestCacheFingerprint(unittest.TestCase):
    def test_identical_identity_has_identical_key(self):
        first = make_identity()
        second = make_identity()

        self.assertEqual(
            engine.fingerprint(first),
            engine.fingerprint(second),
        )

    def test_dictionary_order_does_not_change_key(self):
        first = {"a": 1, "b": 2}
        second = {"b": 2, "a": 1}

        self.assertEqual(
            engine.fingerprint(first),
            engine.fingerprint(second),
        )

    def test_image_change_invalidates_key(self):
        original = make_identity()
        changed = copy.deepcopy(original)

        changed["image_sha256"] = "different_image"

        self.assertNotEqual(
            engine.fingerprint(original),
            engine.fingerprint(changed),
        )

    def test_configuration_change_invalidates_key(self):
        original = make_identity()
        changed = copy.deepcopy(original)

        changed["configuration"]["psm"] = 6

        self.assertNotEqual(
            engine.fingerprint(original),
            engine.fingerprint(changed),
        )

    def test_language_model_change_invalidates_key(self):
        original = make_identity()
        changed = copy.deepcopy(original)

        changed["engine"]["traineddata_sha256"] = "new_model"

        self.assertNotEqual(
            engine.fingerprint(original),
            engine.fingerprint(changed),
        )

    def test_parser_change_invalidates_key(self):
        original = make_identity()
        changed = copy.deepcopy(original)

        changed["implementation"][
            "verification_core_sha256"
        ] = "new_parser"

        self.assertNotEqual(
            engine.fingerprint(original),
            engine.fingerprint(changed),
        )


class TestCacheStorage(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

        self.path = Path(self.temporary.name) / "cache.json"
        self.identity = make_identity()
        self.result = make_result()

    def read(self, identity=None):
        return engine.load_cache(
            self.path,
            self.identity if identity is None else identity,
            DOCUMENT_ID,
            PAGE_NUMBER,
            WIDTH,
            HEIGHT,
        )

    def test_missing_cache(self):
        result, status = self.read()

        self.assertIsNone(result)
        self.assertEqual(status, "miss")

    def test_cache_round_trip(self):
        engine.write_cache(
            self.path,
            self.identity,
            self.result,
        )

        result, status = self.read()

        self.assertEqual(status, "hit")
        self.assertEqual(result, self.result)

    def test_corrupted_json_is_rejected(self):
        self.path.write_text(
            "{invalid json",
            encoding="utf-8",
        )

        result, status = self.read()

        self.assertIsNone(result)
        self.assertEqual(status, "invalid")

    def test_modified_payload_is_rejected(self):
        engine.write_cache(
            self.path,
            self.identity,
            self.result,
        )

        record = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        record["result"]["text"] = "tampered"

        core.save_json(self.path, record)

        result, status = self.read()

        self.assertIsNone(result)
        self.assertEqual(status, "invalid")

    def test_identity_mismatch_is_rejected(self):
        engine.write_cache(
            self.path,
            self.identity,
            self.result,
        )

        changed = copy.deepcopy(self.identity)
        changed["image_sha256"] = "different_image"

        result, status = self.read(changed)

        self.assertIsNone(result)
        self.assertEqual(status, "invalid")

    def test_invalid_geometry_with_updated_checksum(self):
        engine.write_cache(
            self.path,
            self.identity,
            self.result,
        )

        record = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        record["result"]["words"][0]["bbox"]["xmin"] = -100

        record["result_sha256"] = engine.fingerprint(
            record["result"]
        )

        core.save_json(self.path, record)

        result, status = self.read()

        self.assertIsNone(result)
        self.assertEqual(status, "invalid")

    def test_empty_result_is_not_cached(self):
        result = make_result()
        result["status"] = "no_valid_words"

        with self.assertRaises(ValueError):
            engine.write_cache(
                self.path,
                self.identity,
                result,
            )

        self.assertFalse(self.path.exists())


class TestDatasetIsolation(unittest.TestCase):
    def setUp(self):
        self.ocr = engine.OCREngine.__new__(
            engine.OCREngine
        )

        self.ocr.context = {
            "development_ids": {DOCUMENT_ID},
        }

    def test_non_development_document_is_rejected(self):
        with self.assertRaises(ValueError):
            self.ocr.validate_document(
                "held_out_document",
                1,
            )

    def test_non_first_page_is_rejected(self):
        with self.assertRaises(ValueError):
            self.ocr.validate_document(
                DOCUMENT_ID,
                2,
            )

    def test_rejection_occurs_before_image_access(self):
        with patch.object(core, "get_image") as mocked:
            with self.assertRaises(ValueError):
                self.ocr.recognize("held_out_document")

            mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
