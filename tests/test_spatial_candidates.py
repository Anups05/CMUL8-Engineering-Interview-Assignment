
import copy
import sys
import unittest

from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from baseline_extractor import Candidate

from spatial_candidates import (
    SpatialConfig,
    SpatialCandidate,
    SpatialCandidateGenerator,
    candidate_identity,
    deduplicate_candidates,
    reconstruct_visual_lines,
    row_compatibility,
    split_row_segments,
    validate_words,
)


def make_word(
    token_id,
    text,
    x,
    y,
    width=40,
    height=20,
    block=1,
    line=1,
):
    return {
        "token_id": token_id,
        "text": text,
        "confidence": 90.0,
        "page_number": 1,
        "block_number": block,
        "paragraph_number": 1,
        "line_number": line,
        "word_number": token_id,
        "bbox": {
            "xmin": x,
            "ymin": y,
            "xmax": x + width,
            "ymax": y + height,
        },
    }


def make_candidate(
    value="12345",
    score=0.8,
    x=100,
):
    return Candidate(
        field_name="invoice_number",
        raw_text=value,
        normalized_text=value,
        bbox={
            "xmin": x,
            "ymin": 20,
            "xmax": x + 50,
            "ymax": 40,
        },
        confidence=0.9,
        score=score,
        token_ids=(3,),
        label="invoice number",
        relation="same_line",
    )


class TestSpatialCandidates(unittest.TestCase):

    def setUp(self):
        self.config = SpatialConfig()

    def test_empty_words(self):
        self.assertEqual(
            reconstruct_visual_lines([], 1000, 1000),
            [],
        )

    def test_single_word(self):
        words = [
            make_word(1, "Invoice", 20, 20)
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].words), 1)

    def test_merge_different_ocr_blocks(self):
        words = [
            make_word(1, "Invoice", 20, 20, block=1),
            make_word(2, "No", 70, 21, block=2),
            make_word(3, "12345", 120, 20, block=3),
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(len(lines), 1)

        self.assertEqual(
            [word["text"] for word in lines[0].words],
            ["Invoice", "No", "12345"],
        )

    def test_separate_vertical_rows(self):
        words = [
            make_word(1, "Invoice", 20, 20),
            make_word(2, "Date", 20, 80),
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(len(lines), 2)

    def test_small_vertical_offset(self):
        words = [
            make_word(1, "Invoice", 20, 20),
            make_word(2, "12345", 100, 24),
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(len(lines), 1)

    def test_large_horizontal_gap(self):
        words = [
            make_word(1, "Invoice", 20, 20),
            make_word(2, "Terms", 800, 20),
        ]

        segments = split_row_segments(
            words,
            1000,
            self.config,
        )

        self.assertEqual(len(segments), 2)

    def test_horizontal_ordering(self):
        words = [
            make_word(2, "12345", 100, 20),
            make_word(1, "Invoice", 20, 20),
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(
            lines[0].words[0]["text"],
            "Invoice",
        )

    def test_all_tokens_preserved(self):
        words = [
            make_word(i, str(i), i * 45, 20)
            for i in range(1, 10)
        ]

        lines = reconstruct_visual_lines(
            words, 1000, 1000
        )

        token_ids = [
            word["token_id"]
            for line in lines
            for word in line.words
        ]

        self.assertEqual(
            sorted(token_ids),
            list(range(1, 10)),
        )

    def test_input_not_modified(self):
        words = [
            make_word(1, "Invoice", 20, 20),
            make_word(2, "12345", 100, 20),
        ]

        before = copy.deepcopy(words)

        reconstruct_visual_lines(
            words, 1000, 1000
        )

        self.assertEqual(words, before)

    def test_duplicate_token_rejected(self):
        words = [
            make_word(1, "Invoice", 20, 20),
            make_word(1, "12345", 100, 20),
        ]

        with self.assertRaises(ValueError):
            validate_words(words, 1000, 1000)

    def test_invalid_bbox_rejected(self):
        words = [
            make_word(1, "Invoice", -20, 20)
        ]

        with self.assertRaises(ValueError):
            validate_words(words, 1000, 1000)

    def test_invalid_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            validate_words([], 0, 1000)

    def test_invalid_confidence_rejected(self):
        word = make_word(1, "Invoice", 20, 20)

        word["confidence"] = 110

        with self.assertRaises(ValueError):
            validate_words([word], 1000, 1000)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            SpatialConfig(
                minimum_vertical_overlap=1.5
            )

    def test_incompatible_rows(self):
        first = make_word(1, "Invoice", 20, 20)
        second = make_word(2, "Date", 20, 100)

        self.assertIsNone(
            row_compatibility(
                second,
                [first],
                self.config,
            )
        )

    def test_candidate_identity(self):
        first = make_candidate()
        second = make_candidate()

        self.assertEqual(
            candidate_identity(first),
            candidate_identity(second),
        )

    def test_merge_layout_provenance(self):
        first = SpatialCandidate(
            make_candidate(score=0.7),
            "control",
            ("original_lines",),
        )

        second = SpatialCandidate(
            make_candidate(score=0.9),
            "control",
            ("visual_rows",),
        )

        result = deduplicate_candidates(
            [first, second]
        )

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result[0].layout_sources,
            ("original_lines", "visual_rows"),
        )

        self.assertEqual(result[0].score, 0.9)

    def test_preserve_different_ocr_sources(self):
        first = SpatialCandidate(
            make_candidate(),
            "control",
            ("original_lines",),
        )

        second = SpatialCandidate(
            make_candidate(),
            "sparse_text",
            ("visual_rows",),
        )

        result = deduplicate_candidates(
            [first, second]
        )

        self.assertEqual(len(result), 2)

    def test_preserve_distinct_occurrences(self):
        first = SpatialCandidate(
            make_candidate(x=100),
            "control",
            ("original_lines",),
        )

        second = SpatialCandidate(
            make_candidate(x=300),
            "control",
            ("original_lines",),
        )

        result = deduplicate_candidates(
            [first, second]
        )

        self.assertEqual(len(result), 2)

    def test_preserve_conflicting_values(self):
        first = SpatialCandidate(
            make_candidate(value="12345"),
            "control",
            ("original_lines",),
        )

        second = SpatialCandidate(
            make_candidate(value="12346"),
            "control",
            ("visual_rows",),
        )

        self.assertEqual(
            len(deduplicate_candidates([first, second])),
            2,
        )

    def test_reject_test_ocr(self):
        generator = SpatialCandidateGenerator()

        with self.assertRaisesRegex(
            ValueError,
            "Only development OCR",
        ):
            generator.generate({
                "dataset_split": "test",
            })

    def test_require_primary_source(self):
        generator = SpatialCandidateGenerator()

        with self.assertRaises(ValueError):
            generator.generate_multiple({
                "contrast": {},
            })

    def test_reject_mismatched_document(self):
        generator = SpatialCandidateGenerator()

        control = {
            "document_id": "document_a",
            "page_number": 1,
            "image_width": 1000,
            "image_height": 1000,
        }

        alternative = {
            **control,
            "document_id": "document_b",
        }

        with patch.object(
            generator,
            "generate",
            return_value=[],
        ):
            with self.assertRaisesRegex(
                ValueError,
                "identity mismatch",
            ):
                generator.generate_multiple({
                    "control": control,
                    "contrast": alternative,
                })

    def test_blocking_alias(self):
        generator = SpatialCandidateGenerator()

        self.assertEqual(
            generator.aliases["po box"],
            "__blocked__",
        )

    def test_visual_candidate_integration(self):
        generator = SpatialCandidateGenerator()

        words = [
            make_word(
                1, "Invoice", 20, 20,
                width=60, block=1,
            ),
            make_word(
                2, "Number", 90, 20,
                width=60, block=2,
            ),
            make_word(
                3, "12345", 170, 20,
                width=50, block=3,
            ),
        ]

        result = {
            "document_id": "synthetic_document",
            "dataset_split": "development",
            "page_number": 1,
            "ocr_completed": True,
            "status": "completed",
            "image_width": 1000,
            "image_height": 1000,
            "words": words,
        }

        candidates = generator.generate(result)

        self.assertTrue(
            any(
                item.field_name == "invoice_number"
                and item.normalized_text == "12345"
                and "visual_rows" in item.layout_sources
                for item in candidates
            )
        )


if __name__ == "__main__":
    unittest.main()
