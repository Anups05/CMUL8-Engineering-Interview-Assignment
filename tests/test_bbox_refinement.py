
import copy
import sys
import unittest

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from bbox_refinement import (
    RefinementConfig,
    bbox_area,
    bbox_iou,
    build_token_index,
    calculate_padding,
    find_currency_token,
    get_candidate_tokens,
    intersection_area,
    pad_bbox,
    protect_neighbors,
    refine_candidate,
    refine_selected_candidates,
    to_prediction_fields,
    union_boxes,
    validate_bbox,
    vertical_overlap_ratio,
)


def make_box(x=100, y=100, width=80, height=20):
    return {
        "xmin": x,
        "ymin": y,
        "xmax": x + width,
        "ymax": y + height,
    }


def make_word(
    token_id,
    text,
    x=100,
    y=100,
    width=80,
    height=20,
    line=1,
):
    return {
        "token_id": token_id,
        "text": text,
        "confidence": 95.0,
        "page_number": 1,
        "block_number": 1,
        "paragraph_number": 1,
        "line_number": line,
        "bbox": make_box(
            x, y, width, height
        ),
    }


def make_ocr(words, document_id="synthetic"):
    return {
        "document_id": document_id,
        "dataset_split": "development",
        "page_number": 1,
        "ocr_completed": True,
        "image_width": 1000,
        "image_height": 1000,
        "words": words,
    }


def make_candidate(
    field="total_amount",
    raw="100.00",
    normalized="100.00",
    token_ids=None,
    bbox=None,
):
    return {
        "field_name": field,
        "raw_text": raw,
        "normalized_text": normalized,
        "confidence": 0.95,
        "bbox": bbox or make_box(),
        "token_ids": token_ids or [1],
        "ocr_source": "control",
    }


class TestBBoxRefinement(unittest.TestCase):

    def setUp(self):
        self.config = RefinementConfig()

        self.word = make_word(
            1, "100.00"
        )

        self.ocr = make_ocr([self.word])

        self.candidate = make_candidate()

    def test_bbox_area(self):
        self.assertEqual(
            bbox_area(make_box()),
            1600,
        )

    def test_identical_bbox_iou(self):
        box = make_box()

        self.assertEqual(
            bbox_iou(box, box),
            1.0,
        )

    def test_disjoint_bbox_iou(self):
        self.assertEqual(
            bbox_iou(
                make_box(),
                make_box(x=500),
            ),
            0.0,
        )

    def test_intersection_area(self):
        self.assertEqual(
            intersection_area(
                make_box(),
                make_box(x=140),
            ),
            800,
        )

    def test_union_boxes(self):
        box = union_boxes([
            make_box(x=100),
            make_box(x=200),
        ])

        self.assertEqual(box["xmin"], 100)
        self.assertEqual(box["xmax"], 280)

    def test_empty_union_rejected(self):
        with self.assertRaises(ValueError):
            union_boxes([])

    def test_invalid_bbox_rejected(self):
        with self.assertRaises(ValueError):
            validate_bbox(
                make_box(x=-10),
                1000,
                1000,
            )

    def test_float_bbox_rejected(self):
        box = make_box()

        box["xmin"] = 100.5

        with self.assertRaises(ValueError):
            validate_bbox(box, 1000, 1000)

    def test_padding(self):
        box = pad_bbox(
            make_box(),
            2,
            3,
            1000,
            1000,
        )

        self.assertEqual(box["xmin"], 98)
        self.assertEqual(box["ymin"], 97)
        self.assertEqual(box["xmax"], 182)
        self.assertEqual(box["ymax"], 123)

    def test_padding_clipped_at_boundary(self):
        box = pad_bbox(
            make_box(x=0, y=0),
            5,
            5,
            1000,
            1000,
        )

        self.assertEqual(box["xmin"], 0)
        self.assertEqual(box["ymin"], 0)

    def test_padding_clipped_at_right_bottom(self):
        box = pad_bbox(
            make_box(
                x=980,
                y=980,
                width=20,
                height=20,
            ),
            5,
            5,
            1000,
            1000,
        )

        self.assertEqual(box["xmax"], 1000)
        self.assertEqual(box["ymax"], 1000)

    def test_adaptive_padding(self):
        horizontal, vertical = calculate_padding(
            [self.word],
            self.config,
        )

        self.assertEqual(horizontal, 2)
        self.assertEqual(vertical, 2)

    def test_maximum_padding(self):
        word = make_word(
            1,
            "100.00",
            height=200,
        )

        horizontal, vertical = calculate_padding(
            [word],
            self.config,
        )

        self.assertLessEqual(horizontal, 6)
        self.assertLessEqual(vertical, 6)

    def test_vertical_overlap(self):
        self.assertEqual(
            vertical_overlap_ratio(
                make_box(),
                make_box(),
            ),
            1.0,
        )

    def test_duplicate_ocr_token_rejected(self):
        ocr = make_ocr([
            self.word,
            self.word,
        ])

        with self.assertRaises(ValueError):
            build_token_index(ocr)

    def test_missing_candidate_token_rejected(self):
        candidate = make_candidate(
            token_ids=[999]
        )

        index = build_token_index(
            self.ocr
        )

        with self.assertRaises(ValueError):
            get_candidate_tokens(
                candidate,
                index,
            )

    def test_test_ocr_rejected(self):
        ocr = copy.deepcopy(self.ocr)

        ocr["dataset_split"] = "test"

        with self.assertRaises(ValueError):
            build_token_index(ocr)

    def test_incomplete_ocr_rejected(self):
        ocr = copy.deepcopy(self.ocr)

        ocr["ocr_completed"] = False

        with self.assertRaises(ValueError):
            build_token_index(ocr)

    def test_currency_symbol_found(self):
        symbol = make_word(
            2, "$", x=88, width=10
        )

        index = build_token_index(
            make_ocr([self.word, symbol])
        )

        result = find_currency_token(
            self.candidate,
            [self.word],
            index,
            self.config,
        )

        self.assertEqual(
            result["token_id"],
            2,
        )

    def test_currency_symbol_too_far(self):
        symbol = make_word(
            2, "$", x=10, width=10
        )

        index = build_token_index(
            make_ocr([self.word, symbol])
        )

        result = find_currency_token(
            self.candidate,
            [self.word],
            index,
            self.config,
        )

        self.assertIsNone(result)

    def test_currency_symbol_different_line(self):
        symbol = make_word(
            2,
            "$",
            x=88,
            width=10,
            line=2,
        )

        index = build_token_index(
            make_ocr([self.word, symbol])
        )

        result = find_currency_token(
            self.candidate,
            [self.word],
            index,
            self.config,
        )

        self.assertIsNone(result)

    def test_currency_symbol_intervening_token(self):
        symbol = make_word(
            2, "$", x=82, width=10
        )

        intervening = make_word(
            3, "X", x=93, width=5
        )

        index = build_token_index(
            make_ocr([
                self.word,
                symbol,
                intervening,
            ])
        )

        result = find_currency_token(
            self.candidate,
            [self.word],
            index,
            self.config,
        )

        self.assertIsNone(result)

    def test_currency_inclusion_preserves_value(self):
        symbol = make_word(
            2, "$", x=88, width=10
        )

        result = refine_candidate(
            self.candidate,
            make_ocr([self.word, symbol]),
        )

        self.assertEqual(
            result["raw_text"],
            "$ 100.00",
        )

        self.assertEqual(
            result["normalized_text"],
            "100.00",
        )

        self.assertIn(
            2,
            result["token_ids"],
        )

    def test_existing_currency_not_duplicated(self):
        candidate = make_candidate(
            raw="$100.00"
        )

        word = make_word(
            1, "$100.00"
        )

        result = refine_candidate(
            candidate,
            make_ocr([word]),
        )

        self.assertEqual(
            result["raw_text"],
            "$100.00",
        )

    def test_currency_not_added_to_identifier(self):
        candidate = make_candidate(
            field="invoice_number",
            raw="12345",
            normalized="12345",
        )

        word = make_word(
            1, "12345"
        )

        symbol = make_word(
            2, "$", x=88, width=10
        )

        result = refine_candidate(
            candidate,
            make_ocr([word, symbol]),
        )

        self.assertEqual(
            result["raw_text"],
            "12345",
        )

    def test_neighbor_protection(self):
        original = make_box()

        padded = pad_bbox(
            original,
            5,
            5,
            1000,
            1000,
        )

        neighbor = make_word(
            2,
            "Terms",
            x=181,
            width=30,
        )

        result = protect_neighbors(
            original,
            padded,
            [neighbor],
        )

        self.assertEqual(
            result["xmax"],
            181,
        )

        self.assertEqual(
            intersection_area(
                result,
                neighbor["bbox"],
            ),
            0,
        )

    def test_refinement_preserves_original_metadata(self):
        result = refine_candidate(
            self.candidate,
            self.ocr,
        )

        self.assertEqual(
            result["original_bbox"],
            self.candidate["bbox"],
        )

        self.assertEqual(
            result["original_token_ids"],
            [1],
        )

    def test_input_not_modified(self):
        candidate_before = copy.deepcopy(
            self.candidate
        )

        ocr_before = copy.deepcopy(
            self.ocr
        )

        refine_candidate(
            self.candidate,
            self.ocr,
        )

        self.assertEqual(
            self.candidate,
            candidate_before,
        )

        self.assertEqual(
            self.ocr,
            ocr_before,
        )

    def test_candidate_count_preserved(self):
        refined = refine_selected_candidates(
            [self.candidate],
            {"control": self.ocr},
        )

        self.assertEqual(
            len(refined),
            1,
        )

    def test_missing_source_rejected(self):
        with self.assertRaises(ValueError):
            refine_selected_candidates(
                [self.candidate],
                {"contrast": self.ocr},
            )

    def test_mismatched_ocr_identity(self):
        alternative = make_ocr(
            [self.word],
            document_id="other_document",
        )

        with self.assertRaises(ValueError):
            refine_selected_candidates(
                [self.candidate],
                {
                    "control": self.ocr,
                    "contrast": alternative,
                },
            )

    def test_prediction_field_contract(self):
        refined = refine_candidate(
            self.candidate,
            self.ocr,
        )

        field = to_prediction_fields(
            [refined]
        )[0]

        self.assertEqual(
            set(field),
            {
                "field_name",
                "raw_text",
                "normalized_text",
                "page_number",
                "bbox",
                "confidence",
            },
        )

        self.assertEqual(
            field["confidence"],
            0.95,
        )

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            RefinementConfig(
                horizontal_padding_ratio=1.5
            )

    def test_deterministic_refinement(self):
        first = refine_candidate(
            self.candidate,
            self.ocr,
        )

        second = refine_candidate(
            self.candidate,
            self.ocr,
        )

        self.assertEqual(first, second)

    def test_padding_can_be_disabled(self):
        config = RefinementConfig(
            horizontal_padding_ratio=0,
            vertical_padding_ratio=0,
        )

        result = refine_candidate(
            self.candidate,
            self.ocr,
            config,
        )

        self.assertEqual(
            result["bbox"],
            self.candidate["bbox"],
        )


if __name__ == "__main__":
    unittest.main()
