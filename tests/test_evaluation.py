
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from evaluation_metrics import (
    aggregate_field_results,
    bbox_coordinates,
    bbox_iou,
    calculate_macro_average,
    calculate_metrics,
    evaluate_field_group,
    localization_matches,
    match_occurrences,
    maximum_bipartite_matching,
    text_matches,
)

from load_ground_truth import (
    GroundTruthLoader,
    parse_annotation,
)

from evaluate_predictions import (
    evaluate_dataset,
    processing_time_statistics,
    validate_run_id,
    verify_metric_accounting,
)


def make_bbox(xmin=0, ymin=0, xmax=100, ymax=100):
    return {
        "xmin": xmin,
        "ymin": ymin,
        "xmax": xmax,
        "ymax": ymax,
    }


def make_field(
    raw_text="INV-123",
    field_name="invoice_number",
    bbox=None,
    page_number=1,
    document_id="synthetic",
    bbox_valid=True,
    dimensions_match=True,
):
    return {
        "document_id": document_id,
        "field_name": field_name,
        "raw_text": raw_text,
        "normalized_text": raw_text,
        "page_number": page_number,
        "bbox": make_bbox() if bbox is None else bbox,
        "bbox_valid": bbox_valid,
        "dimensions_match": dimensions_match,
    }


def make_annotation(bbox=None):
    return {
        "image_dims": "[200, 100, 1]",
        "Fields": [{
            "key": {
                "tag": "Invoice Number",
            },
            "value": {
                "label": "Invoice_number",
                "tag": "INV-123",
                "bbox": (
                    make_bbox(10, 10, 90, 50)
                    if bbox is None
                    else bbox
                ),
            },
        }],
    }


class TestBoundingBoxes(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertEqual(
            bbox_iou(make_bbox(), make_bbox()),
            1.0,
        )

    def test_non_overlapping_boxes(self):
        self.assertEqual(
            bbox_iou(
                make_bbox(),
                make_bbox(200, 200, 300, 300),
            ),
            0.0,
        )

    def test_touching_edges(self):
        self.assertEqual(
            bbox_iou(
                make_bbox(),
                make_bbox(100, 0, 200, 100),
            ),
            0.0,
        )

    def test_partial_overlap(self):
        self.assertAlmostEqual(
            bbox_iou(
                make_bbox(),
                make_bbox(50, 0, 150, 100),
            ),
            1 / 3,
        )

    def test_exact_half_overlap(self):
        self.assertEqual(
            bbox_iou(
                make_bbox(),
                make_bbox(0, 0, 50, 100),
            ),
            0.5,
        )

    def test_zero_area(self):
        self.assertEqual(
            bbox_iou(
                make_bbox(),
                make_bbox(0, 0, 0, 100),
            ),
            0.0,
        )

    def test_missing_bbox(self):
        self.assertEqual(
            bbox_iou(None, make_bbox()),
            0.0,
        )

    def test_negative_coordinates(self):
        self.assertIsNone(
            bbox_coordinates(make_bbox(-1, 0, 100, 100))
        )

    def test_nonfinite_coordinates(self):
        self.assertIsNone(
            bbox_coordinates(
                make_bbox(0, 0, float("inf"), 100)
            )
        )

    def test_boolean_coordinates(self):
        self.assertIsNone(
            bbox_coordinates(make_bbox(False, 0, 100, 100))
        )

    def test_symmetry(self):
        first = make_bbox()
        second = make_bbox(25, 25, 125, 125)

        self.assertEqual(
            bbox_iou(first, second),
            bbox_iou(second, first),
        )


class TestTextMatching(unittest.TestCase):
    def test_exact_text(self):
        self.assertTrue(
            text_matches(make_field(), make_field())
        )

    def test_different_text(self):
        self.assertFalse(
            text_matches(
                make_field("INV-123"),
                make_field("INV-124"),
            )
        )

    def test_date_normalization(self):
        self.assertTrue(
            text_matches(
                make_field("12 May 2024", "invoice_date"),
                make_field("2024-05-12", "invoice_date"),
            )
        )

    def test_amount_normalization(self):
        self.assertTrue(
            text_matches(
                make_field("$1,250.00", "total_amount"),
                make_field("1250.00", "total_amount"),
            )
        )

    def test_leading_zeros_preserved(self):
        self.assertFalse(
            text_matches(
                make_field("000125"),
                make_field("125"),
            )
        )

    def test_different_fields(self):
        self.assertFalse(
            text_matches(
                make_field("123", "invoice_number"),
                make_field("123", "purchase_order"),
            )
        )

    def test_raw_fallback(self):
        self.assertTrue(
            text_matches(
                make_field("INVALID DATE", "invoice_date"),
                make_field("invalid date", "invoice_date"),
            )
        )

    def test_stored_normalization_not_trusted(self):
        prediction = make_field("INV-123")

        prediction["normalized_text"] = "INV-999"

        self.assertTrue(
            text_matches(
                prediction,
                make_field("INV-123"),
            )
        )

    def test_empty_text_not_matched(self):
        self.assertFalse(
            text_matches(
                make_field(""),
                make_field(""),
            )
        )


class TestLocalization(unittest.TestCase):
    def test_exact_threshold_passes(self):
        self.assertTrue(
            localization_matches(
                make_field(),
                make_field(
                    bbox=make_bbox(0, 0, 50, 100)
                ),
            )
        )

    def test_below_threshold_fails(self):
        self.assertFalse(
            localization_matches(
                make_field(),
                make_field(
                    bbox=make_bbox(0, 0, 49, 100)
                ),
            )
        )

    def test_different_page(self):
        self.assertFalse(
            localization_matches(
                make_field(),
                make_field(page_number=2),
            )
        )

    def test_invalid_ground_truth_bbox(self):
        self.assertFalse(
            localization_matches(
                make_field(),
                make_field(bbox_valid=False),
            )
        )

    def test_dimension_mismatch(self):
        self.assertFalse(
            localization_matches(
                make_field(),
                make_field(dimensions_match=False),
            )
        )


class TestMaximumMatching(unittest.TestCase):
    def test_empty_graph(self):
        self.assertEqual(
            maximum_bipartite_matching([], 0),
            [],
        )

    def test_one_match(self):
        self.assertEqual(
            maximum_bipartite_matching([[0]], 1),
            [(0, 0)],
        )

    def test_one_prediction_multiple_annotations(self):
        matches = maximum_bipartite_matching(
            [[0, 1]],
            2,
        )

        self.assertEqual(len(matches), 1)

    def test_multiple_predictions_one_annotation(self):
        matches = maximum_bipartite_matching(
            [[0], [0]],
            1,
        )

        self.assertEqual(len(matches), 1)

    def test_maximum_matching_beats_greedy(self):
        matches = maximum_bipartite_matching(
            [[0, 1], [0]],
            2,
        )

        self.assertEqual(
            matches,
            [(0, 1), (1, 0)],
        )

    def test_unmatched_predictions(self):
        matches = maximum_bipartite_matching(
            [[], [0], []],
            1,
        )

        self.assertEqual(matches, [(1, 0)])

    def test_deterministic_matching(self):
        graph = [[0, 1], [0, 1]]

        self.assertEqual(
            maximum_bipartite_matching(graph, 2),
            maximum_bipartite_matching(graph, 2),
        )


class TestMetricCalculations(unittest.TestCase):
    def test_perfect_metrics(self):
        result = calculate_metrics(10, 0, 0)

        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 1.0)

    def test_zero_denominators(self):
        result = calculate_metrics(0, 0, 0)

        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)

    def test_false_positives_only(self):
        result = calculate_metrics(0, 5, 0)

        self.assertEqual(result["prediction_support"], 5)
        self.assertEqual(result["f1"], 0.0)

    def test_false_negatives_only(self):
        result = calculate_metrics(0, 0, 5)

        self.assertEqual(result["ground_truth_support"], 5)
        self.assertEqual(result["recall"], 0.0)

    def test_known_metric_values(self):
        result = calculate_metrics(8, 2, 12)

        self.assertAlmostEqual(result["precision"], 0.8)
        self.assertAlmostEqual(result["recall"], 0.4)
        self.assertAlmostEqual(result["f1"], 8 / 15)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            calculate_metrics(-1, 0, 0)

    def test_micro_average(self):
        result = aggregate_field_results([
            calculate_metrics(8, 2, 2),
            calculate_metrics(1, 1, 3),
        ])

        self.assertEqual(result["tp"], 9)
        self.assertEqual(result["fp"], 3)
        self.assertEqual(result["fn"], 5)
        self.assertAlmostEqual(result["precision"], 0.75)

    def test_macro_includes_zero_support_field(self):
        result = calculate_macro_average({
            "first": calculate_metrics(1, 0, 0),
            "second": calculate_metrics(0, 0, 0),
        })

        self.assertEqual(result["fields_included"], 2)
        self.assertEqual(result["f1"], 0.5)


class TestFieldEvaluation(unittest.TestCase):
    def test_perfect_joint_match(self):
        result = evaluate_field_group(
            [make_field()],
            [make_field()],
        )

        for metric in ("text", "localization", "joint"):
            self.assertEqual(
                result[metric]["metrics"]["tp"],
                1,
            )

    def test_correct_text_wrong_location(self):
        result = evaluate_field_group(
            [make_field()],
            [make_field(
                bbox=make_bbox(200, 200, 300, 300)
            )],
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 1)
        self.assertEqual(result["joint"]["metrics"]["tp"], 0)
        self.assertEqual(
            result["localization"]["metrics"]["fp"],
            1,
        )

    def test_wrong_text_correct_location(self):
        result = evaluate_field_group(
            [make_field("INV-123")],
            [make_field("INV-999")],
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 0)
        self.assertEqual(
            result["localization"]["metrics"]["tp"],
            1,
        )
        self.assertEqual(result["joint"]["metrics"]["tp"], 0)

    def test_missing_prediction(self):
        result = evaluate_field_group(
            [],
            [make_field()],
        )

        self.assertEqual(
            result["text"]["metrics"]["fn"],
            1,
        )

    def test_prediction_without_annotation(self):
        result = evaluate_field_group(
            [make_field()],
            [],
        )

        self.assertEqual(
            result["text"]["metrics"]["fp"],
            1,
        )

    def test_absent_prediction_and_annotation(self):
        result = evaluate_field_group([], [])

        self.assertEqual(
            result["text"]["metrics"]["tp"],
            0,
        )
        self.assertEqual(
            result["text"]["metrics"]["fp"],
            0,
        )
        self.assertEqual(
            result["text"]["metrics"]["fn"],
            0,
        )

    def test_repeated_annotations(self):
        result = evaluate_field_group(
            [make_field()],
            [make_field(), make_field()],
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 1)
        self.assertEqual(result["text"]["metrics"]["fn"], 1)

    def test_repeated_predictions(self):
        result = evaluate_field_group(
            [make_field(), make_field()],
            [make_field()],
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 1)
        self.assertEqual(result["text"]["metrics"]["fp"], 1)

    def test_invalid_bbox_preserves_text(self):
        result = evaluate_field_group(
            [make_field()],
            [make_field(bbox_valid=False)],
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 1)
        self.assertTrue(result["localization"]["excluded"])
        self.assertTrue(result["joint"]["excluded"])

    def test_invalid_bbox_excludes_entire_group(self):
        result = evaluate_field_group(
            [make_field(), make_field()],
            [
                make_field(),
                make_field(bbox_valid=False),
            ],
        )

        self.assertEqual(
            result["joint"]["excluded_ground_truth_count"],
            2,
        )

        self.assertEqual(
            result["joint"]["excluded_prediction_count"],
            2,
        )

    def test_dimension_mismatch_exclusion(self):
        result = evaluate_field_group(
            [make_field()],
            [make_field(dimensions_match=False)],
        )

        self.assertFalse(result["text"]["excluded"])
        self.assertTrue(result["joint"]["excluded"])

    def test_independent_matching(self):
        predictions = [
            make_field(
                "A1",
                bbox=make_bbox(0, 0, 100, 100),
            ),
            make_field(
                "B2",
                bbox=make_bbox(200, 0, 300, 100),
            ),
        ]

        expected = [
            make_field(
                "B2",
                bbox=make_bbox(0, 0, 100, 100),
            ),
            make_field(
                "A1",
                bbox=make_bbox(200, 0, 300, 100),
            ),
        ]

        result = evaluate_field_group(
            predictions,
            expected,
        )

        self.assertEqual(result["text"]["metrics"]["tp"], 2)
        self.assertEqual(
            result["localization"]["metrics"]["tp"],
            2,
        )
        self.assertEqual(result["joint"]["metrics"]["tp"], 0)

    def test_cross_document_matching_rejected(self):
        with self.assertRaises(ValueError):
            match_occurrences(
                [make_field(document_id="first")],
                [make_field(document_id="second")],
                "text",
            )

    def test_cross_field_matching_rejected(self):
        with self.assertRaises(ValueError):
            match_occurrences(
                [make_field(field_name="invoice_number")],
                [make_field(field_name="purchase_order")],
                "text",
            )


class TestGroundTruthParsing(unittest.TestCase):
    def test_valid_annotation(self):
        result = parse_annotation(
            "synthetic",
            make_annotation(),
            {
                "image_width": 100,
                "image_height": 200,
            },
            ["invoice_number"],
        )

        self.assertEqual(len(result["occurrences"]), 1)
        self.assertTrue(result["dimensions_match"])
        self.assertEqual(result["excluded_groups"], {})

    def test_invalid_bbox_retained(self):
        result = parse_annotation(
            "synthetic",
            make_annotation(
                make_bbox(0, 0, 0, 100)
            ),
            {
                "image_width": 100,
                "image_height": 200,
            },
            ["invoice_number"],
        )

        self.assertEqual(len(result["occurrences"]), 1)

        self.assertFalse(
            result["occurrences"][0]["bbox_valid"]
        )

        self.assertIn(
            "invoice_number",
            result["excluded_groups"],
        )

    def test_dimension_mismatch_reported(self):
        result = parse_annotation(
            "synthetic",
            make_annotation(),
            {
                "image_width": 101,
                "image_height": 200,
            },
            ["invoice_number"],
        )

        self.assertFalse(result["dimensions_match"])

        self.assertIn(
            "unresolved_coordinate_mismatch",
            result["excluded_groups"]["invoice_number"],
        )

    def test_unselected_fields_ignored(self):
        result = parse_annotation(
            "synthetic",
            make_annotation(),
            {
                "image_width": 100,
                "image_height": 200,
            },
            ["invoice_date"],
        )

        self.assertEqual(len(result["occurrences"]), 0)
        self.assertEqual(result["ignored_annotations"], 1)

    def test_repeated_annotations_retained(self):
        annotation = make_annotation()

        annotation["Fields"].append(
            annotation["Fields"][0]
        )

        result = parse_annotation(
            "synthetic",
            annotation,
            {
                "image_width": 100,
                "image_height": 200,
            },
            ["invoice_number"],
        )

        self.assertEqual(len(result["occurrences"]), 2)

        self.assertNotEqual(
            result["occurrences"][0]["occurrence_id"],
            result["occurrences"][1]["occurrence_id"],
        )

    def test_held_out_access_rejected(self):
        loader = GroundTruthLoader.__new__(
            GroundTruthLoader
        )

        with patch(
            "load_ground_truth.load_json"
        ) as mocked_loader:
            with self.assertRaises(ValueError):
                loader.load("test")

            mocked_loader.assert_not_called()


class TestEvaluationRunner(unittest.TestCase):
    def test_valid_run_id(self):
        self.assertEqual(
            validate_run_id("baseline_eval_v1"),
            "baseline_eval_v1",
        )

    def test_invalid_run_id(self):
        with self.assertRaises(ValueError):
            validate_run_id("../unsafe")

    def test_processing_times(self):
        result = processing_time_statistics([
            {"processing_time_seconds": 1.0},
            {"processing_time_seconds": 3.0},
        ])

        self.assertEqual(result["total_seconds"], 4.0)
        self.assertEqual(result["mean_seconds"], 2.0)
        self.assertEqual(result["median_seconds"], 2.0)

    def test_failed_documents_count_as_false_negatives(self):
        predictions = [{
            "document_id": "synthetic",
            "status": "failed",
            "processing_time_seconds": 1.0,
            "fields": [],
        }]

        ground_truth = {
            "documents": {
                "synthetic": {
                    "dimensions_match": True,
                    "excluded_groups": {},
                    "occurrences": [make_field()],
                },
            },
        }

        result = evaluate_dataset(
            predictions,
            ground_truth,
            ["invoice_number"],
            0.5,
        )

        self.assertEqual(
            result["metrics"]["text"]["micro_average"]["fn"],
            1,
        )

    def test_metric_accounting_with_exclusions(self):
        predictions = [{
            "document_id": "synthetic",
            "status": "success",
            "processing_time_seconds": 1.0,
            "fields": [make_field()],
        }]

        ground_truth = {
            "documents": {
                "synthetic": {
                    "dimensions_match": True,
                    "excluded_groups": {
                        "invoice_number": [
                            "invalid_ground_truth_bbox"
                        ],
                    },
                    "occurrences": [
                        make_field(bbox_valid=False)
                    ],
                },
            },
        }

        result = evaluate_dataset(
            predictions,
            ground_truth,
            ["invoice_number"],
            0.5,
        )

        verify_metric_accounting(
            result["metrics"],
            {"invoice_number": 1},
            {"invoice_number": 1},
            ["invoice_number"],
        )

    def test_incomplete_coverage_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_dataset(
                [],
                {"documents": {"synthetic": {}}},
                ["invoice_number"],
                0.5,
            )


if __name__ == "__main__":
    unittest.main()
