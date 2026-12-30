
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from analyze_baseline_failures import (
    CATEGORIES,
    classify_group,
    normalization_differences,
    pair_diagnostics,
    select_review_cases,
    summarize_groups,
    validate_group_result,
    validate_run_id,
    verify_reconciliation,
)

from evaluation_metrics import evaluate_field_group


def make_field(
    raw_text="INV-123",
    bbox=None,
    bbox_valid=True,
    dimensions_match=True,
):
    return {
        "document_id": "synthetic",
        "field_name": "invoice_number",
        "raw_text": raw_text,
        "normalized_text": raw_text,
        "page_number": 1,
        "bbox": bbox or {
            "xmin": 0,
            "ymin": 0,
            "xmax": 100,
            "ymax": 100,
        },
        "bbox_valid": bbox_valid,
        "dimensions_match": dimensions_match,
    }


def wrong_location():
    return {
        "xmin": 200,
        "ymin": 200,
        "xmax": 300,
        "ymax": 300,
    }


def classify(predictions, ground_truth):
    results = evaluate_field_group(
        predictions,
        ground_truth,
    )

    return classify_group(
        predictions,
        ground_truth,
        results,
    )


def make_case(
    case_id,
    category,
    field_name="invoice_number",
    differences=None,
):
    return {
        "case_id": case_id,
        "category": category,
        "field_name": field_name,
        "normalization_differences": differences or [],
    }


class TestFailureClassification(unittest.TestCase):
    def test_absent_both(self):
        self.assertEqual(
            classify([], []),
            "absent_both",
        )

    def test_missing_prediction(self):
        self.assertEqual(
            classify([], [make_field()]),
            "missing_prediction",
        )

    def test_unexpected_prediction(self):
        self.assertEqual(
            classify([make_field()], []),
            "unexpected_prediction",
        )

    def test_correct_joint(self):
        self.assertEqual(
            classify([make_field()], [make_field()]),
            "correct_joint",
        )

    def test_correct_text_wrong_location(self):
        self.assertEqual(
            classify(
                [make_field(bbox=wrong_location())],
                [make_field()],
            ),
            "correct_text_wrong_location",
        )

    def test_wrong_text_correct_location(self):
        self.assertEqual(
            classify(
                [make_field("INV-999")],
                [make_field()],
            ),
            "wrong_text_correct_location",
        )

    def test_text_and_location_error(self):
        self.assertEqual(
            classify(
                [make_field(
                    "INV-999",
                    bbox=wrong_location(),
                )],
                [make_field()],
            ),
            "text_and_location_error",
        )

    def test_partial_match(self):
        self.assertEqual(
            classify(
                [make_field()],
                [make_field(), make_field()],
            ),
            "mixed_or_partial_match",
        )

    def test_invalid_bbox(self):
        self.assertEqual(
            classify(
                [make_field()],
                [make_field(bbox_valid=False)],
            ),
            "localization_unscorable",
        )

    def test_dimension_mismatch(self):
        self.assertEqual(
            classify(
                [make_field()],
                [make_field(dimensions_match=False)],
            ),
            "localization_unscorable",
        )

    def test_missing_prediction_with_exclusion(self):
        self.assertEqual(
            classify(
                [],
                [make_field(bbox_valid=False)],
            ),
            "missing_prediction",
        )

    def test_corrupted_metric_counts(self):
        predictions = [make_field()]
        ground_truth = [make_field()]

        results = evaluate_field_group(
            predictions,
            ground_truth,
        )

        results["text"]["metrics"]["tp"] = 2

        with self.assertRaises(ValueError):
            classify_group(
                predictions,
                ground_truth,
                results,
            )

    def test_duplicate_match_rejected(self):
        result = evaluate_field_group(
            [make_field(), make_field()],
            [make_field(), make_field()],
        )["text"]

        result["matches"][1]["prediction_index"] = (
            result["matches"][0]["prediction_index"]
        )

        with self.assertRaises(ValueError):
            validate_group_result(result, 2, 2)


class TestDiagnostics(unittest.TestCase):
    def test_normalization_difference(self):
        field = make_field()

        field["normalized_text"] = "WRONG"

        differences = normalization_differences([field])

        self.assertEqual(len(differences), 1)

    def test_matching_normalization(self):
        self.assertEqual(
            normalization_differences([make_field()]),
            [],
        )

    def test_pair_diagnostics(self):
        pairs = pair_diagnostics(
            [make_field()],
            [make_field()],
        )

        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["text_match"])
        self.assertEqual(pairs[0]["iou"], 1.0)

    def test_unscorable_pair(self):
        pairs = pair_diagnostics(
            [make_field()],
            [make_field(dimensions_match=False)],
        )

        self.assertIsNone(pairs[0]["iou"])

    def test_empty_pairs(self):
        self.assertEqual(
            pair_diagnostics([], [make_field()]),
            [],
        )


class TestReviewSelection(unittest.TestCase):
    def test_sample_size_limit(self):
        groups = [
            make_case(str(index), "missing_prediction")
            for index in range(10)
        ]

        self.assertEqual(
            len(select_review_cases(groups, 3)),
            3,
        )

    def test_normalization_priority(self):
        groups = [
            make_case("a", "missing_prediction"),
            make_case(
                "b",
                "correct_joint",
                differences=[{"example": True}],
            ),
        ]

        selected = select_review_cases(groups, 1)

        self.assertEqual(selected[0]["case_id"], "b")

    def test_no_duplicate_cases(self):
        groups = [
            make_case(
                "a",
                "missing_prediction",
                differences=[{"example": True}],
            ),
        ]

        selected = select_review_cases(groups, 10)

        self.assertEqual(len(selected), 1)

    def test_deterministic_selection(self):
        groups = [
            make_case("b", "missing_prediction"),
            make_case("a", "missing_prediction"),
        ]

        self.assertEqual(
            select_review_cases(groups, 2),
            select_review_cases(list(reversed(groups)), 2),
        )

    def test_correct_groups_not_selected(self):
        groups = [
            make_case("a", "correct_joint"),
            make_case("b", "absent_both"),
        ]

        self.assertEqual(
            select_review_cases(groups, 10),
            [],
        )

    def test_invalid_sample_size(self):
        with self.assertRaises(ValueError):
            select_review_cases([], 0)


class TestSummary(unittest.TestCase):
    def make_group(self, predictions, ground_truth):
        results = evaluate_field_group(
            predictions,
            ground_truth,
        )

        return {
            "field_name": "invoice_number",
            "category": classify_group(
                predictions,
                ground_truth,
                results,
            ),
            "prediction_count": len(predictions),
            "ground_truth_count": len(ground_truth),
            "normalization_differences": [],
            "localization_excluded": results[
                "localization"
            ]["excluded"],
            "results": results,
        }

    def test_category_accounting(self):
        groups = [
            self.make_group([], [make_field()]),
            self.make_group([make_field()], [make_field()]),
            self.make_group([], []),
        ]

        summary = summarize_groups(
            groups,
            ["invoice_number"],
        )

        self.assertEqual(
            summary["total_document_field_groups"],
            3,
        )

        self.assertEqual(
            sum(summary["category_counts"].values()),
            3,
        )

        self.assertEqual(
            set(summary["category_counts"]),
            set(CATEGORIES),
        )

    def test_metric_accounting(self):
        groups = [
            self.make_group([], [make_field()]),
            self.make_group([make_field()], [make_field()]),
        ]

        summary = summarize_groups(
            groups,
            ["invoice_number"],
        )

        metrics = summary["metrics"]["text"][
            "micro_average"
        ]

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["fp"], 0)

    def test_exclusion_accounting(self):
        groups = [
            self.make_group(
                [make_field()],
                [make_field(bbox_valid=False)],
            ),
        ]

        summary = summarize_groups(
            groups,
            ["invoice_number"],
        )

        metrics = summary["metrics"]["joint"][
            "per_field"
        ]["invoice_number"]

        self.assertEqual(metrics["excluded_groups"], 1)

        self.assertEqual(
            metrics["excluded_ground_truth_count"],
            1,
        )

        self.assertEqual(
            metrics["excluded_prediction_count"],
            1,
        )

    def test_reconciliation_rejects_group_mismatch(self):
        analysis = {
            "total_document_field_groups": 2,
        }

        evaluation = {
            "documents_evaluated": 1,
            "selected_fields": ["invoice_number"],
        }

        with self.assertRaises(ValueError):
            verify_reconciliation(
                analysis,
                evaluation,
            )


class TestRunID(unittest.TestCase):
    def test_valid_run_id(self):
        self.assertEqual(
            validate_run_id("baseline_failures_v1"),
            "baseline_failures_v1",
        )

    def test_invalid_run_id(self):
        with self.assertRaises(ValueError):
            validate_run_id("../invalid")


if __name__ == "__main__":
    unittest.main()
