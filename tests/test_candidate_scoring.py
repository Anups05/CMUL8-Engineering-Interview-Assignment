
import copy
import sys
import unittest

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from candidate_scoring import (
    ScoringConfig,
    agreement_score,
    bbox_iou,
    containment_overlap,
    label_specificity_score,
    rank_and_select,
    recognition_family,
    relation_score,
    same_location,
    score_candidate,
    to_prediction_fields,
    validate_candidate,
    value_penalties,
)


def make_candidate(
    field="invoice_number",
    value="12345",
    confidence=0.95,
    baseline_score=6.5,
    source="control",
    label="invoice number",
    relation="same_line",
    x=100,
    y=100,
    width=80,
    height=20,
    layouts=None,
    raw_text=None,
):
    return {
        "field_name": field,
        "raw_text": raw_text or value,
        "normalized_text": value,
        "confidence": confidence,
        "baseline_score": baseline_score,
        "ocr_source": source,
        "label": label,
        "relation": relation,
        "bbox": {
            "xmin": x,
            "ymin": y,
            "xmax": x + width,
            "ymax": y + height,
        },
        "token_ids": [1],
        "layout_sources": layouts or [
            "original_lines",
            "visual_rows",
        ],
    }


class TestCandidateScoring(unittest.TestCase):

    def setUp(self):
        self.config = ScoringConfig()

    def test_default_weights(self):
        self.assertEqual(
            self.config.baseline_weight,
            0.40,
        )

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            ScoringConfig(
                baseline_weight=0.80
            )

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            ScoringConfig(
                minimum_score=1.5
            )

    def test_identical_bbox_iou(self):
        box = make_candidate()["bbox"]

        self.assertEqual(
            bbox_iou(box, box),
            1.0,
        )

    def test_non_overlapping_boxes(self):
        first = make_candidate(x=100)["bbox"]
        second = make_candidate(x=500)["bbox"]

        self.assertEqual(
            bbox_iou(first, second),
            0.0,
        )

    def test_containment_overlap(self):
        first = make_candidate(
            x=100,
            width=100,
        )["bbox"]

        second = make_candidate(
            x=120,
            width=20,
        )["bbox"]

        self.assertEqual(
            containment_overlap(first, second),
            1.0,
        )

        self.assertTrue(
            same_location(first, second)
        )

    def test_label_specificity(self):
        self.assertGreater(
            label_specificity_score("invoice number"),
            label_specificity_score("invoice"),
        )

    def test_relation_preference(self):
        self.assertGreater(
            relation_score("same_line"),
            relation_score("below"),
        )

    def test_recognition_family(self):
        self.assertEqual(
            recognition_family("control"),
            recognition_family("contrast"),
        )

    def test_no_duplicate_source_vote(self):
        first = make_candidate(source="control")
        second = make_candidate(source="contrast")

        score, sources, families = agreement_score(
            first,
            [first, second],
            self.config,
        )

        self.assertEqual(score, 0.0)
        self.assertEqual(len(sources), 2)
        self.assertEqual(len(families), 1)

    def test_multiple_recognition_families(self):
        first = make_candidate(source="control")
        second = make_candidate(source="sparse_text")

        score, _, families = agreement_score(
            first,
            [first, second],
            self.config,
        )

        self.assertEqual(score, 1.0)
        self.assertEqual(len(families), 2)

    def test_no_agreement_at_different_locations(self):
        first = make_candidate(
            source="control",
            x=100,
        )

        second = make_candidate(
            source="sparse_text",
            x=500,
        )

        score, _, _ = agreement_score(
            first,
            [first, second],
            self.config,
        )

        self.assertEqual(score, 0.0)

    def test_single_digit_identifier_penalty(self):
        candidate = make_candidate(
            field="purchase_order",
            value="7",
            label="purchase order",
        )

        penalty, reasons = value_penalties(
            candidate
        )

        self.assertGreater(penalty, 0)

        self.assertIn(
            "single_character_identifier",
            reasons,
        )

    def test_underscore_penalty(self):
        candidate = make_candidate(
            value="ERMS__7",
        )

        _, reasons = value_penalties(
            candidate
        )

        self.assertIn(
            "suspicious_underscore_sequence",
            reasons,
        )

    def test_isolated_amount_penalty(self):
        candidate = make_candidate(
            field="total_amount",
            value="2.00",
            raw_text="2",
            label="total",
        )

        _, reasons = value_penalties(
            candidate
        )

        self.assertIn(
            "isolated_single_digit_amount",
            reasons,
        )

    def test_low_confidence_rejected(self):
        candidate = make_candidate(
            confidence=0.10
        )

        result = rank_and_select(
            [candidate]
        )

        self.assertEqual(
            result["selected"],
            [],
        )

        self.assertIn(
            "confidence_below_minimum",
            result["rejected"][0]["rejection_reasons"],
        )

    def test_normalization_mismatch_rejected(self):
        candidate = make_candidate(
            value="12345",
            raw_text="99999",
        )

        result = rank_and_select(
            [candidate]
        )

        self.assertEqual(
            result["selected"],
            [],
        )

    def test_duplicate_occurrence_removed(self):
        first = make_candidate(
            source="control"
        )

        second = make_candidate(
            source="contrast"
        )

        result = rank_and_select(
            [first, second]
        )

        self.assertEqual(
            len(result["selected"]),
            1,
        )

        self.assertEqual(
            result["rejected"][0]["conflict_type"],
            "duplicate_occurrence",
        )

    def test_distinct_occurrences_preserved(self):
        first = make_candidate(x=100)
        second = make_candidate(x=500)

        result = rank_and_select(
            [first, second]
        )

        self.assertEqual(
            len(result["selected"]),
            2,
        )

    def test_conflicting_values_resolved(self):
        first = make_candidate(
            value="12345",
            baseline_score=7.0,
        )

        second = make_candidate(
            value="12346",
            baseline_score=6.0,
        )

        result = rank_and_select(
            [first, second]
        )

        self.assertEqual(
            len(result["selected"]),
            1,
        )

        self.assertEqual(
            result["selected"][0]["normalized_text"],
            "12345",
        )

    def test_close_conflict_flagged(self):
        first = make_candidate(
            value="276A",
            baseline_score=6.65,
            confidence=0.79,
            source="control",
        )

        second = make_candidate(
            value="216A",
            baseline_score=6.48,
            confidence=0.64,
            source="sparse_text",
        )

        result = rank_and_select(
            [first, second]
        )

        self.assertEqual(
            len(result["ambiguous_alternatives"]),
            1,
        )

    def test_cross_field_conflict(self):
        first = make_candidate(
            baseline_score=7.0,
        )

        second = make_candidate(
            field="purchase_order",
            label="purchase order",
            baseline_score=6.0,
        )

        result = rank_and_select(
            [first, second]
        )

        self.assertEqual(
            len(result["selected"]),
            1,
        )

        self.assertEqual(
            result["rejected"][0]["conflict_type"],
            "cross_field_conflict",
        )

    def test_empty_candidates(self):
        result = rank_and_select([])

        self.assertEqual(
            result["selected"],
            [],
        )

        self.assertEqual(
            result["rejected"],
            [],
        )

    def test_invalid_bbox(self):
        candidate = make_candidate()

        candidate["bbox"]["xmax"] = 10

        with self.assertRaises(ValueError):
            validate_candidate(candidate)

    def test_invalid_confidence(self):
        candidate = make_candidate(
            confidence=1.5
        )

        with self.assertRaises(ValueError):
            validate_candidate(candidate)

    def test_input_not_modified(self):
        candidates = [
            make_candidate()
        ]

        original = copy.deepcopy(candidates)

        rank_and_select(candidates)

        self.assertEqual(
            candidates,
            original,
        )

    def test_deterministic_selection(self):
        first = make_candidate(
            source="control"
        )

        second = make_candidate(
            source="sparse_text"
        )

        result_a = rank_and_select(
            [first, second]
        )

        result_b = rank_and_select(
            [second, first]
        )

        self.assertEqual(
            result_a,
            result_b,
        )

    def test_score_within_range(self):
        candidate = make_candidate(
            baseline_score=100
        )

        scored = score_candidate(
            candidate,
            [candidate],
        )

        self.assertTrue(
            0 <= scored["improved_score"] <= 1
        )

    def test_candidate_accounting(self):
        candidates = [
            make_candidate(),
            make_candidate(source="contrast"),
            make_candidate(confidence=0.10),
        ]

        result = rank_and_select(candidates)

        self.assertEqual(
            len(result["selected"])
            + len(result["rejected"]),
            len(candidates),
        )

    def test_prediction_field_contract(self):
        result = rank_and_select([
            make_candidate()
        ])

        fields = to_prediction_fields(
            result["selected"]
        )

        self.assertEqual(
            set(fields[0]),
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
            fields[0]["confidence"],
            0.95,
        )


if __name__ == "__main__":
    unittest.main()
