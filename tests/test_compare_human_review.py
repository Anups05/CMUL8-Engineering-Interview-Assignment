
"""Unit tests for human review comparison reporting."""

import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from compare_human_review import (
    METHODS,
    METRICS,
    FIELDS,
    relative_change,
    error_reduction,
    percentage_point_change,
    direction,
    validate_run_id,
    verify_scores,
    comparison_row,
    build_aggregate_comparison,
    build_per_field_comparison,
    build_error_analysis,
    build_regression_analysis,
)


def make_summaries():

    summaries = {}

    for method, score in zip(
        METHODS,
        (0.3, 0.4, 0.8),
    ):

        counts = {
            "precision": score,
            "recall": score,
            "f1": score,
            "tp": int(score * 10),
            "fp": 10 - int(score * 10),
            "fn": 10 - int(score * 10),
        }

        summaries[method] = {
            "metrics": {
                metric: {
                    "micro_average": dict(counts),
                    "macro_average": dict(counts),
                    "per_field": {
                        field: dict(counts)
                        for field in FIELDS
                    },
                }
                for metric in METRICS
            }
        }

    return summaries


class TestHumanReviewComparison(unittest.TestCase):

    def test_percentage_point_change(self):

        self.assertAlmostEqual(
            percentage_point_change(0.4, 0.8),
            40.0,
        )

    def test_relative_change(self):

        self.assertAlmostEqual(
            relative_change(0.4, 0.8),
            100.0,
        )

    def test_relative_change_zero_denominator(self):

        self.assertIsNone(
            relative_change(0, 0.8)
        )

    def test_error_reduction(self):

        self.assertAlmostEqual(
            error_reduction(28, 16),
            42.857142857142854,
        )

    def test_error_increase(self):

        self.assertEqual(
            error_reduction(2, 4),
            -100.0,
        )

    def test_error_reduction_zero_denominator(self):

        self.assertIsNone(
            error_reduction(0, 4)
        )

    def test_improved_direction(self):

        self.assertEqual(
            direction(0.3, 0.4),
            "improved",
        )

    def test_regressed_direction(self):

        self.assertEqual(
            direction(0.4, 0.3),
            "regressed",
        )

    def test_unchanged_direction(self):

        self.assertEqual(
            direction(0.4, 0.4),
            "unchanged",
        )

    def test_valid_run_id(self):

        validate_run_id("human_review_v1")

    def test_invalid_run_id(self):

        for value in (
            "../outside",
            "",
            "a/b",
            "a\\b",
            "invalid run",
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    validate_run_id(value)

    def test_valid_scores(self):

        verify_scores({
            "tp": 5,
            "fp": 5,
            "fn": 5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
        })

    def test_invalid_scores(self):

        with self.assertRaises(ValueError):

            verify_scores({
                "tp": 5,
                "fp": 5,
                "fn": 5,
                "precision": 0.9,
                "recall": 0.5,
                "f1": 0.5,
            })

    def test_comparison_row(self):

        row = comparison_row(
            "joint",
            "micro_average",
            "f1",
            0.3,
            0.4,
            0.8,
        )

        self.assertAlmostEqual(
            row["human_vs_improved_pp"],
            40.0,
        )

        self.assertEqual(
            row["human_vs_improved_direction"],
            "improved",
        )

    def test_aggregate_row_count(self):

        rows = build_aggregate_comparison(
            make_summaries()
        )

        self.assertEqual(len(rows), 18)

    def test_per_field_row_count(self):

        rows = build_per_field_comparison(
            make_summaries()
        )

        self.assertEqual(len(rows), 45)

    def test_error_analysis_row_count(self):

        rows = build_error_analysis(
            make_summaries()
        )

        self.assertEqual(len(rows), 18)

    def test_error_analysis_tp_change(self):

        rows = build_error_analysis(
            make_summaries()
        )

        self.assertEqual(
            rows[0]["human_vs_improved_tp_change"],
            4,
        )

    def test_regression_analysis(self):

        summaries = make_summaries()

        aggregate = build_aggregate_comparison(
            summaries
        )

        fields = build_per_field_comparison(
            summaries
        )

        result = build_regression_analysis(
            aggregate,
            fields,
        )

        self.assertEqual(
            result["aggregate"]
            ["human_vs_improved"]["improved"],
            18,
        )

        self.assertEqual(
            result["per_field"]
            ["human_vs_improved"]["improved"],
            45,
        )

    def test_regression_is_preserved(self):

        row = comparison_row(
            "text",
            "amount_due",
            "precision",
            1.0,
            1.0,
            0.55,
        )

        result = build_regression_analysis(
            [],
            [row],
        )

        self.assertEqual(
            result["per_field"]
            ["human_vs_improved"]["regressed"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
