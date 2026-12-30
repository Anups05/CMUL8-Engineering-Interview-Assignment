
import copy
import sys
import unittest

from pathlib import Path
from unittest.mock import Mock

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from improved_extractor import ImprovedExtractor


FIELD_NAMES = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

COMBINED_FIELDS = {
    "invoice_date",
    "invoice_number",
}

CONTROL_FIELDS = {
    "total_amount",
    "amount_due",
    "purchase_order",
}


def make_field(name, source, index=0):
    return {
        "field_name": name,
        "raw_text": f"{source}-{name}-{index}",
        "normalized_text": f"{source}-{name}-{index}",
        "page_number": 1,
        "bbox": {
            "xmin": 10 + index * 100,
            "ymin": 20,
            "xmax": 80 + index * 100,
            "ymax": 40,
        },
        "confidence": 0.9,
    }


def make_branch(source):
    fields = [
        make_field(name, source)
        for name in FIELD_NAMES
    ]

    selected = [
        {
            **copy.deepcopy(field),
            "bbox_refinement": {
                "bbox_changed": True,
            },
        }
        for field in fields
    ]

    rejected = [
        make_field(name, source, 1)
        for name in FIELD_NAMES
    ]

    return {
        "fields": fields,
        "candidate_count": 10,
        "selected_count": 5,
        "rejected_count": 5,
        "refined_count": 5,
        "duplicate_fields_removed": 0,
        "ambiguous_count": 0,
        "selected_candidates": selected,
        "rejected_candidates": rejected,
        "ambiguous_alternatives": [],
        "changed_bbox_count": 5,
    }


class FieldPolicyTests(unittest.TestCase):

    def setUp(self):
        self.extractor = ImprovedExtractor.__new__(
            ImprovedExtractor
        )

        self.combined = make_branch("combined")
        self.control = make_branch("control")

        self.ocr_results = {
            "control": {"source": "control"},
            "sparse_text": {"source": "sparse_text"},
        }

    def run_policy(self):
        self.extractor.extract_from_ocr = Mock(
            side_effect=[
                self.combined,
                self.control,
            ]
        )

        return self.extractor.extract_field_policy(
            self.ocr_results
        )

    def test_all_five_fields_preserved(self):
        result = self.run_policy()

        self.assertEqual(len(result["fields"]), 5)

        self.assertEqual(
            {f["field_name"] for f in result["fields"]},
            set(FIELD_NAMES),
        )

    def test_date_uses_combined_branch(self):
        result = self.run_policy()

        field = next(
            f for f in result["fields"]
            if f["field_name"] == "invoice_date"
        )

        self.assertTrue(
            field["raw_text"].startswith("combined-")
        )

    def test_invoice_number_uses_combined_branch(self):
        result = self.run_policy()

        field = next(
            f for f in result["fields"]
            if f["field_name"] == "invoice_number"
        )

        self.assertTrue(
            field["raw_text"].startswith("combined-")
        )

    def test_amount_fields_use_control(self):
        result = self.run_policy()

        for field in result["fields"]:
            if field["field_name"] in {
                "total_amount", "amount_due"
            }:
                self.assertTrue(
                    field["raw_text"].startswith("control-")
                )

    def test_purchase_order_uses_control(self):
        result = self.run_policy()

        field = next(
            f for f in result["fields"]
            if f["field_name"] == "purchase_order"
        )

        self.assertTrue(
            field["raw_text"].startswith("control-")
        )

    def test_two_extraction_branches(self):
        self.run_policy()

        calls = (
            self.extractor.extract_from_ocr.call_args_list
        )

        self.assertEqual(len(calls), 2)

        self.assertEqual(
            calls[0].args[0],
            self.ocr_results,
        )

        self.assertEqual(
            calls[1].args[0],
            {"control": self.ocr_results["control"]},
        )

    def test_candidate_accounting(self):
        result = self.run_policy()

        self.assertEqual(
            result["candidate_count"],
            result["selected_count"]
            + result["rejected_count"],
        )

        self.assertEqual(result["candidate_count"], 10)
        self.assertEqual(result["selected_count"], 5)
        self.assertEqual(result["rejected_count"], 5)

    def test_field_accounting(self):
        result = self.run_policy()

        self.assertEqual(
            result["selected_count"]
            - result["duplicate_fields_removed"],
            len(result["fields"]),
        )

    def test_selected_candidate_sources(self):
        result = self.run_policy()

        for candidate in result["selected_candidates"]:
            name = candidate["field_name"]

            source = (
                "combined"
                if name in COMBINED_FIELDS
                else "control"
            )

            self.assertTrue(
                candidate["raw_text"].startswith(source)
            )

    def test_rejected_candidate_sources(self):
        result = self.run_policy()

        for candidate in result["rejected_candidates"]:
            name = candidate["field_name"]

            source = (
                "combined"
                if name in COMBINED_FIELDS
                else "control"
            )

            self.assertTrue(
                candidate["raw_text"].startswith(source)
            )

    def test_bbox_change_accounting(self):
        result = self.run_policy()

        self.assertEqual(
            result["changed_bbox_count"],
            5,
        )

    def test_multiple_occurrences_preserved(self):
        extra = make_field(
            "purchase_order",
            "control",
            2,
        )

        self.control["fields"].append(extra)

        self.control["selected_candidates"].append(
            copy.deepcopy(extra)
        )

        self.control["selected_count"] += 1
        self.control["candidate_count"] += 1
        self.control["refined_count"] += 1

        result = self.run_policy()

        purchase_orders = [
            f for f in result["fields"]
            if f["field_name"] == "purchase_order"
        ]

        self.assertEqual(len(purchase_orders), 2)

    def test_missing_field_not_invented(self):
        self.control["fields"] = [
            f for f in self.control["fields"]
            if f["field_name"] != "amount_due"
        ]

        self.control["selected_candidates"] = [
            c for c in self.control["selected_candidates"]
            if c["field_name"] != "amount_due"
        ]

        self.control["selected_count"] -= 1
        self.control["candidate_count"] -= 1
        self.control["refined_count"] -= 1
        self.control["changed_bbox_count"] -= 1

        result = self.run_policy()

        self.assertNotIn(
            "amount_due",
            {f["field_name"] for f in result["fields"]},
        )

    def test_ambiguity_accounting(self):
        self.combined["ambiguous_count"] = 2
        self.control["ambiguous_count"] = 1

        result = self.run_policy()

        self.assertEqual(result["ambiguous_count"], 3)

    def test_branch_diagnostics_preserved(self):
        result = self.run_policy()

        self.assertEqual(
            result["branch_diagnostics"]["combined"],
            self.combined,
        )

        self.assertEqual(
            result["branch_diagnostics"]["control"],
            self.control,
        )

    def test_inputs_not_modified(self):
        before = copy.deepcopy(self.ocr_results)
        combined_before = copy.deepcopy(self.combined)
        control_before = copy.deepcopy(self.control)

        self.run_policy()

        self.assertEqual(self.ocr_results, before)
        self.assertEqual(self.combined, combined_before)
        self.assertEqual(self.control, control_before)

    def test_deterministic_merge(self):
        first = self.run_policy()
        second = self.run_policy()

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)
