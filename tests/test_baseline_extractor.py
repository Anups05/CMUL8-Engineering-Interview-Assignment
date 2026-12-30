import sys
import unittest

from pathlib import Path

from jsonschema import Draft202012Validator

import json


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src"),
)

from baseline_extractor import (
    BaselineExtractor,
    canonical_label,
    group_ocr_lines,
    union_bbox,
    validate_value,
)


def make_word(
    text,
    token_id,
    x,
    y,
    width=None,
    height=20,
    confidence=95.0,
    block=1,
    paragraph=1,
    line=1,
    word_number=1,
):
    if width is None:
        width = max(12, len(text) * 9)

    return {
        "token_id": token_id,
        "token_uid": (
            f"synthetic:p001:t{token_id:06d}"
        ),
        "text": text,
        "page_number": 1,
        "engine_page_number": 1,
        "confidence": confidence,
        "block_number": block,
        "paragraph_number": paragraph,
        "line_number": line,
        "word_number": word_number,
        "source_tsv_row": token_id + 1,
        "bbox": {
            "xmin": x,
            "ymin": y,
            "xmax": x + width,
            "ymax": y + height,
        },
    }


def make_result(rows):
    words = []
    token_id = 1

    for line_number, row in enumerate(
        rows,
        start=1,
    ):
        if isinstance(row, str):
            text = row
            x = 50
            y = 50 + (line_number - 1) * 60
            block = 1

        else:
            text = row["text"]
            x = row.get("x", 50)
            y = row.get(
                "y",
                50 + (line_number - 1) * 60,
            )
            block = row.get("block", 1)

        for word_number, text_token in enumerate(
            text.split(),
            start=1,
        ):
            word = make_word(
                text=text_token,
                token_id=token_id,
                x=x,
                y=y,
                block=block,
                line=line_number,
                word_number=word_number,
            )

            words.append(word)

            x = word["bbox"]["xmax"] + 8

            token_id += 1

    return {
        "document_id": "synthetic",
        "dataset_split": "development",
        "page_number": 1,
        "image_width": 1600,
        "image_height": 2100,
        "coordinate_space": "rendered_image_pixels",
        "coordinate_convention": "top_left_origin_xyxy",
        "confidence_scale": "0-100",
        "ocr_completed": True,
        "status": (
            "completed"
            if words
            else "no_valid_words"
        ),
        "words": words,
        "word_count": len(words),
    }


def as_field_map(fields):
    return {
        field["field_name"]: field
        for field in fields
    }


class TestTextAndGeometry(unittest.TestCase):
    def test_canonical_label(self):
        self.assertEqual(
            canonical_label("INVOICE NO:"),
            "invoice no",
        )

    def test_hash_label(self):
        self.assertEqual(
            canonical_label("Invoice #"),
            "invoice number",
        )

    def test_purchase_order_label(self):
        self.assertEqual(
            canonical_label("P.O. No."),
            "po no",
        )

    def test_union_bbox(self):
        words = [
            make_word(
                "12",
                1,
                100,
                100,
                width=20,
            ),
            make_word(
                "May",
                2,
                130,
                100,
                width=30,
            ),
        ]

        self.assertEqual(
            union_bbox(words),
            {
                "xmin": 100,
                "ymin": 100,
                "xmax": 160,
                "ymax": 120,
            },
        )

    def test_group_lines(self):
        result = make_result([
            "Invoice No 12345",
            "Invoice Date 12/05/2024",
        ])

        lines = group_ocr_lines(
            result["words"]
        )

        self.assertEqual(len(lines), 2)

        self.assertEqual(
            len(lines[0].words),
            3,
        )

    def test_empty_bbox_rejected(self):
        with self.assertRaises(ValueError):
            union_bbox([])


class TestValueValidation(unittest.TestCase):
    def test_invoice_identifier(self):
        self.assertEqual(
            validate_value(
                "invoice_number",
                "INV-00125",
            ),
            "INV-00125",
        )

    def test_preserve_leading_zeros(self):
        self.assertEqual(
            validate_value(
                "invoice_number",
                "000125",
            ),
            "000125",
        )

    def test_purchase_order_identifier(self):
        self.assertEqual(
            validate_value(
                "purchase_order",
                "PO-5678",
            ),
            "PO-5678",
        )

    def test_reject_plain_word_identifier(self):
        self.assertIsNone(
            validate_value(
                "invoice_number",
                "CUSTOMER",
            )
        )

    def test_reject_date_as_identifier(self):
        self.assertIsNone(
            validate_value(
                "invoice_number",
                "12/05/2024",
            )
        )

    def test_reject_decimal_as_identifier(self):
        self.assertIsNone(
            validate_value(
                "invoice_number",
                "125.50",
            )
        )

    def test_valid_date(self):
        self.assertEqual(
            validate_value(
                "invoice_date",
                "12 May 2024",
            ),
            "2024-05-12",
        )

    def test_invalid_date(self):
        self.assertIsNone(
            validate_value(
                "invoice_date",
                "31/02/2024",
            )
        )

    def test_currency_amount(self):
        self.assertEqual(
            validate_value(
                "total_amount",
                "$1,080.00",
            ),
            "1080.00",
        )

    def test_negative_amount(self):
        self.assertEqual(
            validate_value(
                "amount_due",
                "(125.50)",
            ),
            "-125.50",
        )

    def test_invalid_amount(self):
        self.assertIsNone(
            validate_value(
                "total_amount",
                "1,2,3.00",
            )
        )


class TestBaselineExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = BaselineExtractor()

    def extract(self, rows):
        return as_field_map(
            self.extractor.extract(
                make_result(rows)
            )
        )

    def test_extract_all_five_fields(self):
        fields = self.extract([
            "Invoice No: INV-00125",
            "Invoice Date: 12 May 2024",
            "PO Number: PO-5678",
            "Grand Total: $1,080.00",
            "Amount Due: $1,080.00",
        ])

        self.assertEqual(
            set(fields),
            {
                "invoice_number",
                "invoice_date",
                "purchase_order",
                "total_amount",
                "amount_due",
            },
        )

        self.assertEqual(
            fields["invoice_number"]["normalized_text"],
            "INV-00125",
        )

        self.assertEqual(
            fields["invoice_date"]["normalized_text"],
            "2024-05-12",
        )

        self.assertEqual(
            fields["purchase_order"]["normalized_text"],
            "PO-5678",
        )

        self.assertEqual(
            fields["total_amount"]["normalized_text"],
            "1080.00",
        )

        self.assertEqual(
            fields["amount_due"]["normalized_text"],
            "1080.00",
        )

    def test_invoice_number_hash_alias(self):
        fields = self.extract([
            "Invoice # 000123",
        ])

        self.assertEqual(
            fields["invoice_number"]["normalized_text"],
            "000123",
        )

    def test_value_below_label(self):
        fields = self.extract([
            {
                "text": "Invoice Date",
                "x": 100,
                "y": 100,
            },
            {
                "text": "12 May 2024",
                "x": 100,
                "y": 135,
            },
        ])

        self.assertEqual(
            fields["invoice_date"]["normalized_text"],
            "2024-05-12",
        )

    def test_value_in_separate_ocr_block(self):
        fields = self.extract([
            {
                "text": "Invoice Number",
                "x": 100,
                "y": 100,
                "block": 1,
            },
            {
                "text": "INV-9988",
                "x": 350,
                "y": 100,
                "block": 2,
            },
        ])

        self.assertEqual(
            fields["invoice_number"]["normalized_text"],
            "INV-9988",
        )

    def test_subtotal_not_total(self):
        fields = self.extract([
            "Subtotal: $100.00",
        ])

        self.assertNotIn(
            "total_amount",
            fields,
        )

    def test_tax_not_total(self):
        fields = self.extract([
            "Total Tax: $10.00",
        ])

        self.assertNotIn(
            "total_amount",
            fields,
        )

    def test_total_after_subtotal(self):
        fields = self.extract([
            "Subtotal: $100.00",
            "Grand Total: $110.00",
        ])

        self.assertEqual(
            fields["total_amount"]["normalized_text"],
            "110.00",
        )

    def test_total_due_not_total_amount(self):
        fields = self.extract([
            "Total Due: $125.00",
        ])

        self.assertIn(
            "amount_due",
            fields,
        )

        self.assertNotIn(
            "total_amount",
            fields,
        )

    def test_total_does_not_invent_amount_due(self):
        fields = self.extract([
            "Grand Total: $125.00",
        ])

        self.assertIn(
            "total_amount",
            fields,
        )

        self.assertNotIn(
            "amount_due",
            fields,
        )

    def test_due_date_not_invoice_date(self):
        fields = self.extract([
            "Due Date: 12/05/2024",
        ])

        self.assertNotIn(
            "invoice_date",
            fields,
        )

    def test_order_date_not_invoice_date(self):
        fields = self.extract([
            "Order Date: 12/05/2024",
        ])

        self.assertNotIn(
            "invoice_date",
            fields,
        )

    def test_account_number_not_invoice_number(self):
        fields = self.extract([
            "Account Number: 123456",
        ])

        self.assertNotIn(
            "invoice_number",
            fields,
        )

    def test_missing_fields_are_allowed(self):
        fields = self.extract([
            "Invoice Number: INV-123",
        ])

        self.assertEqual(
            set(fields),
            {"invoice_number"},
        )

    def test_no_labels_no_predictions(self):
        fields = self.extract([
            "Thank you for your business",
            "123456",
            "$100.00",
        ])

        self.assertEqual(fields, {})

    def test_multiple_labels_on_same_line(self):
        fields = self.extract([
            "Invoice No: INV-123 PO Number: PO-456",
        ])

        self.assertEqual(
            fields["invoice_number"]["normalized_text"],
            "INV-123",
        )

        self.assertEqual(
            fields["purchase_order"]["normalized_text"],
            "PO-456",
        )

    def test_value_bbox_excludes_label(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        fields = as_field_map(
            self.extractor.extract(result)
        )

        expected_bbox = result["words"][-1]["bbox"]

        self.assertEqual(
            fields["invoice_number"]["bbox"],
            expected_bbox,
        )

    def test_multiword_date_bbox(self):
        result = make_result([
            "Invoice Date: 12 May 2024",
        ])

        fields = as_field_map(
            self.extractor.extract(result)
        )

        expected_bbox = union_bbox(
            result["words"][-3:]
        )

        self.assertEqual(
            fields["invoice_date"]["bbox"],
            expected_bbox,
        )

    def test_confidence_scale(self):
        fields = self.extract([
            "Invoice No: INV-123",
        ])

        self.assertAlmostEqual(
            fields["invoice_number"]["confidence"],
            0.95,
        )

    def test_low_confidence_value_retained(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        result["words"][-1]["confidence"] = 25.0

        fields = as_field_map(
            self.extractor.extract(result)
        )

        self.assertEqual(
            fields["invoice_number"]["confidence"],
            0.25,
        )

    def test_deterministic_extraction(self):
        result = make_result([
            "Invoice No: INV-123",
            "Grand Total: $125.00",
        ])

        first = self.extractor.extract(result)
        second = self.extractor.extract(result)

        self.assertEqual(first, second)

    def test_duplicate_field_candidates(self):
        fields = self.extract([
            "Invoice No: INV-123",
            "Invoice Number: INV-456",
        ])

        self.assertEqual(
            len(fields),
            1,
        )

    def test_empty_ocr_result(self):
        fields = self.extractor.extract(
            make_result([])
        )

        self.assertEqual(fields, [])

    def test_held_out_result_rejected(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        result["dataset_split"] = "test"

        with self.assertRaises(ValueError):
            self.extractor.extract(result)

    def test_non_first_page_rejected(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        result["page_number"] = 2

        with self.assertRaises(ValueError):
            self.extractor.extract(result)

    def test_uncompleted_ocr_rejected(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        result["ocr_completed"] = False

        with self.assertRaises(ValueError):
            self.extractor.extract(result)


class TestPredictionContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor = BaselineExtractor()

        schema_path = (
            ROOT
            / "schemas"
            / "prediction.schema.json"
        )

        with schema_path.open(
            encoding="utf-8-sig"
        ) as file:
            schema = json.load(file)

        cls.validator = Draft202012Validator(
            schema
        )

    def test_successful_prediction_schema(self):
        prediction = self.extractor.predict(
            make_result([
                "Invoice No: INV-123",
                "Grand Total: $125.00",
            ])
        )

        errors = list(
            self.validator.iter_errors(
                prediction
            )
        )

        self.assertEqual(errors, [])

        self.assertEqual(
            prediction["status"],
            "success",
        )

    def test_missing_fields_success_status(self):
        prediction = self.extractor.predict(
            make_result([
                "Thank you for your business",
            ])
        )

        self.assertEqual(
            prediction["status"],
            "success",
        )

        self.assertEqual(
            prediction["fields"],
            [],
        )

        self.assertEqual(
            prediction["errors"],
            [],
        )

    def test_empty_ocr_partial_status(self):
        prediction = self.extractor.predict(
            make_result([])
        )

        self.assertEqual(
            prediction["status"],
            "partial",
        )

        self.assertTrue(
            prediction["errors"]
        )

        self.assertEqual(
            list(
                self.validator.iter_errors(
                    prediction
                )
            ),
            [],
        )

    def test_ocr_warning_partial_status(self):
        result = make_result([
            "Invoice No: INV-123",
        ])

        result["status"] = "completed_with_warnings"

        prediction = self.extractor.predict(
            result
        )

        self.assertEqual(
            prediction["status"],
            "partial",
        )

        self.assertTrue(
            prediction["errors"]
        )

        self.assertEqual(
            list(
                self.validator.iter_errors(
                    prediction
                )
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()