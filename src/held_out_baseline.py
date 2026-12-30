
"""Guarded baseline extraction for held-out invoices."""

from __future__ import annotations

import time
from collections import defaultdict

from baseline_extractor import (
    BaselineExtractor,
    group_ocr_lines,
    detect_labels,
    build_candidates,
)

from held_out_guard import (
    HeldOutGuard,
    require,
)

from validate_predictions import PredictionValidator


class HeldOutBaselineExtractor(BaselineExtractor):
    """Preserve frozen baseline extraction on test documents."""

    def __init__(self):

        self.guard = HeldOutGuard()

        self.freeze = (
            self.guard.verify_final_freeze()
        )

        super().__init__()

        self.validator = PredictionValidator()

    def validate_ocr_input(self, ocr_result):
        """Validate held-out OCR identity and page scope."""

        require(
            isinstance(ocr_result, dict),
            "OCR result must be an object.",
        )

        require(
            ocr_result.get("dataset_split") == "test",
            "Expected held-out OCR result.",
        )

        require(
            ocr_result.get("document_id")
            in self.guard.test_ids,
            "OCR document is outside the held-out partition.",
        )

        require(
            type(ocr_result.get("page_number")) is int
            and ocr_result["page_number"] == 1,
            "Only original PDF page 1 is permitted.",
        )

        require(
            ocr_result.get("ocr_completed") is True,
            "OCR was not completed.",
        )

        require(
            ocr_result.get("status") in {
                "completed",
                "completed_with_warnings",
                "no_valid_words",
            },
            "Unsupported OCR status.",
        )

        require(
            ocr_result.get("ocr_source") == "control",
            "Baseline extraction requires control OCR.",
        )

        require(
            isinstance(ocr_result.get("words"), list),
            "OCR words must be a list.",
        )

    def extract_candidates(self, ocr_result):
        """Reuse the original candidate-generation algorithm."""

        self.validate_ocr_input(ocr_result)

        words = ocr_result["words"]

        if not words:
            return []

        width = ocr_result["image_width"]
        height = ocr_result["image_height"]

        if width <= 0 or height <= 0:
            raise ValueError(
                "Invalid image dimensions"
            )

        lines = group_ocr_lines(words)

        labels = detect_labels(
            lines,
            self.aliases,
        )

        labels_by_line = defaultdict(list)

        for label in labels:
            labels_by_line[
                label.line_index
            ].append(label)

        candidates = []

        for label in labels:

            if label.field_name == "__blocked__":
                continue

            candidates.extend(
                build_candidates(
                    label,
                    lines,
                    labels,
                    labels_by_line,
                    width,
                    height,
                )
            )

        return candidates

    def predict(self, ocr_result):
        """Build a schema-compatible test prediction."""

        started = time.perf_counter()

        self.validate_ocr_input(ocr_result)

        # Inherited extract() preserves original
        # candidate selection and field construction.
        fields = self.extract(ocr_result)

        errors = []

        status = "success"

        if ocr_result["status"] == "no_valid_words":

            status = "partial"

            errors.append(
                "OCR completed without valid words"
            )

        elif (
            ocr_result["status"]
            == "completed_with_warnings"
        ):

            status = "partial"

            errors.append(
                "OCR completed with invalid or malformed rows"
            )

        prediction = {
            "schema_version": "1.0",
            "document_id": ocr_result["document_id"],
            "dataset_split": "test",
            "method": "baseline",
            "status": status,
            "processing_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "pages_processed": [1],
            "fields": fields,
            "errors": errors,
        }

        self.validator.validate_or_raise(
            prediction
        )

        return prediction
