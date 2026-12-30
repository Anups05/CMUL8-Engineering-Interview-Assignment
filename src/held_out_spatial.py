
"""Guarded spatial candidate generation for held-out invoices."""

from __future__ import annotations

from collections import defaultdict

from baseline_extractor import (
    group_ocr_lines,
    detect_labels,
    build_candidates,
)

from spatial_candidates import (
    SpatialCandidate,
    SpatialCandidateGenerator,
    validate_words,
    deduplicate_candidates,
)

from held_out_guard import (
    HeldOutGuard,
    require,
)

from held_out_enhanced_ocr import (
    validate_source_result,
    SUPPORTED_SOURCES,
)


VERSION = "1.0"


class HeldOutSpatialCandidateGenerator(
    SpatialCandidateGenerator
):
    """Reuse frozen layout-aware extraction on test OCR."""

    def __init__(
        self,
        field_config=None,
        spatial_config=None,
    ):

        self.guard = HeldOutGuard()

        self.freeze = (
            self.guard.verify_final_freeze()
        )

        super().__init__(
            field_config=field_config,
            spatial_config=spatial_config,
        )

    def validate_held_out_input(
        self,
        ocr_result,
        ocr_source,
    ):
        """Validate source identity and held-out membership."""

        require(
            isinstance(ocr_result, dict),
            "OCR result must be an object.",
        )

        require(
            ocr_source in SUPPORTED_SOURCES,
            f"Unsupported OCR source: {ocr_source}",
        )

        document_id = ocr_result.get(
            "document_id"
        )

        require(
            isinstance(document_id, str)
            and document_id in self.guard.test_ids,
            "Document is outside the held-out partition.",
        )

        validate_source_result(
            ocr_result,
            document_id,
            ocr_source,
        )

        validate_words(
            ocr_result["words"],
            ocr_result["image_width"],
            ocr_result["image_height"],
        )

    def generate_original_candidates(
        self,
        ocr_result,
    ):
        """Generate candidates from original OCR lines."""

        words = ocr_result["words"]

        if not words:
            return []

        width = ocr_result["image_width"]
        height = ocr_result["image_height"]

        lines = group_ocr_lines(words)

        # Original-line extraction uses the original
        # baseline aliases, not the expanded visual aliases.
        labels = detect_labels(
            lines,
            self.baseline.aliases,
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

    def generate(
        self,
        ocr_result,
        ocr_source="control",
    ):
        """Generate candidates from one authorized OCR source."""

        self.validate_held_out_input(
            ocr_result,
            ocr_source,
        )

        original = (
            self.generate_original_candidates(
                ocr_result
            )
        )

        # Inherited method preserves visual-row
        # reconstruction and expanded blocking labels.
        visual = (
            self.generate_visual_candidates(
                ocr_result
            )
        )

        combined = [
            SpatialCandidate(
                candidate=candidate,
                ocr_source=ocr_source,
                layout_sources=(
                    "original_lines",
                ),
            )
            for candidate in original
        ]

        combined.extend(
            SpatialCandidate(
                candidate=candidate,
                ocr_source=ocr_source,
                layout_sources=(
                    "visual_rows",
                ),
            )
            for candidate in visual
        )

        return deduplicate_candidates(
            combined
        )

    def generate_multiple(
        self,
        ocr_results,
    ):
        """Combine candidates across frozen OCR sources."""

        require(
            isinstance(ocr_results, dict)
            and bool(ocr_results),
            "No OCR results supplied.",
        )

        require(
            "control" in ocr_results,
            "Primary control OCR is required.",
        )

        require(
            set(ocr_results).issubset(
                SUPPORTED_SOURCES
            ),
            "Unsupported OCR source supplied.",
        )

        control = ocr_results["control"]

        self.validate_held_out_input(
            control,
            "control",
        )

        document_id = control["document_id"]

        candidates = []

        for source, result in ocr_results.items():

            validate_source_result(
                result,
                document_id,
                source,
                reference=control,
            )

            candidates.extend(
                self.generate(
                    result,
                    ocr_source=source,
                )
            )

        return deduplicate_candidates(
            candidates
        )
