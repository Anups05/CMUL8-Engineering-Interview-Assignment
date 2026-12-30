
"""Collect frozen OCR sources for held-out extraction."""

from __future__ import annotations

import time

from held_out_guard import (
    HeldOutAccessError,
    require,
)

from held_out_ocr import (
    HeldOutOCREngine,
    configuration_for_source,
)


SUPPORTED_SOURCES = (
    "control",
    "sparse_text",
)


def validate_source_result(
    result,
    document_id,
    source,
    reference=None,
):
    """Validate OCR source identity and configuration."""

    require(
        isinstance(result, dict),
        "OCR source result must be an object.",
    )

    require(
        source in SUPPORTED_SOURCES,
        f"Unsupported OCR source: {source}",
    )

    require(
        result.get("document_id") == document_id,
        "OCR document identity mismatch.",
    )

    require(
        result.get("dataset_split") == "test",
        "Expected held-out OCR result.",
    )

    require(
        type(result.get("page_number")) is int
        and result["page_number"] == 1,
        "Only original PDF page 1 is supported.",
    )

    require(
        result.get("ocr_source") == source,
        "OCR source identity mismatch.",
    )

    require(
        result.get("ocr_completed") is True,
        "OCR did not complete.",
    )

    require(
        result.get("status") in {
            "completed",
            "completed_with_warnings",
            "no_valid_words",
        },
        "Unsupported OCR completion status.",
    )

    require(
        result.get("ocr_configuration")
        == configuration_for_source(source),
        "OCR configuration differs from frozen settings.",
    )

    require(
        isinstance(result.get("words"), list),
        "OCR words must be a list.",
    )

    for key in ("image_width", "image_height"):

        require(
            type(result.get(key)) is int
            and result[key] > 0,
            f"Invalid OCR dimension: {key}",
        )

    for key in (
        "image_sha256",
        "split_sha256",
        "final_freeze_sha256",
    ):

        value = result.get(key)

        require(
            isinstance(value, str)
            and len(value) == 64
            and all(
                char in "0123456789abcdef"
                for char in value.lower()
            ),
            f"Invalid OCR fingerprint: {key}",
        )

    if reference is not None:

        for key in (
            "document_id",
            "dataset_split",
            "page_number",
            "image_width",
            "image_height",
            "image_sha256",
            "split_sha256",
            "final_freeze_sha256",
        ):

            require(
                result.get(key) == reference.get(key),
                f"OCR source mismatch: {key}",
            )


def summarize_source(source, result, elapsed):
    """Create compact OCR diagnostics."""

    return {
        "source": source,
        "status": result["status"],
        "word_count": len(result["words"]),
        "cache_hit": result.get("cache_hit", False),
        "cache_status": result.get("cache_status"),
        "elapsed_seconds": round(elapsed, 6),
        "configuration": dict(
            result["ocr_configuration"]
        ),
    }


class HeldOutEnhancedOCR:
    """Collect control and sparse-text OCR."""

    def __init__(self, engine=None):

        self.engine = (
            HeldOutOCREngine()
            if engine is None
            else engine
        )

        self.guard = self.engine.guard

        self.freeze = (
            self.guard.verify_final_freeze()
        )

    def collect_ocr(self, document_id):
        """Return OCR results, source reports and errors."""

        self.engine.validate_document(
            document_id,
            1,
        )

        results = {}
        source_reports = []
        errors = []

        # Control OCR is mandatory.
        started = time.perf_counter()

        control = self.engine.recognize(
            document_id,
            page_number=1,
            source="control",
        )

        validate_source_result(
            control,
            document_id,
            "control",
        )

        results["control"] = control

        source_reports.append(
            summarize_source(
                "control",
                control,
                time.perf_counter() - started,
            )
        )

        # Sparse-text OCR is the frozen alternative.
        started = time.perf_counter()

        try:

            sparse = self.engine.recognize(
                document_id,
                page_number=1,
                source="sparse_text",
            )

            validate_source_result(
                sparse,
                document_id,
                "sparse_text",
                reference=control,
            )

            results["sparse_text"] = sparse

            source_reports.append(
                summarize_source(
                    "sparse_text",
                    sparse,
                    time.perf_counter() - started,
                )
            )

        except HeldOutAccessError:

            # Never suppress authorization or
            # integrity failures.
            raise

        except Exception as exc:

            message = (
                f"Sparse-text OCR failed: "
                f"{type(exc).__name__}: {exc}"
            )

            errors.append(message)

            source_reports.append({
                "source": "sparse_text",
                "status": "failed",
                "error": message,
                "elapsed_seconds": round(
                    time.perf_counter() - started,
                    6,
                ),
            })

        return results, source_reports, errors
