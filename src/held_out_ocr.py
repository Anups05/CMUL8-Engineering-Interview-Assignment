
"""Guarded OCR adapter for the frozen held-out partition."""

from __future__ import annotations

import io
import time
from pathlib import Path

import verify_ocr as core

from image_preprocessing import preprocess_image

from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
    require,
    sha256_file,
)

from ocr_engine import (
    OCREngine,
    CONFIG,
    CACHE_VERSION,
    fingerprint,
    build_cache_identity,
    validate_ocr_result,
    write_cache,
)


ROOT = Path(__file__).resolve().parents[1]

TEST_CACHE_DIR = (
    ROOT / "artifacts" / "ocr_cache" / "test"
)

ADAPTER_VERSION = "1.1"

SUPPORTED_SOURCES = (
    "control",
    "sparse_text",
)


def configuration_for_source(source):
    """Return the original frozen OCR configuration."""

    if source not in SUPPORTED_SOURCES:
        raise ValueError(
            f"Unsupported OCR source: {source}"
        )

    configuration = dict(CONFIG)

    if source == "sparse_text":
        configuration["psm"] = 11
        configuration["preprocessing"] = "original"

    return configuration


def prepare_ocr_input(image, source):
    """Preserve the original source-specific image preparation."""

    configuration = configuration_for_source(source)

    width, height = image.size

    if source == "control":

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="PNG",
        )

        return buffer.getvalue()

    processed = preprocess_image(
        image,
        configuration["preprocessing"],
    )

    try:

        if processed.size != (width, height):
            raise RuntimeError(
                "Preprocessing changed dimensions."
            )

        buffer = io.BytesIO()

        processed.save(
            buffer,
            format="PNG",
        )

        return buffer.getvalue()

    finally:

        if processed is not image:
            processed.close()


def validate_test_ocr_result(
    result,
    document_id,
    page_number,
    width,
    height,
):
    """Validate test identity and reuse original geometry checks."""

    require(
        isinstance(result, dict),
        "OCR result must be an object.",
    )

    require(
        result.get("dataset_split") == "test",
        "Expected held-out OCR result.",
    )

    # The original validator hardcodes development.
    # Adapt only a temporary validation copy.
    # The actual OCR result retains its test identity.
    validation_copy = {
        **result,
        "dataset_split": "development",
    }

    return validate_ocr_result(
        validation_copy,
        document_id,
        page_number,
        width,
        height,
    )


def load_test_cache(
    path,
    identity,
    document_id,
    page_number,
    width,
    height,
):
    """Read and validate a held-out cache record."""

    if not path.is_file():
        return None, "miss"

    try:

        record, _ = core.load_json(path)

        require(
            record.get("cache_version") == CACHE_VERSION,
            "Cache version mismatch.",
        )

        require(
            record.get("identity") == identity,
            "Cache identity mismatch.",
        )

        require(
            record.get("cache_key") == fingerprint(identity),
            "Cache key mismatch.",
        )

        result = record["result"]

        require(
            record.get("result_sha256")
            == fingerprint(result),
            "Cached OCR checksum mismatch.",
        )

        validate_test_ocr_result(
            result,
            document_id,
            page_number,
            width,
            height,
        )

        require(
            result["status"] != "no_valid_words",
            "Empty OCR result cannot be cached.",
        )

        return result, "hit"

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        HeldOutAccessError,
    ):

        return None, "invalid"


class HeldOutOCREngine:
    """Reuse frozen OCR algorithms with guarded test access."""

    def __init__(self):

        self.guard = HeldOutGuard()

        # Authorization precedes OCR initialization.
        self.freeze = self.guard.verify_final_freeze()

        self.engine = OCREngine()

        self.context = self.engine.context

        self.configuration = dict(CONFIG)

        self.environment = self.engine.environment

        self.cache_enabled = self.engine.cache_enabled

        self.implementation = {
            **self.engine.implementation,
            "held_out_adapter_version": ADAPTER_VERSION,
            "held_out_adapter_sha256": sha256_file(
                Path(__file__)
            ),
            "image_preprocessing_sha256": sha256_file(
                ROOT / "src" / "image_preprocessing.py"
            ),
        }

        self.freeze_path = (
            ROOT
            / "artifacts"
            / "freezes"
            / "final_pipeline_v1.json"
        )

        self.freeze_sha256 = sha256_file(
            self.freeze_path
        )

    def validate_document(
        self,
        document_id,
        page_number=1,
    ):
        """Reject unauthorized documents before image access."""

        require(
            document_id in self.guard.test_ids,
            f"Not a held-out document: {document_id}",
        )

        require(
            type(page_number) is int
            and page_number == 1,
            "Only original PDF page 1 is permitted.",
        )

        require(
            sha256_file(self.freeze_path)
            == self.freeze_sha256,
            "Final freeze changed during inference.",
        )

        require(
            core.sha256_file(core.SPLIT_PATH)
            == self.context["provenance"]["split_sha256"],
            "Frozen dataset split changed.",
        )

        require(
            core.sha256_file(core.METADATA_PATH)
            == self.context["provenance"][
                "image_metadata_sha256"
            ],
            "Image metadata changed.",
        )

    def get_image(
        self,
        document_id,
        page_number=1,
    ):
        """Load an authorized test image using original checks."""

        self.validate_document(
            document_id,
            page_number,
        )

        # Original helpers use development_ids as an allowlist.
        # Supply a local, single-document authorization context.
        # Never mutate the original development context.
        authorized_context = {
            **self.context,
            "development_ids": frozenset(
                {document_id}
            ),
        }

        pages = core.get_pages(
            document_id,
            authorized_context,
        )

        require(
            page_number in pages,
            "Requested original page does not exist.",
        )

        return core.get_image(
            document_id,
            page_number,
            pages[page_number],
            authorized_context,
        )

    def recognize(
        self,
        document_id,
        page_number=1,
        source="control",
        force_refresh=False,
    ):
        """Recognize an authorized held-out invoice page."""

        started = time.perf_counter()

        self.validate_document(
            document_id,
            page_number,
        )

        configuration = configuration_for_source(
            source
        )

        _, image, image_hash = self.get_image(
            document_id,
            page_number,
        )

        try:

            width, height = image.size

            input_bytes = prepare_ocr_input(
                image,
                source,
            )

        finally:

            image.close()

        identity = build_cache_identity(
            document_id=document_id,
            page_number=page_number,
            image_sha256=image_hash,
            input_sha256=core.sha256_bytes(
                input_bytes
            ),
            split_sha256=self.context[
                "provenance"
            ]["split_sha256"],
            metadata_sha256=self.context[
                "provenance"
            ]["image_metadata_sha256"],
            environment=self.environment,
            configuration=configuration,
            implementation=self.implementation,
        )

        identity["dataset_split"] = "test"

        identity["ocr_source"] = source

        identity["final_freeze_sha256"] = (
            self.freeze_sha256
        )

        cache_key = fingerprint(identity)

        cache_path = (
            TEST_CACHE_DIR
            / source
            / document_id
            / f"page_{page_number:03d}"
            / f"{cache_key}.json"
        )

        require(
            cache_path.resolve().is_relative_to(
                TEST_CACHE_DIR.resolve()
            ),
            "Invalid held-out cache path.",
        )

        result = None

        if not self.cache_enabled:

            cache_status = (
                "disabled_unverified_traineddata"
            )

        elif force_refresh:

            cache_status = "refresh"

        else:

            result, cache_status = load_test_cache(
                cache_path,
                identity,
                document_id,
                page_number,
                width,
                height,
            )

        if result is None:

            original_configuration = (
                self.engine.configuration
            )

            try:

                self.engine.configuration = (
                    dict(configuration)
                )

                # Reuse original Tesseract execution
                # and OCR token parsing.
                result = self.engine.run_tesseract(
                    input_bytes,
                    document_id,
                    page_number,
                    width,
                    height,
                )

            finally:

                self.engine.configuration = (
                    original_configuration
                )

            # Assign the actual authorized partition.
            result = {
                **result,
                "dataset_split": "test",
            }

            validate_test_ocr_result(
                result,
                document_id,
                page_number,
                width,
                height,
            )

            if self.cache_enabled:

                if result["status"] != "no_valid_words":

                    write_cache(
                        cache_path,
                        identity,
                        result,
                    )

                elif cache_path.exists():

                    cache_path.unlink()

        validate_test_ocr_result(
            result,
            document_id,
            page_number,
            width,
            height,
        )

        return {
            **result,
            "image_sha256": image_hash,
            "cache_key": cache_key,
            "cache_status": cache_status,
            "cache_hit": cache_status == "hit",
            "cache_enabled": self.cache_enabled,
            "cache_path": (
                cache_path.relative_to(ROOT).as_posix()
                if self.cache_enabled
                and cache_path.is_file()
                else None
            ),
            "ocr_configuration": dict(
                configuration
            ),
            "ocr_source": source,
            "split_sha256": identity[
                "split_sha256"
            ],
            "final_freeze_sha256": (
                self.freeze_sha256
            ),
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }
