
"""Verify held-out OCR compatibility using development data only."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile

from pathlib import Path

import verify_ocr as core

from ocr_engine import (
    OCREngine,
    CONFIG,
    build_cache_identity,
    write_cache,
    fingerprint,
)

from enhanced_ocr import (
    EnhancedOCREngine,
    build_variants,
)

from held_out_ocr import (
    configuration_for_source,
    prepare_ocr_input,
    validate_test_ocr_result,
    load_test_cache,
)

from held_out_guard import (
    HeldOutGuard,
    sha256_file,
)

from freeze_final_pipeline import (
    load_development_candidate,
    reconcile_original_sources,
    verify_development_cache,
    verify_no_premature_test_access,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT
    / "reports"
    / "final_freeze"
    / "ocr_equivalence_v1.json"
)

DOCUMENT_IDS = (
    "fflb0108",
    "ffcy0002",
    "fklk0189",
    "qzmg0129",
)

SOURCES = (
    "control",
    "sparse_text",
)

IMPLEMENTATION_FILES = (
    "src/held_out_ocr.py",
    "src/held_out_enhanced_ocr.py",
    "src/held_out_guard.py",
    "src/verify_held_out_ocr.py",
)


def require(condition, message):

    if not condition:
        raise AssertionError(message)


def implementation_snapshot():

    return {
        name: sha256_file(ROOT / name)
        for name in IMPLEMENTATION_FILES
    }


def stable_ocr_content(result):
    """Compare OCR content without execution-time metadata."""

    required_keys = (
        "document_id",
        "page_number",
        "image_width",
        "image_height",
        "coordinate_space",
        "status",
        "words",
    )

    return {
        key: copy.deepcopy(result[key])
        for key in required_keys
    }


def recognize_with_adapter(
    engine,
    document_id,
    image,
    source,
):
    """Execute adapter preparation with the original OCR engine."""

    configuration = configuration_for_source(
        source
    )

    width, height = image.size

    input_bytes = prepare_ocr_input(
        image,
        source,
    )

    original_configuration = (
        engine.configuration
    )

    try:

        engine.configuration = dict(
            configuration
        )

        result = engine.run_tesseract(
            input_bytes,
            document_id,
            1,
            width,
            height,
        )

    finally:

        engine.configuration = (
            original_configuration
        )

    return result, input_bytes


def verify_cache_round_trip(
    temporary_root,
    engine,
    document_id,
    source,
    result,
    input_bytes,
    image_hash,
):
    """Exercise the real cache writer and adapter cache reader."""

    width = result["image_width"]

    height = result["image_height"]

    require(
        result["status"] in {
            "completed",
            "completed_with_warnings",
        },
        "Sample OCR result is not cacheable.",
    )

    identity = build_cache_identity(
        document_id=document_id,
        page_number=1,
        image_sha256=image_hash,
        input_sha256=hashlib.sha256(
            input_bytes
        ).hexdigest(),
        split_sha256=engine.context[
            "provenance"
        ]["split_sha256"],
        metadata_sha256=engine.context[
            "provenance"
        ]["image_metadata_sha256"],
        environment=engine.environment,
        configuration=configuration_for_source(
            source
        ),
        implementation=engine.implementation,
    )

    # Synthetic test-format record derived exclusively
    # from an authorized development document.
    #
    # This is not a real held-out prediction.
    identity["dataset_split"] = "test"

    identity["ocr_source"] = source

    identity["final_freeze_sha256"] = (
        "0" * 64
    )

    synthetic_result = copy.deepcopy(result)

    synthetic_result["dataset_split"] = "test"

    validate_test_ocr_result(
        synthetic_result,
        document_id,
        1,
        width,
        height,
    )

    cache_path = (
        temporary_root
        / source
        / document_id
        / f"{fingerprint(identity)}.json"
    )

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Check 1: Missing cache.
    cached, status = load_test_cache(
        cache_path,
        identity,
        document_id,
        1,
        width,
        height,
    )

    require(
        cached is None and status == "miss",
        "Missing cache was not recognized.",
    )

    # Check 2: Valid cache write and read.
    write_cache(
        cache_path,
        identity,
        synthetic_result,
    )

    cached, status = load_test_cache(
        cache_path,
        identity,
        document_id,
        1,
        width,
        height,
    )

    require(
        status == "hit",
        "Valid cache did not produce a hit.",
    )

    require(
        cached == synthetic_result,
        "Cache round-trip changed OCR content.",
    )

    # Check 3: Wrong cache identity.
    wrong_identity = copy.deepcopy(identity)

    wrong_identity["ocr_source"] = (
        "invalid_source"
    )

    cached, status = load_test_cache(
        cache_path,
        wrong_identity,
        document_id,
        1,
        width,
        height,
    )

    require(
        cached is None and status == "invalid",
        "Incorrect cache identity was accepted.",
    )

    # Check 4: Corrupted result checksum.
    record = json.loads(
        cache_path.read_text(
            encoding="utf-8"
        )
    )

    record["result_sha256"] = "0" * 64

    cache_path.write_text(
        json.dumps(record),
        encoding="utf-8",
    )

    cached, status = load_test_cache(
        cache_path,
        identity,
        document_id,
        1,
        width,
        height,
    )

    require(
        cached is None and status == "invalid",
        "Corrupted cache checksum was accepted.",
    )

    # Check 5: Malformed cache JSON.
    cache_path.write_text(
        "{invalid-json",
        encoding="utf-8",
    )

    cached, status = load_test_cache(
        cache_path,
        identity,
        document_id,
        1,
        width,
        height,
    )

    require(
        cached is None and status == "invalid",
        "Malformed cache JSON was accepted.",
    )

    return {
        "cache_miss_passed": True,
        "cache_round_trip_passed": True,
        "wrong_identity_rejected": True,
        "checksum_corruption_rejected": True,
        "malformed_json_rejected": True,
        "checks_passed": 5,
    }


def verify_document(
    document_id,
    engine,
    enhanced_engine,
    temporary_root,
):

    engine.validate_document(
        document_id,
        1,
    )

    # Read existing development control OCR.
    control_reference = engine.recognize(
        document_id,
        page_number=1,
        force_refresh=False,
    )

    require(
        control_reference.get("cache_hit") is True,
        "Expected existing development cache hit.",
    )

    variants = {
        variant.name: variant
        for variant in build_variants(
            CONFIG["psm"]
        )
    }

    # Execute the original sparse-text branch.
    sparse_record = (
        enhanced_engine.recognize_variant(
            document_id,
            variants["sparse_text"],
        )
    )

    sparse_reference = sparse_record["result"]

    references = {
        "control": control_reference,
        "sparse_text": sparse_reference,
    }

    pages = core.get_pages(
        document_id,
        engine.context,
    )

    _, image, image_hash = core.get_image(
        document_id,
        1,
        pages[1],
        engine.context,
    )

    source_reports = {}

    try:

        for source in SOURCES:

            reference = references[source]

            actual, input_bytes = (
                recognize_with_adapter(
                    engine,
                    document_id,
                    image,
                    source,
                )
            )

            require(
                stable_ocr_content(actual)
                == stable_ocr_content(reference),
                (
                    "OCR output differs: "
                    f"{document_id}/{source}"
                ),
            )

            cache_report = (
                verify_cache_round_trip(
                    temporary_root,
                    engine,
                    document_id,
                    source,
                    actual,
                    input_bytes,
                    image_hash,
                )
            )

            source_reports[source] = {
                "ocr_equivalent": True,
                "word_count": len(
                    actual["words"]
                ),
                "configuration": (
                    configuration_for_source(
                        source
                    )
                ),
                "input_sha256": (
                    hashlib.sha256(
                        input_bytes
                    ).hexdigest()
                ),
                "cache_verification": (
                    cache_report
                ),
            }

            print(
                f"PASS: {document_id} | "
                f"{source} | "
                f"{len(actual['words'])} words | "
                "5 cache checks"
            )

    finally:

        image.close()

    return {
        "document_id": document_id,
        "dataset_split": "development",
        "sources": source_reports,
    }


def main():

    print("OCR EXECUTION AND CACHE EQUIVALENCE")
    print("=" * 65)

    verify_no_premature_test_access()

    require(
        not OUTPUT_PATH.exists(),
        "Verification report already exists.",
    )

    guard = HeldOutGuard()

    require(
        set(DOCUMENT_IDS).issubset(
            guard.development_ids
        ),
        "Verification contains non-development documents.",
    )

    candidate = load_development_candidate()

    before_sources, before_changes = (
        reconcile_original_sources(candidate)
    )

    before_cache = verify_development_cache(
        candidate
    )

    before_implementation = (
        implementation_snapshot()
    )

    engine = OCREngine()

    enhanced_engine = EnhancedOCREngine()

    require(
        engine.cache_enabled,
        "OCR cache is disabled in this environment.",
    )

    reports = []

    # All synthetic cache files are automatically
    # removed when this context exits.
    with tempfile.TemporaryDirectory(
        prefix="cmul8_ocr_verification_"
    ) as temporary_directory:

        temporary_root = Path(
            temporary_directory
        )

        for document_id in DOCUMENT_IDS:

            report = verify_document(
                document_id,
                engine,
                enhanced_engine,
                temporary_root,
            )

            reports.append(report)

    after_sources, after_changes = (
        reconcile_original_sources(candidate)
    )

    after_cache = verify_development_cache(
        candidate
    )

    after_implementation = (
        implementation_snapshot()
    )

    require(
        before_sources == after_sources,
        "Original source files changed.",
    )

    require(
        before_changes == after_changes,
        "Dependency reconciliation changed.",
    )

    require(
        before_cache == after_cache,
        "Development cache changed.",
    )

    require(
        before_implementation
        == after_implementation,
        "Adapter implementation changed.",
    )

    verify_no_premature_test_access()

    ocr_checks = sum(
        len(item["sources"])
        for item in reports
    )

    cache_checks = sum(
        source["cache_verification"][
            "checks_passed"
        ]
        for item in reports
        for source in item["sources"].values()
    )

    require(
        ocr_checks == 8,
        "Incomplete OCR equivalence verification.",
    )

    require(
        cache_checks == 40,
        "Incomplete cache verification.",
    )

    summary = {
        "report_id": "ocr_equivalence_v1",
        "dataset_split": "development",
        "document_count": len(reports),
        "ocr_source_count": 2,
        "ocr_equivalence_checks": ocr_checks,
        "cache_checks_passed": cache_checks,
        "ocr_adapter_equivalence_passed": True,
        "cache_round_trip_passed": True,
        "development_cache_unchanged": True,
        "original_extraction_unchanged": True,
        "temporary_cache_removed": True,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
        "test_annotations_accessed": False,
        "implementation_sha256": (
            after_implementation
        ),
        "documents": reports,
        "limitations": [
            "Four development documents were used.",
            "Cache records use synthetic test-format identities.",
            "No real held-out OCR was executed.",
            "Full adapter authorization and batch orchestration "
            "require separate integration tests.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
    ) as output:

        json.dump(
            summary,
            output,
            indent=2,
            allow_nan=False,
        )

    print("\nOCR VERIFICATION SUMMARY")
    print("=" * 65)

    print(
        "Development documents:",
        len(reports),
    )

    print(
        "OCR output equivalence:",
        f"{ocr_checks}/8",
    )

    print(
        "Cache verification:",
        f"{cache_checks}/40",
    )

    print("Development cache unchanged: True")
    print("Original extraction unchanged: True")
    print("Temporary cache removed: True")
    print("Held-out test accessed: False")
    print("Test annotations accessed: False")

    print("Output:", OUTPUT_PATH)

    print("\nOCR VERIFICATION: PASSED")


if __name__ == "__main__":

    main()
