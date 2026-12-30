
"""Build consolidated verification evidence before final pipeline freeze."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

from held_out_guard import (
    HeldOutGuard,
    sha256_file,
    verify_fingerprints,
)

from freeze_final_pipeline import (
    ROOT,
    HELD_OUT_IMPLEMENTATION_FILES,
    REQUIRED_TEST_FILES,
    REQUIRED_VERIFICATION_FLAGS,
    load_development_candidate,
    reconcile_original_sources,
    verify_development_cache,
    verify_no_premature_test_access,
)


VERSION = "1.0"

REPORT_ID = "verification_v1"

REPORT_ROOT = ROOT / "reports" / "final_freeze"

OUTPUT_PATH = REPORT_ROOT / f"{REPORT_ID}.json"

FINAL_FREEZE_PATH = (
    ROOT
    / "artifacts"
    / "freezes"
    / "final_pipeline_v1.json"
)

SAMPLE_IDS = {
    "fflb0108",
    "ffcy0002",
    "fklk0189",
    "qzmg0129",
}

EXPECTED_DEVELOPMENT_COUNT = 200

EXPECTED_TEST_COUNT = 150

EXPECTED_REGRESSION_TESTS = 628

EXPECTED_DEDICATED_TESTS = 100

EXPECTED_INTEGRATION_TESTS = 16

EXPECTED_SUBTESTS = 21

EXPECTED_EXTRACTION_COUNTS = {
    "baseline_candidate_count": 532,
    "baseline_field_count": 436,
    "spatial_candidate_count": 1205,
    "improved_field_count": 578,
}

EXTRACTION_FLAGS = (
    "baseline_equivalence_passed",
    "spatial_candidate_equivalence_passed",
    "improved_equivalence_passed",
    "development_cache_unchanged",
    "original_extraction_unchanged",
)

DOCUMENT_FLAGS = (
    "baseline_equivalent",
    "spatial_equivalent",
    "improved_equivalent",
    "ocr_inputs_unchanged",
)

ISOLATION_FLAGS = (
    "ground_truth_used",
    "held_out_test_accessed",
    "test_annotations_accessed",
)

EQUIVALENCE_IMPLEMENTATION_FILES = {
    "src/held_out_baseline.py",
    "src/held_out_enhanced_ocr.py",
    "src/held_out_guard.py",
    "src/held_out_improved.py",
    "src/held_out_ocr.py",
    "src/held_out_spatial.py",
}

OCR_IMPLEMENTATION_FILES = {
    "src/held_out_ocr.py",
    "src/held_out_enhanced_ocr.py",
    "src/held_out_guard.py",
    "src/verify_held_out_ocr.py",
}

EVIDENCE_FILES = (
    "equivalence_sample_v1.json",
    "equivalence_full_v1.json",
    "ocr_equivalence_v1.json",
)

EXPECTED_EVIDENCE_HASHES = {
    "equivalence_sample_v1.json": (
        "7af2aae2fa16d8adbbfa49da761a0dd88"
        "d4394da92e4acf3941ca0f586bac047"
    ),
    "equivalence_full_v1.json": (
        "2143dcd29d72407c55ecb1db10f81f562"
        "d7406136fa3d74ecc52a0657b1e4713"
    ),
    "ocr_equivalence_v1.json": (
        "723a2912fe0efa020d19700210850a228"
        "c1119aee205d3faddfe363cdd70a306"
    ),
}


def require(condition, message):
    """Fail immediately when verification is incomplete."""

    if not condition:
        raise RuntimeError(message)


def timestamp():

    return datetime.now(timezone.utc).isoformat()


def read_json(path):

    require(
        path.is_file(),
        f"Required evidence missing: {path}",
    )

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    require(
        isinstance(data, dict),
        f"Expected JSON object: {path}",
    )

    return data


def fingerprint_files(paths):

    fingerprints = {}

    for relative_path in paths:

        path = ROOT / relative_path

        require(
            path.is_file(),
            f"Required file missing: {relative_path}",
        )

        require(
            path.stat().st_size > 0,
            f"Required file is empty: {relative_path}",
        )

        fingerprints[relative_path] = sha256_file(
            path
        )

    return fingerprints


def implementation_snapshot():

    paths = (
        *HELD_OUT_IMPLEMENTATION_FILES,
        *REQUIRED_TEST_FILES,
    )

    require(
        len(HELD_OUT_IMPLEMENTATION_FILES) == 11,
        "Unexpected implementation inventory.",
    )

    require(
        len(REQUIRED_TEST_FILES) == 3,
        "Unexpected test inventory.",
    )

    require(
        len(set(paths)) == 14,
        "Duplicate implementation inventory entries.",
    )

    return fingerprint_files(paths)


def evidence_snapshot():

    return fingerprint_files(
        [
            f"reports/final_freeze/{name}"
            for name in EVIDENCE_FILES
        ]
    )


def verify_evidence_hashes():

    for name, expected in (
        EXPECTED_EVIDENCE_HASHES.items()
    ):

        actual = sha256_file(
            REPORT_ROOT / name
        )

        require(
            actual == expected,
            f"Previously verified evidence changed: {name}",
        )


def verify_isolation(report):

    require(
        report.get("dataset_split") == "development",
        "Evidence does not belong to development data.",
    )

    for flag in ISOLATION_FLAGS:

        require(
            report.get(flag) is False,
            f"Invalid isolation flag: {flag}",
        )


def verify_report_fingerprints(
    report,
    expected_files,
):

    fingerprints = report.get(
        "implementation_sha256"
    )

    require(
        isinstance(fingerprints, dict),
        "Missing implementation fingerprints.",
    )

    require(
        set(fingerprints) == expected_files,
        "Unexpected evidence fingerprint inventory.",
    )

    verify_fingerprints(
        fingerprints,
        ROOT,
    )

    return len(fingerprints)


def verify_document_coverage(
    documents,
    expected_ids,
):

    require(
        isinstance(documents, list),
        "Expected document evidence list.",
    )

    require(
        len(documents) == len(expected_ids),
        "Incorrect document evidence count.",
    )

    document_ids = [
        item["document_id"]
        for item in documents
    ]

    require(
        len(document_ids) == len(set(document_ids)),
        "Duplicate document evidence.",
    )

    require(
        set(document_ids) == set(expected_ids),
        "Incorrect document coverage.",
    )

    for document in documents:

        require(
            document.get("dataset_split")
            == "development",
            "Non-development document in evidence.",
        )


def verify_extraction_report(
    filename,
    expected_ids,
    all_development,
):

    report = read_json(
        REPORT_ROOT / filename
    )

    require(
        report.get("report_id")
        == Path(filename).stem,
        f"Incorrect report identity: {filename}",
    )

    verify_isolation(report)

    require(
        report.get("all_development")
        is all_development,
        f"Incorrect verification scope: {filename}",
    )

    require(
        report.get("document_count")
        == len(expected_ids),
        f"Incorrect report document count: {filename}",
    )

    for flag in EXTRACTION_FLAGS:

        require(
            report.get(flag) is True,
            f"Failed extraction verification: {flag}",
        )

    fingerprint_count = (
        verify_report_fingerprints(
            report,
            EQUIVALENCE_IMPLEMENTATION_FILES,
        )
    )

    documents = report["documents"]

    verify_document_coverage(
        documents,
        expected_ids,
    )

    totals = {
        key: 0
        for key in EXPECTED_EXTRACTION_COUNTS
    }

    for document in documents:

        for flag in DOCUMENT_FLAGS:

            require(
                document.get(flag) is True,
                (
                    f"Failed document verification: "
                    f"{document['document_id']}/{flag}"
                ),
            )

        for key in totals:

            value = document.get(key)

            require(
                type(value) is int and value >= 0,
                f"Invalid extraction count: {key}",
            )

            totals[key] += value

    if all_development:

        require(
            totals == EXPECTED_EXTRACTION_COUNTS,
            "Full development extraction counts changed.",
        )

    print(
        f"PASS: {filename} | "
        f"{len(documents)} documents | "
        f"{fingerprint_count} fingerprints"
    )

    return {
        "report_id": report["report_id"],
        "document_count": len(documents),
        "all_development": all_development,
        "fingerprints_verified": fingerprint_count,
        "baseline_equivalence_passed": (
            report["baseline_equivalence_passed"]
        ),
        "spatial_candidate_equivalence_passed": (
            report["spatial_candidate_equivalence_passed"]
        ),
        "improved_equivalence_passed": (
            report["improved_equivalence_passed"]
        ),
        "extraction_counts": totals,
        "documents": documents,
    }


def verify_ocr_report():

    filename = "ocr_equivalence_v1.json"

    report = read_json(
        REPORT_ROOT / filename
    )

    require(
        report.get("report_id")
        == "ocr_equivalence_v1",
        "Incorrect OCR report identity.",
    )

    verify_isolation(report)

    required_flags = (
        "ocr_adapter_equivalence_passed",
        "cache_round_trip_passed",
        "development_cache_unchanged",
        "original_extraction_unchanged",
        "temporary_cache_removed",
    )

    for flag in required_flags:

        require(
            report.get(flag) is True,
            f"Failed OCR verification: {flag}",
        )

    fingerprint_count = (
        verify_report_fingerprints(
            report,
            OCR_IMPLEMENTATION_FILES,
        )
    )

    require(
        report.get("document_count") == 4,
        "Incorrect OCR document count.",
    )

    require(
        report.get("ocr_source_count") == 2,
        "Incorrect OCR source count.",
    )

    documents = report["documents"]

    verify_document_coverage(
        documents,
        SAMPLE_IDS,
    )

    cache_flags = (
        "cache_miss_passed",
        "cache_round_trip_passed",
        "wrong_identity_rejected",
        "checksum_corruption_rejected",
        "malformed_json_rejected",
    )

    ocr_checks = 0

    cache_checks = 0

    word_counts = {
        "control": 0,
        "sparse_text": 0,
    }

    for document in documents:

        sources = document["sources"]

        require(
            set(sources) == {
                "control",
                "sparse_text",
            },
            "Incorrect OCR source coverage.",
        )

        for source, evidence in sources.items():

            require(
                evidence.get("ocr_equivalent")
                is True,
                "OCR content equivalence failed.",
            )

            word_count = evidence.get(
                "word_count"
            )

            require(
                type(word_count) is int
                and word_count >= 0,
                "Invalid OCR word count.",
            )

            word_counts[source] += word_count

            cache = evidence[
                "cache_verification"
            ]

            for flag in cache_flags:

                require(
                    cache.get(flag) is True,
                    f"Cache verification failed: {flag}",
                )

            require(
                cache.get("checks_passed") == 5,
                "Incorrect cache verification count.",
            )

            ocr_checks += 1

            cache_checks += len(cache_flags)

    require(
        ocr_checks == 8,
        "Incomplete OCR equivalence evidence.",
    )

    require(
        cache_checks == 40,
        "Incomplete cache verification evidence.",
    )

    require(
        report["ocr_equivalence_checks"]
        == ocr_checks,
        "OCR verification count mismatch.",
    )

    require(
        report["cache_checks_passed"]
        == cache_checks,
        "Cache verification count mismatch.",
    )

    require(
        word_counts == {
            "control": 632,
            "sparse_text": 668,
        },
        "Previously verified OCR word counts changed.",
    )

    print(
        "PASS: Actual OCR equivalence: "
        f"{ocr_checks}/8"
    )

    print(
        "PASS: Cache verification: "
        f"{cache_checks}/40"
    )

    return {
        "report_id": report["report_id"],
        "document_count": len(documents),
        "ocr_equivalence_checks": ocr_checks,
        "cache_checks_passed": cache_checks,
        "word_counts": word_counts,
        "fingerprints_verified": fingerprint_count,
        "ocr_adapter_equivalence_passed": True,
        "limitations": report["limitations"],
    }


def run_pytest(
    label,
    paths,
    expected_passed,
    expected_subtests=0,
):
    """Execute pytest and verify its actual result."""

    command = [
        sys.executable,
        "-m",
        "pytest",
        *paths,
        "-q",
        "--color=no",
    ]

    print("\n" + "=" * 65)

    print(f"RUNNING: {label}")

    started = time.perf_counter()

    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        check=False,
    )

    elapsed = time.perf_counter() - started

    output = (
        completed.stdout
        + "\n"
        + completed.stderr
    ).strip()

    print(output)

    require(
        completed.returncode == 0,
        (
            f"{label} failed with exit code "
            f"{completed.returncode}"
        ),
    )

    passed_matches = re.findall(
        r"(?<!\d)(\d+)\s+passed\b",
        output,
    )

    require(
        bool(passed_matches),
        f"Could not determine test count: {label}",
    )

    passed = int(passed_matches[-1])

    subtest_matches = re.findall(
        r"(\d+)\s+subtests?\s+passed\b",
        output,
    )

    subtests = (
        int(subtest_matches[-1])
        if subtest_matches
        else 0
    )

    unexpected_results = re.findall(
        (
            r"(\d+)\s+"
            r"(failed|errors?|skipped|"
            r"xfailed|xpassed|deselected)\b"
        ),
        output,
    )

    require(
        not any(
            int(count) > 0
            for count, _ in unexpected_results
        ),
        f"Unexpected test outcomes: {label}",
    )

    require(
        passed == expected_passed,
        (
            f"{label}: expected {expected_passed} "
            f"passing tests, received {passed}"
        ),
    )

    require(
        subtests == expected_subtests,
        (
            f"{label}: expected {expected_subtests} "
            f"passing subtests, received {subtests}"
        ),
    )

    print(f"PASS: {label}")

    return {
        "label": label,
        "command": command[1:],
        "exit_code": completed.returncode,
        "tests_passed": passed,
        "tests_failed": 0,
        "subtests_passed": subtests,
        "elapsed_seconds": round(elapsed, 6),
        "passed": True,
        "output": output,
    }


def verify_prefreeze_block():

    command = [
        sys.executable,
        "src/run_held_out.py",
        "--run-id",
        "prefreeze_verification_check",
        "--all-test",
    ]

    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )

    output = (
        completed.stdout
        + "\n"
        + completed.stderr
    ).strip()

    require(
        completed.returncode == 2,
        "Pre-freeze execution was not correctly blocked.",
    )

    require(
        "HELD-OUT ACCESS BLOCKED" in output,
        "Expected authorization error was not reported.",
    )

    require(
        "final_pipeline_v1.json" in output,
        "Execution was blocked for an unexpected reason.",
    )

    verify_no_premature_test_access()

    print("\nPASS: Actual pre-freeze runner blocked")

    return {
        "passed": True,
        "exit_code": completed.returncode,
        "output": output,
    }


def write_report(report):

    require(
        not OUTPUT_PATH.exists(),
        "Consolidated verification report already exists.",
    )

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=REPORT_ROOT,
            prefix=".verification_",
            suffix=".tmp",
            delete=False,
        ) as output:

            temporary_path = Path(output.name)

            json.dump(
                report,
                output,
                indent=2,
                allow_nan=False,
            )

            output.write("\n")

            output.flush()

            os.fsync(output.fileno())

        # Publish without overwriting existing evidence.
        os.link(
            temporary_path,
            OUTPUT_PATH,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()


def main():

    started = time.perf_counter()

    print("CONSOLIDATED PRE-FREEZE VERIFICATION")

    print("=" * 65)

    require(
        not FINAL_FREEZE_PATH.exists(),
        "Final freeze already exists.",
    )

    require(
        not OUTPUT_PATH.exists(),
        "Verification report already exists.",
    )

    verify_no_premature_test_access()

    guard = HeldOutGuard()

    require(
        len(guard.development_ids)
        == EXPECTED_DEVELOPMENT_COUNT,
        "Incorrect development partition size.",
    )

    require(
        len(guard.test_ids)
        == EXPECTED_TEST_COUNT,
        "Incorrect held-out partition size.",
    )

    require(
        not (
            guard.development_ids
            & guard.test_ids
        ),
        "Dataset partitions overlap.",
    )

    require(
        SAMPLE_IDS.issubset(
            guard.development_ids
        ),
        "OCR sample is outside development data.",
    )

    candidate = load_development_candidate()

    before_sources, before_changes = (
        reconcile_original_sources(candidate)
    )

    before_cache = verify_development_cache(
        candidate
    )

    require(
        len(before_sources) == 56,
        "Incorrect original source inventory.",
    )

    require(
        len(before_changes) == 2,
        "Incorrect dependency change inventory.",
    )

    require(
        len(before_cache) == 200,
        "Incorrect development cache inventory.",
    )

    before_implementation = (
        implementation_snapshot()
    )

    before_evidence = evidence_snapshot()

    verify_evidence_hashes()

    print("PASS: Original source integrity")

    print("PASS: Development cache integrity")

    print("PASS: Implementation inventory")

    print("PASS: Verification evidence hashes")

    sample = verify_extraction_report(
        "equivalence_sample_v1.json",
        SAMPLE_IDS,
        False,
    )

    full = verify_extraction_report(
        "equivalence_full_v1.json",
        guard.development_ids,
        True,
    )

    full_documents = {
        item["document_id"]: item
        for item in full["documents"]
    }

    for item in sample["documents"]:

        require(
            item == full_documents[
                item["document_id"]
            ],
            "Sample and full extraction evidence differ.",
        )

    print("PASS: Sample/full evidence consistency")

    ocr = verify_ocr_report()

    integration = run_pytest(
        "Synthetic batch integration",
        [
            "tests/test_held_out_batch_integration.py",
        ],
        EXPECTED_INTEGRATION_TESTS,
    )

    dedicated = run_pytest(
        "Dedicated held-out safeguards",
        list(REQUIRED_TEST_FILES),
        EXPECTED_DEDICATED_TESTS,
    )

    regression = run_pytest(
        "Complete regression suite",
        ["tests"],
        EXPECTED_REGRESSION_TESTS,
        EXPECTED_SUBTESTS,
    )

    prefreeze = verify_prefreeze_block()

    after_sources, after_changes = (
        reconcile_original_sources(candidate)
    )

    after_cache = verify_development_cache(
        candidate
    )

    after_implementation = (
        implementation_snapshot()
    )

    after_evidence = evidence_snapshot()

    require(
        before_sources == after_sources,
        "Original sources changed during verification.",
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
        "Implementation changed during verification.",
    )

    require(
        before_evidence == after_evidence,
        "Verification evidence changed.",
    )

    verify_no_premature_test_access()

    require(
        not FINAL_FREEZE_PATH.exists(),
        "Unexpected final freeze created.",
    )

    # Remove bulky document records from the
    # consolidated summaries. Original evidence
    # remains preserved and fingerprinted.
    sample_summary = {
        key: value
        for key, value in sample.items()
        if key != "documents"
    }

    full_summary = {
        key: value
        for key, value in full.items()
        if key != "documents"
    }

    report = {
        "schema_version": VERSION,
        "report_id": REPORT_ID,
        "created_at_utc": timestamp(),
        "verification_type": "pre_final_freeze",
        "dataset_split": "development",
        "development_document_count": (
            len(guard.development_ids)
        ),
        "held_out_document_count": (
            len(guard.test_ids)
        ),

        "baseline_equivalence_passed": (
            full["baseline_equivalence_passed"]
            and sample["baseline_equivalence_passed"]
        ),

        "spatial_candidate_equivalence_passed": (
            full["spatial_candidate_equivalence_passed"]
            and sample["spatial_candidate_equivalence_passed"]
        ),

        "improved_equivalence_passed": (
            full["improved_equivalence_passed"]
            and sample["improved_equivalence_passed"]
        ),

        "ocr_adapter_equivalence_passed": (
            ocr["ocr_adapter_equivalence_passed"]
        ),

        "held_out_guard_tests_passed": (
            dedicated["passed"]
        ),

        "synthetic_batch_integration_passed": (
            integration["passed"]
        ),

        "full_regression_suite_passed": (
            regression["passed"]
        ),

        "development_cache_unchanged": (
            before_cache == after_cache
        ),

        "original_extraction_unchanged": (
            before_sources == after_sources
        ),

        "implementation_unchanged": (
            before_implementation
            == after_implementation
        ),

        "verification_evidence_unchanged": (
            before_evidence == after_evidence
        ),

        "prefreeze_execution_blocked": (
            prefreeze["passed"]
        ),

        "tests_passed": (
            regression["tests_passed"]
        ),

        "tests_failed": (
            regression["tests_failed"]
        ),

        "subtests_passed": (
            regression["subtests_passed"]
        ),

        "dedicated_tests_passed": (
            dedicated["tests_passed"]
        ),

        "integration_tests_passed": (
            integration["tests_passed"]
        ),

        "original_source_fingerprint_count": (
            len(after_sources)
        ),

        "approved_dependency_change_count": (
            len(after_changes)
        ),

        "development_cache_fingerprint_count": (
            len(after_cache)
        ),

        "implementation_fingerprint_count": (
            len(after_implementation)
        ),

        "implementation_sha256": (
            after_implementation
        ),

        "evidence_sha256": after_evidence,

        "extraction_equivalence": {
            "sample": sample_summary,
            "full": full_summary,
        },

        "ocr_verification": ocr,

        "test_execution": {
            "integration": integration,
            "dedicated": dedicated,
            "regression": regression,
        },

        "prefreeze_execution": prefreeze,

        "ground_truth_used": False,

        "held_out_test_accessed": False,

        "test_annotations_accessed": False,

        "final_freeze_created": False,

        "limitations": [
            "Extraction equivalence was verified "
            "using development documents only.",

            "Fresh OCR execution equivalence was "
            "verified on four development documents.",

            "Synthetic integration tests mock OCR, "
            "extraction, authorization and "
            "dataset-aware validation.",

            "Synthetic integration does not establish "
            "real held-out extraction accuracy.",

            "Filesystem fingerprints provide local "
            "integrity checks, not adversarial security.",

            "Held-out evaluation remains pending.",
        ],

        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }

    for flag in REQUIRED_VERIFICATION_FLAGS:

        require(
            report.get(flag) is True,
            f"Required verification flag failed: {flag}",
        )

    report["verification_passed"] = True

    write_report(report)

    print("\n" + "=" * 65)

    print("FINAL VERIFICATION SUMMARY")

    print("=" * 65)

    print("Development documents:", len(
        guard.development_ids
    ))

    print("Full extraction equivalence: 200/200")

    print("Sample extraction equivalence: 4/4")

    print("Actual OCR equivalence: 8/8")

    print("Cache verification: 40/40")

    print(
        "Dedicated tests:",
        dedicated["tests_passed"],
    )

    print(
        "Integration tests:",
        integration["tests_passed"],
    )

    print(
        "Full regression tests:",
        regression["tests_passed"],
    )

    print(
        "Additional subtests:",
        regression["subtests_passed"],
    )

    print(
        "Failed tests:",
        regression["tests_failed"],
    )

    print(
        "Implementation fingerprints:",
        len(after_implementation),
    )

    print(
        "Original source fingerprints:",
        len(after_sources),
    )

    print(
        "Development cache fingerprints:",
        len(after_cache),
    )

    print("Pre-freeze execution blocked: True")

    print("Held-out test accessed: False")

    print("Final freeze created: False")

    print("Report:", OUTPUT_PATH)

    print("Report SHA256:", sha256_file(
        OUTPUT_PATH
    ))

    print("\nCONSOLIDATED VERIFICATION: PASSED")


if __name__ == "__main__":

    main()
