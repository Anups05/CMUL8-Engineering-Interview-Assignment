
"""Create the final extraction freeze before held-out inference."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile

from datetime import datetime, timezone
from pathlib import Path

from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
    require,
    sha256_file,
    read_json,
    verify_fingerprints,
    EXPECTED_FIELD_POLICY,
    EXPECTED_OCR_MODE,
    EXPECTED_SPLIT_SHA256,
)


ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

FREEZE_ID = "final_pipeline_v1"

DEVELOPMENT_FREEZE = (
    ROOT
    / "artifacts"
    / "freezes"
    / "development_candidate_v1.json"
)

FINAL_FREEZE = (
    ROOT
    / "artifacts"
    / "freezes"
    / f"{FREEZE_ID}.json"
)

VERIFICATION_REPORT = (
    ROOT
    / "reports"
    / "final_freeze"
    / "verification_v1.json"
)

EXPECTED_DEVELOPMENT_COUNT = 200

EXPECTED_TEST_COUNT = 150

EXPECTED_HUMAN_REVIEW_COUNT = 20


HELD_OUT_IMPLEMENTATION_FILES = (
    "src/held_out_guard.py",
    "src/held_out_ocr.py",
    "src/held_out_baseline.py",
    "src/held_out_enhanced_ocr.py",
    "src/held_out_spatial.py",
    "src/held_out_improved.py",
    "src/run_held_out.py",
    "src/freeze_final_pipeline.py",
    "src/verify_held_out_equivalence.py",
    "src/verify_held_out_ocr.py",
    "src/build_verification_report.py",
)

REQUIRED_TEST_FILES = (
    "tests/test_held_out_guard.py",
    "tests/test_held_out_inference.py",
    "tests/test_held_out_batch_integration.py",
)

EXPECTED_DEPENDENCY_CHANGES = {
    "pyproject.toml": (
        "cf8452fa6be3ce763d31c60a25f70e0794"
        "fffee22ab355527e90ba661d1a7468"
    ),
    "uv.lock": (
        "a64f8d9ddd7d695a738e5f4a9adb0404"
        "b2a88555a455f9d31bd80d26e73734bb"
    ),
}

HUMAN_REVIEW_FILES = (
    "artifacts/label_studio/imports/"
    "review_manifest_v1.json",

    "artifacts/label_studio/exports/"
    "human_review_export_v1.json",

    "artifacts/label_studio/reviewed/"
    "human_review_dev_v1/predictions.json",

    "artifacts/label_studio/reviewed/"
    "human_review_dev_v1/provenance.json",

    "artifacts/label_studio/reviewed/"
    "human_review_dev_v1/summary.json",

    "reports/human_review/subset_evaluation_v1/"
    "evaluation_manifest.json",

    "reports/human_review/subset_evaluation_v1/"
    "baseline_summary.json",

    "reports/human_review/subset_evaluation_v1/"
    "improved_summary.json",

    "reports/human_review/subset_evaluation_v1/"
    "human_reviewed_summary.json",

    "reports/human_review/human_review_comparison_v1/"
    "comparison.json",
)

REQUIRED_VERIFICATION_FLAGS = (
    "baseline_equivalence_passed",
    "spatial_candidate_equivalence_passed",
    "improved_equivalence_passed",
    "ocr_adapter_equivalence_passed",
    "held_out_guard_tests_passed",
    "synthetic_batch_integration_passed",
    "full_regression_suite_passed",
    "development_cache_unchanged",
    "original_extraction_unchanged",
)


def timestamp():
    """Return an offset-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def relative_name(path):
    """Return a project-relative POSIX path."""

    return path.relative_to(ROOT).as_posix()


def fingerprint_file(relative_path):
    """Fingerprint a required nonempty project file."""

    path = ROOT / relative_path

    require(
        path.resolve().is_relative_to(
            ROOT.resolve()
        ),
        f"Path outside project: {relative_path}",
    )

    require(
        path.is_file(),
        f"Required file missing: {relative_path}",
    )

    require(
        path.stat().st_size > 0,
        f"Required file is empty: {relative_path}",
    )

    return sha256_file(path)


def fingerprint_files(relative_paths):
    """Fingerprint a collection of project files."""

    return {
        name: fingerprint_file(name)
        for name in sorted(set(relative_paths))
    }


def verify_no_premature_test_access():
    """Reject unexpected held-out inference artifacts."""

    prohibited = (
        ROOT / "artifacts" / "ocr_cache" / "test",

        ROOT / "artifacts" / "predictions" / "held_out",

        ROOT / "artifacts" / "predictions"
        / "baseline" / "test",

        ROOT / "artifacts" / "predictions"
        / "improved" / "test",

        ROOT / "reports" / "evaluation" / "test",
    )

    for path in prohibited:

        require(
            not path.exists(),
            "Unexpected pre-freeze test artifact: "
            f"{relative_name(path)}",
        )


def load_development_candidate():
    """Validate the selected development candidate."""

    candidate = read_json(
        DEVELOPMENT_FREEZE
    )

    require(
        candidate.get("freeze_id")
        == "development_candidate_v1",
        "Incorrect development freeze identity.",
    )

    require(
        candidate.get("freeze_type")
        == "development_candidate",
        "Incorrect development freeze type.",
    )

    require(
        candidate.get("freeze_validation_passed")
        is True,
        "Development freeze was not validated.",
    )

    require(
        candidate.get("final_test_freeze")
        is False,
        "Unexpected final freeze status.",
    )

    require(
        candidate.get("held_out_test_accessed")
        is False,
        "Development candidate reports test access.",
    )

    require(
        candidate.get("dataset_split_sha256")
        == EXPECTED_SPLIT_SHA256,
        "Development split fingerprint mismatch.",
    )

    require(
        candidate.get("candidate_name")
        == "integrated_field_policy",
        "Unexpected selected extraction candidate.",
    )

    require(
        candidate.get("selected_ocr_mode")
        == EXPECTED_OCR_MODE,
        "Unexpected selected OCR mode.",
    )

    require(
        candidate.get("field_policy")
        == EXPECTED_FIELD_POLICY,
        "Unexpected selected field policy.",
    )

    require(
        candidate.get("development_document_count")
        == EXPECTED_DEVELOPMENT_COUNT,
        "Incorrect development document count.",
    )

    require(
        candidate.get("held_out_document_count")
        == EXPECTED_TEST_COUNT,
        "Incorrect held-out document count.",
    )

    require(
        candidate.get("prediction_run_id")
        == "field_policy_integrated_dev_v1",
        "Unexpected development prediction run.",
    )

    require(
        candidate.get("evaluation_run_id")
        == "field_policy_integrated_eval_v1",
        "Unexpected development evaluation run.",
    )

    return candidate


def reconcile_original_sources(candidate):
    """Reconcile frozen sources with documented changes."""

    original = candidate[
        "source_and_configuration_hashes"
    ]

    require(
        isinstance(original, dict)
        and len(original) == 56,
        "Unexpected original source inventory.",
    )

    reconciled = {}

    changes = {}

    for name, expected in original.items():

        actual = fingerprint_file(name)

        if actual.lower() == expected.lower():

            reconciled[name] = actual

            continue

        require(
            name in EXPECTED_DEPENDENCY_CHANGES,
            f"Unexpected frozen source change: {name}",
        )

        require(
            actual.lower()
            == EXPECTED_DEPENDENCY_CHANGES[name].lower(),
            f"Unapproved dependency change: {name}",
        )

        changes[name] = {
            "previous_sha256": expected,
            "current_sha256": actual,
            "reason": (
                "Step 8 development-only pytest dependency."
            ),
        }

        reconciled[name] = actual

    require(
        set(changes)
        == set(EXPECTED_DEPENDENCY_CHANGES),
        "Expected dependency changes were not reconciled.",
    )

    return reconciled, changes


def verify_development_cache(candidate):
    """Verify all 200 original development cache files."""

    expected = candidate[
        "baseline_cache_hashes"
    ]

    require(
        len(expected) == EXPECTED_DEVELOPMENT_COUNT,
        "Incorrect frozen development cache count.",
    )

    cache_root = (
        ROOT
        / "artifacts"
        / "ocr_cache"
        / "development"
    )

    actual = {
        relative_name(path): sha256_file(path)
        for path in sorted(
            cache_root.rglob("*.json")
        )
        if path.is_file()
    }

    require(
        len(actual) == EXPECTED_DEVELOPMENT_COUNT,
        "Incorrect actual development cache count.",
    )

    require(
        actual == expected,
        "Development cache fingerprint mismatch.",
    )

    return actual


def verify_human_review(guard):
    """Verify human review artifacts and development scope."""

    fingerprints = fingerprint_files(
        HUMAN_REVIEW_FILES
    )

    prediction_path = (
        ROOT
        / "artifacts"
        / "label_studio"
        / "reviewed"
        / "human_review_dev_v1"
        / "predictions.json"
    )

    predictions = json.loads(
        prediction_path.read_text(
            encoding="utf-8-sig"
        )
    )

    require(
        isinstance(predictions, list)
        and len(predictions)
        == EXPECTED_HUMAN_REVIEW_COUNT,
        "Incorrect human-reviewed prediction count.",
    )

    document_ids = set()

    field_count = 0

    for prediction in predictions:

        require(
            prediction.get("dataset_split")
            == "development",
            "Human review contains non-development data.",
        )

        require(
            prediction.get("method")
            == "human_reviewed",
            "Incorrect human review method.",
        )

        require(
            prediction.get("status") == "success",
            "Incomplete human-reviewed prediction.",
        )

        document_id = prediction["document_id"]

        require(
            document_id in guard.development_ids,
            "Human review contains unauthorized document.",
        )

        require(
            document_id not in document_ids,
            "Duplicate human-reviewed document.",
        )

        document_ids.add(document_id)

        field_count += len(
            prediction["fields"]
        )

    require(
        len(document_ids)
        == EXPECTED_HUMAN_REVIEW_COUNT,
        "Incorrect human review coverage.",
    )

    require(
        field_count == 67,
        "Unexpected human-reviewed field count.",
    )

    require(
        fingerprints[
            relative_name(prediction_path)
        ]
        == (
            "cd2e0bfa7e5a1989340152b209ec8f785"
            "a588c79d746049ad70147e1b3c78619"
        ),
        "Human-reviewed predictions changed.",
    )

    return fingerprints, {
        "document_count": len(document_ids),
        "field_count": field_count,
        "dataset_split": "development",
        "review_type": (
            "Human review with AI-assisted guidance"
        ),
        "independent_blinded_review": False,
        "representative_sample": False,
    }


def verify_pre_freeze_report():
    """Require actual equivalence and safeguard evidence."""

    require(
        VERIFICATION_REPORT.is_file(),
        "Pre-freeze verification report is missing. "
        "Complete Steps 9.5 and 9.6 first.",
    )

    report = read_json(
        VERIFICATION_REPORT
    )

    require(
        report.get("report_id")
        == "verification_v1",
        "Unexpected verification report identity.",
    )

    require(
        report.get("held_out_test_accessed")
        is False,
        "Verification reports held-out test access.",
    )

    require(
        report.get("test_annotations_accessed")
        is False,
        "Verification reports test annotation access.",
    )

    for flag in REQUIRED_VERIFICATION_FLAGS:

        require(
            report.get(flag) is True,
            f"Required verification failed: {flag}",
        )

    require(
        type(report.get("tests_passed")) is int
        and report["tests_passed"] > 528,
        "Dedicated held-out tests have not been recorded.",
    )

    require(
        report.get("tests_failed") == 0,
        "Verification contains failed tests.",
    )

    fingerprints = report.get(
        "implementation_sha256"
    )

    require(
        isinstance(fingerprints, dict),
        "Missing verification implementation fingerprints.",
    )

    required = set(
        HELD_OUT_IMPLEMENTATION_FILES
    ) | set(
        REQUIRED_TEST_FILES
    )

    require(
        required.issubset(fingerprints),
        "Incomplete verification fingerprint inventory.",
    )

    verify_fingerprints(
        fingerprints,
        ROOT,
    )

    return report


def current_git_commit():
    """Record repository provenance."""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    commit = result.stdout.strip()

    require(
        len(commit) == 40,
        "Invalid Git commit identifier.",
    )

    return commit


def build_final_manifest():
    """Build a validated final freeze manifest."""

    require(
        not FINAL_FREEZE.exists(),
        "Final freeze already exists.",
    )

    verify_no_premature_test_access()

    guard = HeldOutGuard()

    candidate = load_development_candidate()

    sources, dependency_changes = (
        reconcile_original_sources(candidate)
    )

    original_inputs = candidate[
        "input_artifact_hashes"
    ]

    verify_fingerprints(
        original_inputs,
        ROOT,
    )

    cache = verify_development_cache(
        candidate
    )

    review_hashes, review_summary = (
        verify_human_review(guard)
    )

    new_sources = fingerprint_files(
        HELD_OUT_IMPLEMENTATION_FILES
        + REQUIRED_TEST_FILES
    )

    sources.update(new_sources)

    verification = verify_pre_freeze_report()

    input_hashes = {
        **original_inputs,
        **review_hashes,
        relative_name(DEVELOPMENT_FREEZE):
            sha256_file(DEVELOPMENT_FREEZE),
        relative_name(VERIFICATION_REPORT):
            sha256_file(VERIFICATION_REPORT),
    }

    verify_fingerprints(
        sources,
        ROOT,
    )

    verify_fingerprints(
        input_hashes,
        ROOT,
    )

    verify_fingerprints(
        cache,
        ROOT,
    )

    verify_no_premature_test_access()

    return {
        "version": VERSION,
        "freeze_id": FREEZE_ID,
        "freeze_type": "final_pipeline",
        "created_at_utc": timestamp(),
        "candidate_name": "integrated_field_policy",
        "dataset_split": "development",
        "development_document_count": (
            EXPECTED_DEVELOPMENT_COUNT
        ),
        "held_out_document_count": (
            EXPECTED_TEST_COUNT
        ),
        "held_out_test_accessed": False,
        "test_annotations_accessed": False,
        "final_test_freeze": True,
        "human_annotation_review_completed": True,
        "human_review_summary": review_summary,
        "selected_ocr_mode": EXPECTED_OCR_MODE,
        "field_policy": EXPECTED_FIELD_POLICY,
        "configuration": candidate["configuration"],
        "prediction_run_id": candidate["prediction_run_id"],
        "evaluation_run_id": candidate["evaluation_run_id"],
        "ablation_run_id": candidate["ablation_run_id"],
        "comparison_run_id": candidate["comparison_run_id"],
        "development_metrics": candidate[
            "development_metrics"
        ],
        "development_statistics": candidate[
            "development_statistics"
        ],
        "dataset_split_sha256": EXPECTED_SPLIT_SHA256,
        "field_config_sha256": candidate[
            "field_config_sha256"
        ],
        "source_and_configuration_hashes": sources,
        "input_artifact_hashes": input_hashes,
        "baseline_cache_hashes": cache,
        "documented_dependency_changes": dependency_changes,
        "verification_report_sha256": sha256_file(
            VERIFICATION_REPORT
        ),
        "verification_summary": {
            flag: verification[flag]
            for flag in REQUIRED_VERIFICATION_FLAGS
        },
        "tests_passed": verification["tests_passed"],
        "tests_failed": verification["tests_failed"],
        "repository_commit_at_freeze": current_git_commit(),
        "source_files_unchanged": True,
        "input_artifacts_unchanged": True,
        "baseline_cache_unchanged": True,
        "freeze_validation_passed": True,
        "limitations": [
            *candidate.get("limitations", []),
            "Human review was targeted and AI-assisted.",
            "Human-reviewed predictions are not test predictions.",
            "The freeze is a local integrity safeguard.",
            "Test metrics must not guide further model tuning.",
        ],
    }


def write_final_manifest(manifest):
    """Publish a new freeze without overwriting."""

    require(
        not FINAL_FREEZE.exists(),
        "Final freeze already exists.",
    )

    FINAL_FREEZE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".final_pipeline_",
        suffix=".tmp",
        dir=FINAL_FREEZE.parent,
    )

    temporary_path = Path(
        temporary_name
    )

    try:

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
            newline="\n",
        ) as handle:

            json.dump(
                manifest,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            handle.write("\n")

            handle.flush()

            os.fsync(
                handle.fileno()
            )

        # Create the final name without overwriting.
        os.link(
            temporary_path,
            FINAL_FREEZE,
        )

        try:

            HeldOutGuard().verify_final_freeze()

        except BaseException:

            FINAL_FREEZE.unlink(
                missing_ok=True
            )

            raise

    finally:

        temporary_path.unlink(
            missing_ok=True
        )


def print_summary(manifest, applied):

    print("\nFINAL PIPELINE FREEZE")
    print("=" * 65)

    print("Freeze ID:", FREEZE_ID)

    print("Selected candidate:", manifest["candidate_name"])

    print("OCR mode:", manifest["selected_ocr_mode"])

    print(
        "Development documents:",
        manifest["development_document_count"],
    )

    print(
        "Held-out documents:",
        manifest["held_out_document_count"],
    )

    print(
        "Source fingerprints:",
        len(manifest["source_and_configuration_hashes"]),
    )

    print(
        "Input fingerprints:",
        len(manifest["input_artifact_hashes"]),
    )

    print(
        "Development cache fingerprints:",
        len(manifest["baseline_cache_hashes"]),
    )

    print(
        "Tests passed:",
        manifest["tests_passed"],
    )

    print(
        "Human review completed:",
        manifest["human_annotation_review_completed"],
    )

    print("Freeze validation passed: True")

    print("Held-out test accessed: False")

    print("Final freeze written:", applied)

    if applied:

        print("Freeze SHA256:", sha256_file(FINAL_FREEZE))

        print("Output:", FINAL_FREEZE)

    else:

        print("Dry run only. No freeze was written.")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validate and freeze the final extraction pipeline."
        )
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Write the final freeze after all checks pass."
        ),
    )

    args = parser.parse_args()

    try:

        manifest = build_final_manifest()

        if args.apply:

            write_final_manifest(
                manifest
            )

        print_summary(
            manifest,
            args.apply,
        )

    except HeldOutAccessError as error:

        parser.exit(
            status=2,
            message=(
                f"FINAL FREEZE BLOCKED: {error}\n"
            ),
        )


if __name__ == "__main__":
    main()
