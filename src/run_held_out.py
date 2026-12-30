
"""Controlled held-out baseline and improved batch inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from tqdm import tqdm

from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
    require,
    sha256_file,
    verify_fingerprints,
)

from held_out_ocr import HeldOutOCREngine

from held_out_baseline import (
    HeldOutBaselineExtractor,
)

from held_out_enhanced_ocr import (
    HeldOutEnhancedOCR,
)

from held_out_improved import (
    HeldOutImprovedExtractor,
)

from validate_predictions import (
    PredictionValidator,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT
    / "artifacts"
    / "predictions"
    / "held_out"
)

FINAL_FREEZE_PATH = (
    ROOT
    / "artifacts"
    / "freezes"
    / "final_pipeline_v1.json"
)

VERSION = "1.0"

EXPECTED_DOCUMENT_COUNT = 150

EXPECTED_METHODS = (
    "baseline",
    "improved",
)

EXPECTED_FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)


def timestamp():
    """Return an offset-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_run_id(run_id):
    """Reject unsafe or ambiguous output identifiers."""

    require(
        isinstance(run_id, str)
        and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid held-out run ID.",
    )

    return run_id


def save_json(path, payload):
    """Write a new JSON artifact without overwriting."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def cache_snapshot():
    """Fingerprint the original development OCR cache."""

    cache_root = (
        ROOT
        / "artifacts"
        / "ocr_cache"
        / "development"
    )

    require(
        cache_root.is_dir(),
        "Development OCR cache is missing.",
    )

    return {
        path.relative_to(ROOT).as_posix():
        sha256_file(path)
        for path in sorted(
            cache_root.rglob("*.json")
        )
        if path.is_file()
    }


def build_failed_prediction(
    document_id,
    method,
    error,
    elapsed_seconds,
):
    """Retain failed documents in the evaluation population."""

    require(
        method in EXPECTED_METHODS,
        "Unsupported prediction method.",
    )

    message = (
        f"{type(error).__name__}: {error}"
    )

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "test",
        "method": method,
        "status": "failed",
        "processing_time_seconds": round(
            elapsed_seconds,
            6,
        ),
        "pages_processed": [],
        "fields": [],
        "errors": [message],
    }


def verify_batch_coverage(
    predictions,
    expected_ids,
    method,
):
    """Enforce exact document coverage and identity."""

    require(
        method in EXPECTED_METHODS,
        "Unsupported prediction method.",
    )

    expected_ids = list(expected_ids)

    require(
        len(expected_ids)
        == EXPECTED_DOCUMENT_COUNT,
        "Expected exactly 150 held-out IDs.",
    )

    require(
        len(set(expected_ids))
        == EXPECTED_DOCUMENT_COUNT,
        "Duplicate expected document IDs.",
    )

    require(
        isinstance(predictions, list),
        "Predictions must be a list.",
    )

    require(
        len(predictions)
        == EXPECTED_DOCUMENT_COUNT,
        "Incomplete held-out prediction batch.",
    )

    observed_ids = []

    for prediction in predictions:

        require(
            prediction.get("dataset_split") == "test",
            "Incorrect prediction partition.",
        )

        require(
            prediction.get("method") == method,
            "Incorrect prediction method.",
        )

        observed_ids.append(
            prediction["document_id"]
        )

    require(
        len(set(observed_ids))
        == EXPECTED_DOCUMENT_COUNT,
        "Duplicate prediction document IDs.",
    )

    require(
        set(observed_ids) == set(expected_ids),
        "Missing or unexpected held-out documents.",
    )

    return True


def summarize_predictions(predictions):
    """Summarize inference without ground-truth access."""

    status_counts = Counter()

    field_counts = Counter()

    errors = Counter()

    processing_times = []

    empty_documents = 0

    for prediction in predictions:

        status_counts[
            prediction["status"]
        ] += 1

        fields = prediction["fields"]

        if not fields:
            empty_documents += 1

        for field in fields:

            field_counts[
                field["field_name"]
            ] += 1

        for error in prediction["errors"]:

            errors[error] += 1

        processing_times.append(
            prediction["processing_time_seconds"]
        )

    total_seconds = sum(
        processing_times
    )

    return {
        "document_count": len(predictions),
        "status_counts": {
            status: status_counts[status]
            for status in (
                "success",
                "partial",
                "failed",
            )
        },
        "total_fields": sum(
            field_counts.values()
        ),
        "field_counts": {
            field: field_counts[field]
            for field in EXPECTED_FIELDS
        },
        "documents_without_predictions": (
            empty_documents
        ),
        "processing_time_seconds": {
            "total": round(total_seconds, 6),
            "mean": round(
                total_seconds / len(predictions),
                6,
            ) if predictions else 0,
            "maximum": max(
                processing_times,
                default=0,
            ),
        },
        "error_counts": dict(errors),
    }


def run_held_out(run_id):
    """Run both frozen methods on the complete test partition."""

    started = time.perf_counter()

    run_id = validate_run_id(run_id)

    # Authorization precedes OCR initialization,
    # image loading and output directory creation.
    guard = HeldOutGuard()

    document_ids = sorted(
        guard.test_ids
    )

    guard.authorize_complete_test_batch(
        document_ids
    )

    freeze = guard.verify_final_freeze()

    freeze_hash = sha256_file(
        FINAL_FREEZE_PATH
    )

    output_path = OUTPUT_ROOT / run_id

    require(
        not output_path.exists(),
        f"Output already exists: {output_path}",
    )

    before_cache = cache_snapshot()

    require(
        len(before_cache) == 200,
        "Expected exactly 200 development cache files.",
    )

    require(
        before_cache
        == freeze["baseline_cache_hashes"],
        "Development cache differs from final freeze.",
    )

    validator = PredictionValidator()

    # Both methods share the same OCR engine.
    ocr_engine = HeldOutOCREngine()

    baseline_extractor = (
        HeldOutBaselineExtractor()
    )

    enhanced_ocr = HeldOutEnhancedOCR(
        engine=ocr_engine
    )

    improved_extractor = (
        HeldOutImprovedExtractor(
            engine=enhanced_ocr
        )
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = Path(
        mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    baseline_predictions = []

    improved_predictions = []

    baseline_cache_statuses = Counter()

    try:

        # Phase 1: complete baseline inference.
        for document_id in tqdm(
            document_ids,
            desc="Held-out baseline inference",
            unit="invoice",
        ):

            document_started = (
                time.perf_counter()
            )

            try:

                ocr_result = (
                    ocr_engine.recognize(
                        document_id,
                        page_number=1,
                        source="control",
                    )
                )

                prediction = (
                    baseline_extractor.predict(
                        ocr_result
                    )
                )

                baseline_cache_statuses[
                    ocr_result["cache_status"]
                ] += 1

                diagnostics = {
                    "document_id": document_id,
                    "dataset_split": "test",
                    "method": "baseline",
                    "ocr_status": (
                        ocr_result["status"]
                    ),
                    "ocr_word_count": len(
                        ocr_result["words"]
                    ),
                    "ocr_cache_status": (
                        ocr_result["cache_status"]
                    ),
                    "ocr_elapsed_seconds": (
                        ocr_result[
                            "elapsed_seconds"
                        ]
                    ),
                    "ground_truth_used": False,
                }

            except HeldOutAccessError:

                raise

            except Exception as error:

                prediction = (
                    build_failed_prediction(
                        document_id,
                        "baseline",
                        error,
                        time.perf_counter()
                        - document_started,
                    )
                )

                diagnostics = {
                    "document_id": document_id,
                    "dataset_split": "test",
                    "method": "baseline",
                    "status": "failed",
                    "errors": prediction["errors"],
                    "ground_truth_used": False,
                }

            validator.validate_or_raise(
                prediction
            )

            baseline_predictions.append(
                prediction
            )

            save_json(
                temporary_path
                / "baseline"
                / "diagnostics"
                / f"{document_id}.json",
                diagnostics,
            )

        verify_batch_coverage(
            baseline_predictions,
            document_ids,
            "baseline",
        )

        # Phase 2: complete improved inference.
        for document_id in tqdm(
            document_ids,
            desc="Held-out improved inference",
            unit="invoice",
        ):

            document_started = (
                time.perf_counter()
            )

            try:

                prediction, diagnostics = (
                    improved_extractor.predict(
                        document_id
                    )
                )

            except HeldOutAccessError:

                raise

            except Exception as error:

                prediction = (
                    build_failed_prediction(
                        document_id,
                        "improved",
                        error,
                        time.perf_counter()
                        - document_started,
                    )
                )

                diagnostics = {
                    "document_id": document_id,
                    "dataset_split": "test",
                    "method": "improved",
                    "status": "failed",
                    "errors": prediction["errors"],
                    "ground_truth_used": False,
                }

            validator.validate_or_raise(
                prediction
            )

            improved_predictions.append(
                prediction
            )

            save_json(
                temporary_path
                / "improved"
                / "diagnostics"
                / f"{document_id}.json",
                diagnostics,
            )

        # Phase 3: validate both complete batches.
        verify_batch_coverage(
            improved_predictions,
            document_ids,
            "improved",
        )

        for method, predictions in (
            ("baseline", baseline_predictions),
            ("improved", improved_predictions),
        ):

            validation_errors = (
                validator.validate_batch(
                    predictions,
                    expected_split="test",
                    expected_method=method,
                    require_complete=True,
                )
            )

            require(
                not validation_errors,
                f"{method} batch validation failed: "
                f"{validation_errors}",
            )

        # Phase 4: reverify all frozen inputs.
        require(
            sha256_file(FINAL_FREEZE_PATH)
            == freeze_hash,
            "Final freeze changed during inference.",
        )

        guard.verify_final_freeze()

        after_cache = cache_snapshot()

        require(
            before_cache == after_cache,
            "Development OCR cache was modified.",
        )

        # Phase 5: write both prediction batches.
        baseline_path = (
            temporary_path
            / "baseline"
            / "predictions.json"
        )

        improved_path = (
            temporary_path
            / "improved"
            / "predictions.json"
        )

        save_json(
            baseline_path,
            baseline_predictions,
        )

        save_json(
            improved_path,
            improved_predictions,
        )

        baseline_summary = (
            summarize_predictions(
                baseline_predictions
            )
        )

        improved_summary = (
            summarize_predictions(
                improved_predictions
            )
        )

        save_json(
            temporary_path
            / "baseline"
            / "summary.json",
            baseline_summary,
        )

        save_json(
            temporary_path
            / "improved"
            / "summary.json",
            improved_summary,
        )

        manifest = {
            "version": VERSION,
            "run_id": run_id,
            "created_at_utc": timestamp(),
            "dataset_split": "test",
            "document_count": len(document_ids),
            "document_ids": document_ids,
            "final_freeze_sha256": freeze_hash,
            "selected_ocr_mode": "field_policy",
            "methods": list(EXPECTED_METHODS),
            "prediction_record_count": (
                len(baseline_predictions)
                + len(improved_predictions)
            ),
            "baseline_prediction_sha256": (
                sha256_file(baseline_path)
            ),
            "improved_prediction_sha256": (
                sha256_file(improved_path)
            ),
            "baseline_summary": baseline_summary,
            "improved_summary": improved_summary,
            "baseline_cache_status_counts": dict(
                baseline_cache_statuses
            ),
            "development_cache_count": len(
                after_cache
            ),
            "development_cache_unchanged": True,
            "frozen_inputs_unchanged": True,
            "complete_coverage_verified": True,
            "batch_validation_passed": True,
            "ground_truth_used": False,
            "test_annotations_accessed": False,
            "held_out_test_accessed": True,
            "predictions_finalized": True,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

        save_json(
            temporary_path
            / "inference_manifest.json",
            manifest,
        )

        require(
            not output_path.exists(),
            "Final output directory already exists.",
        )

        temporary_path.rename(
            output_path
        )

    except BaseException:

        if temporary_path.exists():

            shutil.rmtree(
                temporary_path
            )

        raise

    print("\nHELD-OUT INFERENCE SUMMARY")
    print("=" * 65)

    print("Run ID:", run_id)

    print(
        "Test documents:",
        len(document_ids),
    )

    print(
        "Baseline predictions:",
        len(baseline_predictions),
    )

    print(
        "Improved predictions:",
        len(improved_predictions),
    )

    print(
        "Baseline fields:",
        baseline_summary["total_fields"],
    )

    print(
        "Improved fields:",
        improved_summary["total_fields"],
    )

    print(
        "Baseline statuses:",
        baseline_summary["status_counts"],
    )

    print(
        "Improved statuses:",
        improved_summary["status_counts"],
    )

    print(
        "Development cache unchanged:",
        True,
    )

    print(
        "Batch validation passed:",
        True,
    )

    print(
        "Ground truth used:",
        False,
    )

    print(
        "Output:",
        output_path,
    )

    return manifest


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run frozen baseline and improved "
            "held-out invoice inference."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--all-test",
        action="store_true",
        required=True,
        help=(
            "Explicitly authorize the complete "
            "held-out batch after final freeze."
        ),
    )

    args = parser.parse_args()

    try:

        run_held_out(
            args.run_id
        )

    except HeldOutAccessError as error:

        parser.exit(
            status=2,
            message=(
                f"HELD-OUT ACCESS BLOCKED: "
                f"{error}\n"
            ),
        )


if __name__ == "__main__":
    main()
