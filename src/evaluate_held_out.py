
"""Final evaluation of frozen held-out invoice predictions."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time

from collections import Counter
from pathlib import Path

from held_out_guard import (
    PROJECT_ROOT,
    HeldOutAccessError,
    sha256_file,
    require,
)

from held_out_evaluation_guard import (
    HeldOutEvaluationGuard,
    METHODS,
    INFERENCE_RUN_ID,
    EXPECTED_DOCUMENT_COUNT,
)

from held_out_ground_truth import (
    HeldOutGroundTruthLoader,
    verify_annotation_fingerprints,
    verify_authorized_inputs,
)

from evaluate_predictions import (
    EVALUATION_CONFIG_PATH,
    evaluate_dataset,
    verify_metric_accounting,
    validate_evaluation_config,
    processing_time_statistics,
    validate_run_id,
    save_json,
    timestamp,
    source_fingerprints,
)


VERSION = "1.0"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
    / "test"
)

IOU_THRESHOLD = 0.5

METRIC_NAMES = (
    "text",
    "localization",
    "joint",
)

IMPLEMENTATION_FILES = (
    "src/held_out_evaluation_guard.py",
    "src/held_out_ground_truth.py",
    "src/evaluate_held_out.py",
)


def implementation_fingerprints():
    """Fingerprint the new evaluation implementation."""

    return {
        relative_path: sha256_file(
            PROJECT_ROOT / relative_path
        )
        for relative_path in IMPLEMENTATION_FILES
    }


def count_prediction_fields(predictions):
    """Count every predicted field occurrence."""

    counts = Counter()

    for prediction in predictions:

        counts.update(
            field["field_name"]
            for field in prediction["fields"]
        )

    return dict(counts)


def verify_ground_truth_coverage(
    ground_truth,
    authorization,
):
    """Ensure both methods use the exact authorized test set."""

    require(
        ground_truth["dataset_split"] == "test",
        "Ground-truth split must be test.",
    )

    require(
        ground_truth["documents_loaded"]
        == EXPECTED_DOCUMENT_COUNT,
        "Incomplete held-out ground truth.",
    )

    require(
        set(ground_truth["documents"])
        == set(authorization["document_ids"]),
        "Ground-truth document coverage mismatch.",
    )

    require(
        set(ground_truth["annotation_sha256"])
        == set(authorization["document_ids"]),
        "Annotation fingerprint coverage mismatch.",
    )

    require(
        ground_truth["test_annotations_accessed"] is True,
        "Ground-truth loading was not completed.",
    )

    require(
        ground_truth["authorization_passed"] is True,
        "Ground-truth authorization failed.",
    )

    require(
        ground_truth["evaluation_input_sha256"]
        == authorization["fingerprints"],
        "Evaluation authorization changed.",
    )

    require(
        sum(ground_truth["field_counts"].values())
        == ground_truth["total_occurrences"],
        "Ground-truth occurrence accounting mismatch.",
    )


def evaluate_method(
    method,
    predictions,
    ground_truth,
    run_id,
    authorization,
    evaluation_config,
):
    """Evaluate one finalized prediction batch."""

    started = time.perf_counter()

    require(
        method in METHODS,
        f"Unsupported evaluation method: {method}",
    )

    require(
        len(predictions) == EXPECTED_DOCUMENT_COUNT,
        "Incomplete prediction batch.",
    )

    selected_fields = ground_truth["selected_fields"]

    prediction_counts = count_prediction_fields(
        predictions
    )

    result = evaluate_dataset(
        predictions,
        ground_truth,
        selected_fields,
        IOU_THRESHOLD,
    )

    verify_metric_accounting(
        result["metrics"],
        prediction_counts,
        ground_truth["field_counts"],
        selected_fields,
    )

    status_counts = Counter(
        record["status"]
        for record in predictions
    )

    summary = {
        "version": VERSION,
        "run_id": run_id,
        "created_at_utc": timestamp(),
        "dataset_split": "test",
        "method": method,
        "inference_run_id": INFERENCE_RUN_ID,

        "document_count": len(predictions),

        "selected_fields": selected_fields,

        "prediction_count": sum(
            prediction_counts.values()
        ),

        "ground_truth_count": (
            ground_truth["total_occurrences"]
        ),

        "prediction_field_counts": prediction_counts,

        "ground_truth_field_counts": (
            ground_truth["field_counts"]
        ),

        "prediction_status_counts": dict(
            status_counts
        ),

        "documents_without_predictions": sum(
            not record["fields"]
            for record in predictions
        ),

        "metrics": result["metrics"],

        "normalization_differences": (
            result["normalization_differences"]
        ),

        "evaluation_config": evaluation_config,

        "iou_threshold": IOU_THRESHOLD,

        "ground_truth_quality": {
            "invalid_bbox_counts": (
                ground_truth["invalid_bbox_counts"]
            ),
            "dimension_mismatch_documents": (
                ground_truth[
                    "dimension_mismatch_documents"
                ]
            ),
            "excluded_document_field_groups": (
                ground_truth[
                    "excluded_document_field_groups"
                ]
            ),
        },

        "processing_time_statistics": (
            processing_time_statistics(predictions)
        ),

        "evaluation_elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),

        "split_sha256": (
            ground_truth["split_sha256"]
        ),

        "field_config_sha256": (
            ground_truth["field_config_sha256"]
        ),

        "annotation_sha256": (
            ground_truth["annotation_sha256"]
        ),

        "evaluation_input_sha256": (
            authorization["fingerprints"]
        ),

        "ground_truth_used": True,

        "test_annotations_accessed": True,

        "held_out_test_accessed": True,

        "metric_accounting_passed": True,

        "prediction_tuning_performed": False,
    }

    details = {
        "version": VERSION,
        "run_id": run_id,
        "dataset_split": "test",
        "method": method,
        "inference_run_id": INFERENCE_RUN_ID,
        "document_count": len(predictions),
        "selected_fields": selected_fields,
        "iou_threshold": IOU_THRESHOLD,

        "document_details": (
            result["document_details"]
        ),

        "normalization_differences": (
            result["normalization_differences"]
        ),

        "ground_truth_used": True,
    }

    return summary, details


def verify_comparable_results(summaries):
    """Check that both evaluations share identical GT support."""

    baseline = summaries["baseline"]

    improved = summaries["improved"]

    for key in (
        "document_count",
        "ground_truth_count",
        "ground_truth_field_counts",
        "selected_fields",
        "annotation_sha256",
        "ground_truth_quality",
        "iou_threshold",
    ):

        require(
            baseline[key] == improved[key],
            f"Evaluation comparison mismatch: {key}",
        )

    for metric in METRIC_NAMES:

        baseline_metric = baseline["metrics"][metric]

        improved_metric = improved["metrics"][metric]

        require(
            baseline_metric["micro_average"][
                "ground_truth_support"
            ]
            == improved_metric["micro_average"][
                "ground_truth_support"
            ],
            f"Ground-truth support mismatch: {metric}",
        )

        for field in baseline["selected_fields"]:

            require(
                baseline_metric["per_field"][field][
                    "ground_truth_support"
                ]
                == improved_metric["per_field"][field][
                    "ground_truth_support"
                ],
                f"Ground-truth support mismatch: "
                f"{metric}/{field}",
            )


def print_comparison(summaries):
    """Display the main held-out metrics."""

    print("\nFINAL HELD-OUT EVALUATION")
    print("=" * 78)

    print(
        f"{'Metric':<18}"
        f"{'Method':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    print("-" * 78)

    for metric in METRIC_NAMES:

        for method in METHODS:

            values = summaries[method]["metrics"][
                metric
            ]["micro_average"]

            print(
                f"{metric:<18}"
                f"{method:<12}"
                f"{values['precision'] * 100:>11.2f}%"
                f"{values['recall'] * 100:>11.2f}%"
                f"{values['f1'] * 100:>11.2f}%"
            )

        baseline_f1 = summaries["baseline"][
            "metrics"
        ][metric]["micro_average"]["f1"]

        improved_f1 = summaries["improved"][
            "metrics"
        ][metric]["micro_average"]["f1"]

        difference = (
            improved_f1 - baseline_f1
        ) * 100

        print(
            f"  Improved - baseline F1: "
            f"{difference:+.2f} percentage points"
        )

        print("-" * 78)


def run_evaluation(run_id, apply=False):
    """Verify inputs and optionally execute final evaluation."""

    started = time.perf_counter()

    validate_run_id(run_id)

    output_path = OUTPUT_ROOT / run_id

    require(
        not output_path.exists(),
        f"Evaluation output already exists: {output_path}",
    )

    authorization_guard = HeldOutEvaluationGuard()

    authorization = authorization_guard.verify()

    evaluation_config = json.loads(
        EVALUATION_CONFIG_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    validate_evaluation_config(evaluation_config)

    original_sources_before = source_fingerprints()

    implementation_before = (
        implementation_fingerprints()
    )

    print("PASS: Finalized prediction authorization")
    print("PASS: Frozen evaluation configuration")
    print("PASS: Evaluation source fingerprints")

    print(
        "Held-out documents:",
        authorization["document_count"],
    )

    print(
        "Prediction records:",
        authorization["prediction_record_count"],
    )

    if not apply:

        print("\nPRE-FLIGHT MODE")

        print(
            "Ground-truth annotations accessed: False"
        )

        print("Evaluation outputs created: False")

        print(
            "\nHELD-OUT EVALUATION PRE-FLIGHT: PASSED"
        )

        return None

    # Actual annotation access begins only here.
    ground_truth = HeldOutGroundTruthLoader().load(
        dataset_split="test"
    )

    verify_ground_truth_coverage(
        ground_truth,
        authorization,
    )

    print(
        "Ground-truth documents loaded:",
        ground_truth["documents_loaded"],
    )

    print(
        "Ground-truth field occurrences:",
        ground_truth["total_occurrences"],
    )

    summaries = {}

    matching_details = {}

    for method in METHODS:

        print(f"\nEvaluating {method}...")

        summary, details = evaluate_method(
            method=method,
            predictions=authorization[
                "predictions"
            ][method],
            ground_truth=ground_truth,
            run_id=run_id,
            authorization=authorization,
            evaluation_config=evaluation_config,
        )

        summaries[method] = summary

        matching_details[method] = details

        print(
            f"PASS: {method} metric accounting"
        )

    verify_comparable_results(summaries)

    verify_annotation_fingerprints(
        ground_truth["annotation_sha256"]
    )

    verify_authorized_inputs(
        authorization["fingerprints"]
    )

    authorization_guard.guard.verify_final_freeze()

    require(
        source_fingerprints()
        == original_sources_before,
        "Original evaluation sources changed.",
    )

    require(
        implementation_fingerprints()
        == implementation_before,
        "Held-out evaluation implementation changed.",
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:

        output_hashes = {}

        for method in METHODS:

            summary_path = (
                temporary_path
                / f"{method}_summary.json"
            )

            details_path = (
                temporary_path
                / f"{method}_matching_details.json"
            )

            save_json(
                summary_path,
                summaries[method],
            )

            save_json(
                details_path,
                matching_details[method],
            )

            output_hashes[summary_path.name] = (
                sha256_file(summary_path)
            )

            output_hashes[details_path.name] = (
                sha256_file(details_path)
            )

        manifest = {
            "version": VERSION,
            "run_id": run_id,
            "created_at_utc": timestamp(),
            "dataset_split": "test",

            "inference_run_id": INFERENCE_RUN_ID,

            "document_count": (
                EXPECTED_DOCUMENT_COUNT
            ),

            "document_ids": (
                authorization["document_ids"]
            ),

            "methods": list(METHODS),

            "prediction_record_count": (
                authorization[
                    "prediction_record_count"
                ]
            ),

            "ground_truth_count": (
                ground_truth["total_occurrences"]
            ),

            "ground_truth_field_counts": (
                ground_truth["field_counts"]
            ),

            "selected_fields": (
                ground_truth["selected_fields"]
            ),

            "iou_threshold": IOU_THRESHOLD,

            "evaluation_input_sha256": (
                authorization["fingerprints"]
            ),

            "annotation_sha256": (
                ground_truth["annotation_sha256"]
            ),

            "original_evaluation_source_sha256": (
                original_sources_before
            ),

            "implementation_sha256": (
                implementation_before
            ),

            "output_sha256": output_hashes,

            "authorization_passed": True,

            "complete_coverage_verified": True,

            "metric_accounting_passed": True,

            "comparable_ground_truth_verified": True,

            "annotations_unchanged": True,

            "finalized_predictions_unchanged": True,

            "frozen_inputs_unchanged": True,

            "original_evaluation_unchanged": True,

            "ground_truth_used": True,

            "test_annotations_accessed": True,

            "held_out_test_accessed": True,

            "prediction_tuning_performed": False,

            "evaluation_completed": True,

            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),

            "limitations": [
                "Evaluation uses the original dataset annotations.",
                "Unresolved annotation geometry is excluded "
                "from localization and joint metrics under "
                "the frozen evaluation policy.",
                "Baseline and improved processing-time "
                "measurements have different OCR scopes.",
                "Held-out results must not be used to tune "
                "the finalized extraction pipelines.",
            ],
        }

        save_json(
            temporary_path
            / "evaluation_manifest.json",
            manifest,
        )

        # Recheck all protected inputs before publication.
        verify_authorized_inputs(
            authorization["fingerprints"]
        )

        verify_annotation_fingerprints(
            ground_truth["annotation_sha256"]
        )

        authorization_guard.guard.verify_final_freeze()

        require(
            source_fingerprints()
            == original_sources_before,
            "Original evaluation sources changed.",
        )

        require(
            implementation_fingerprints()
            == implementation_before,
            "Evaluation implementation changed.",
        )

        require(
            not output_path.exists(),
            "Evaluation output appeared during execution.",
        )

        temporary_path.rename(output_path)

    except BaseException:

        if temporary_path.exists():

            shutil.rmtree(temporary_path)

        raise

    print_comparison(summaries)

    print("\nPASS: Comparable ground-truth support")

    print("PASS: Finalized predictions unchanged")

    print("PASS: Ground-truth annotations unchanged")

    print("PASS: Frozen pipeline integrity")

    print("PASS: Original evaluation sources unchanged")

    print("Output:", output_path)

    print("\nFINAL HELD-OUT EVALUATION: PASSED")

    return manifest


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate finalized held-out predictions."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Authorize actual held-out annotation "
            "loading and final evaluation."
        ),
    )

    args = parser.parse_args()

    try:

        run_evaluation(
            run_id=args.run_id,
            apply=args.apply,
        )

    except (
        HeldOutAccessError,
        ValueError,
        OSError,
    ) as exc:

        parser.exit(
            2,
            f"EVALUATION FAILED: {exc}\n",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
