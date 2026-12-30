
import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from evaluation_metrics import (
    METRIC_NAMES,
    aggregate_field_results,
    calculate_macro_average,
    evaluate_field_group,
)

from load_ground_truth import (
    ANNOTATION_DIR,
    FIELD_CONFIG_PATH,
    METADATA_PATH,
    SPLIT_PATH,
    GroundTruthLoader,
    load_json,
    sha256_file,
)

from normalize_fields import comparison_text
from validate_predictions import PredictionValidator


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_CONFIG_PATH = (
    ROOT / "schemas" / "evaluation_config.json"
)

OUTPUT_ROOT = ROOT / "reports" / "evaluation"

SOURCE_PATHS = (
    SPLIT_PATH,
    FIELD_CONFIG_PATH,
    METADATA_PATH,
    EVALUATION_CONFIG_PATH,
    ROOT / "schemas" / "prediction.schema.json",
    ROOT / "src" / "normalize_fields.py",
    ROOT / "src" / "analyze_annotations.py",
    ROOT / "src" / "validate_predictions.py",
    ROOT / "src" / "load_ground_truth.py",
    ROOT / "src" / "evaluation_metrics.py",
    ROOT / "src" / "evaluate_predictions.py",
)

EXPECTED_BASELINE_COUNTS = {
    "invoice_date": 110,
    "invoice_number": 142,
    "total_amount": 67,
    "amount_due": 41,
    "purchase_order": 76,
}

EXPECTED_GROUND_TRUTH_COUNTS = {
    "invoice_date": 197,
    "invoice_number": 190,
    "total_amount": 116,
    "amount_due": 94,
    "purchase_order": 44,
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, data):
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


def validate_run_id(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Invalid evaluation run ID")

    return run_id


def source_fingerprints():
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in SOURCE_PATHS
    }


def validate_evaluation_config(config):
    require(
        config["evaluation_version"] == "1.0",
        "Unsupported evaluation version",
    )

    require(
        config["development_dataset_split"] == "development",
        "Unexpected development split",
    )

    require(
        config["primary_dataset_split"] == "test",
        "Unexpected primary split",
    )

    require(
        config["expected_development_documents"] == 200,
        "Unexpected development document count",
    )

    require(
        config["expected_test_documents"] == 150,
        "Unexpected test document count",
    )

    require(
        config["annotation_page_assumption"] == 1,
        "Unsupported annotation page assumption",
    )

    require(
        config["extraction_scope"]["page_numbers"] == [1],
        "Unsupported extraction scope",
    )

    require(
        config["bounding_box_format"] == "xyxy",
        "Unsupported bounding-box format",
    )

    require(
        config["coordinate_space"] == "rendered_page_pixels",
        "Unsupported coordinate space",
    )

    require(
        config["coordinate_origin"] == "top_left",
        "Unsupported coordinate origin",
    )

    require(
        config["iou_threshold"] == 0.5,
        "Unexpected IoU threshold",
    )

    matching = config["matching_policy"]

    for key in (
        "same_document_required",
        "same_field_required",
        "one_to_one_matching",
        "maximize_valid_matches",
        "independent_matching_per_metric",
        "allow_multiple_ground_truth_occurrences",
        "allow_multiple_predicted_occurrences",
        "recompute_normalized_text_during_evaluation",
    ):
        require(
            matching[key] is True,
            f"Unsupported matching policy: {key}",
        )

    require(
        matching["text_match"]
        == "normalized_exact_match_with_raw_fallback",
        "Unsupported text comparison policy",
    )

    require(
        matching["localization_match"]
        == "same_page_and_iou_at_least_threshold",
        "Unsupported localization policy",
    )

    require(
        matching["joint_match"]
        == "text_and_localization_match",
        "Unsupported joint matching policy",
    )

    quality = config["annotation_quality_policy"]

    for key in (
        "invalid_bbox_localization_policy",
        "unresolved_coordinate_mismatch_policy",
    ):
        require(
            quality[key]
            == "exclude_affected_document_field_group_from_localization_and_joint_metrics",
            f"Unsupported annotation quality policy: {key}",
        )

    require(
        quality["preserve_original_ground_truth"] is True,
        "Original ground truth must be preserved",
    )

    require(
        quality["primary_text_evaluation_uses_original_labels"]
        is True,
        "Original annotation labels must be preserved",
    )

    require(
        config["metrics"]["macro_average_policy"]
        == "include_all_selected_fields",
        "Unsupported macro-average policy",
    )

    require(
        config["metrics"]["zero_denominator_policy"]
        == "return_zero_and_report_support",
        "Unsupported zero-denominator policy",
    )


def processing_time_statistics(predictions):
    values = [
        record["processing_time_seconds"]
        for record in predictions
    ]

    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in values
        ),
        "Invalid processing time",
    )

    if not values:
        return {
            "documents": 0,
            "total_seconds": 0.0,
            "mean_seconds": 0.0,
            "median_seconds": 0.0,
            "minimum_seconds": 0.0,
            "maximum_seconds": 0.0,
        }

    return {
        "documents": len(values),
        "total_seconds": sum(values),
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "minimum_seconds": min(values),
        "maximum_seconds": max(values),
    }


def evaluate_dataset(
    predictions,
    ground_truth,
    selected_fields,
    threshold,
):
    prediction_by_id = {
        record["document_id"]: record
        for record in predictions
    }

    require(
        len(prediction_by_id) == len(predictions),
        "Duplicate prediction document IDs",
    )

    require(
        set(prediction_by_id)
        == set(ground_truth["documents"]),
        "Prediction and annotation coverage mismatch",
    )

    collected_metrics = {
        metric: {
            field_name: []
            for field_name in selected_fields
        }
        for metric in METRIC_NAMES
    }

    exclusions = {
        metric: {
            field_name: {
                "document_field_groups": 0,
                "ground_truth_count": 0,
                "prediction_count": 0,
                "reason_group_counts": Counter(),
            }
            for field_name in selected_fields
        }
        for metric in METRIC_NAMES
    }

    document_details = []
    normalization_differences = Counter()

    for document_id in sorted(prediction_by_id):
        prediction = prediction_by_id[document_id]

        expected_document = ground_truth[
            "documents"
        ][document_id]

        field_details = {}

        for field_name in selected_fields:
            predicted_fields = [
                {
                    **field,
                    "document_id": document_id,
                }
                for field in prediction["fields"]
                if field["field_name"] == field_name
            ]

            expected_fields = [
                field
                for field in expected_document["occurrences"]
                if field["field_name"] == field_name
            ]

            for field in predicted_fields:
                require(
                    field["page_number"] == 1,
                    "Out-of-scope prediction",
                )

                recomputed = comparison_text(
                    field_name,
                    field["raw_text"],
                )

                if recomputed != field["normalized_text"]:
                    normalization_differences[field_name] += 1

            reasons = expected_document[
                "excluded_groups"
            ].get(field_name, [])

            results = evaluate_field_group(
                predicted_fields,
                expected_fields,
                exclusion_reasons=reasons,
                threshold=threshold,
            )

            for metric, result in results.items():
                if result["excluded"]:
                    exclusion = exclusions[metric][field_name]

                    exclusion["document_field_groups"] += 1

                    exclusion["ground_truth_count"] += result[
                        "excluded_ground_truth_count"
                    ]

                    exclusion["prediction_count"] += result[
                        "excluded_prediction_count"
                    ]

                    exclusion["reason_group_counts"].update(
                        result["exclusion_reasons"]
                    )

                else:
                    collected_metrics[metric][field_name].append(
                        result["metrics"]
                    )

            field_details[field_name] = {
                "predictions": predicted_fields,
                "ground_truth": expected_fields,
                "results": results,
            }

        document_details.append({
            "document_id": document_id,
            "prediction_status": prediction["status"],
            "processing_time_seconds": prediction[
                "processing_time_seconds"
            ],
            "dimensions_match": expected_document[
                "dimensions_match"
            ],
            "fields": field_details,
        })

    metrics = {}

    for metric in METRIC_NAMES:
        per_field = {
            field_name: aggregate_field_results(
                collected_metrics[metric][field_name]
            )
            for field_name in selected_fields
        }

        metric_exclusions = exclusions[metric]

        metrics[metric] = {
            "per_field": per_field,
            "micro_average": aggregate_field_results(
                list(per_field.values())
            ),
            "macro_average": calculate_macro_average(
                per_field
            ),
            "exclusions": {
                "document_field_groups": sum(
                    item["document_field_groups"]
                    for item in metric_exclusions.values()
                ),
                "ground_truth_count": sum(
                    item["ground_truth_count"]
                    for item in metric_exclusions.values()
                ),
                "prediction_count": sum(
                    item["prediction_count"]
                    for item in metric_exclusions.values()
                ),
                "per_field": metric_exclusions,
            },
        }

    return {
        "metrics": metrics,
        "document_details": document_details,
        "normalization_differences": dict(
            normalization_differences
        ),
    }


def verify_metric_accounting(
    metrics,
    prediction_counts,
    ground_truth_counts,
    selected_fields,
):
    for metric in METRIC_NAMES:
        result = metrics[metric]

        for field_name in selected_fields:
            counts = result["per_field"][field_name]

            exclusions = result[
                "exclusions"
            ]["per_field"][field_name]

            require(
                counts["tp"] + counts["fp"]
                + exclusions["prediction_count"]
                == prediction_counts.get(field_name, 0),
                f"Prediction accounting mismatch: "
                f"{metric}, {field_name}",
            )

            require(
                counts["tp"] + counts["fn"]
                + exclusions["ground_truth_count"]
                == ground_truth_counts.get(field_name, 0),
                f"Ground-truth accounting mismatch: "
                f"{metric}, {field_name}",
            )

            for key in ("precision", "recall", "f1"):
                require(
                    0 <= counts[key] <= 1,
                    "Metric outside valid range",
                )

        micro = result["micro_average"]

        for key in ("tp", "fp", "fn"):
            require(
                micro[key] == sum(
                    item[key]
                    for item in result["per_field"].values()
                ),
                "Micro-average accounting mismatch",
            )

        require(
            result["macro_average"]["fields_included"]
            == len(selected_fields),
            "Incomplete macro-average field coverage",
        )

    for field_name in selected_fields:
        text = metrics["text"]["per_field"][field_name]

        localization = metrics[
            "localization"
        ]["per_field"][field_name]

        joint = metrics["joint"]["per_field"][field_name]

        require(
            joint["tp"] <= text["tp"],
            "Joint TP exceeds text TP",
        )

        require(
            joint["tp"] <= localization["tp"],
            "Joint TP exceeds localization TP",
        )

        for key in (
            "ground_truth_support",
            "prediction_support",
        ):
            require(
                joint[key] == localization[key],
                "Localization and joint support mismatch",
            )


def print_results(summary):
    print("\nBASELINE DEVELOPMENT EVALUATION")
    print("=" * 90)

    print("Documents:", summary["documents_evaluated"])
    print("Predicted fields:", summary["prediction_count"])
    print("Ground-truth fields:", summary["ground_truth_count"])

    for metric in METRIC_NAMES:
        result = summary["metrics"][metric]

        print(f"\n{metric.upper()} METRICS")
        print("-" * 90)

        print(
            f"{'Field':<20}"
            f"{'TP':>6}"
            f"{'FP':>6}"
            f"{'FN':>6}"
            f"{'Precision':>13}"
            f"{'Recall':>13}"
            f"{'F1':>13}"
        )

        for field_name, counts in result["per_field"].items():
            print(
                f"{field_name:<20}"
                f"{counts['tp']:>6}"
                f"{counts['fp']:>6}"
                f"{counts['fn']:>6}"
                f"{counts['precision']:>13.4f}"
                f"{counts['recall']:>13.4f}"
                f"{counts['f1']:>13.4f}"
            )

        micro = result["micro_average"]
        macro = result["macro_average"]

        print("-" * 90)

        print(
            f"{'Micro-average':<20}"
            f"{micro['tp']:>6}"
            f"{micro['fp']:>6}"
            f"{micro['fn']:>6}"
            f"{micro['precision']:>13.4f}"
            f"{micro['recall']:>13.4f}"
            f"{micro['f1']:>13.4f}"
        )

        print(
            f"{'Macro-average':<20}"
            f"{'-':>6}"
            f"{'-':>6}"
            f"{'-':>6}"
            f"{macro['precision']:>13.4f}"
            f"{macro['recall']:>13.4f}"
            f"{macro['f1']:>13.4f}"
        )

        print(
            "Excluded document-field groups:",
            result["exclusions"]["document_field_groups"],
        )

        print(
            "Excluded ground-truth occurrences:",
            result["exclusions"]["ground_truth_count"],
        )

        print(
            "Excluded predictions:",
            result["exclusions"]["prediction_count"],
        )

    print("\nEVALUATION INTEGRITY")
    print("=" * 90)

    for key in (
        "prediction_file_unchanged",
        "annotations_unchanged",
        "source_files_unchanged",
        "metric_accounting_passed",
        "test_annotations_accessed",
        "evaluation_passed",
    ):
        print(f"{key}: {summary[key]}")


def run_evaluation(
    prediction_path,
    dataset_split,
    method,
    run_id,
):
    validate_run_id(run_id)

    require(
        dataset_split == "development",
        "Held-out evaluation is disabled during development",
    )

    output_dir = OUTPUT_ROOT / dataset_split / method / run_id

    require(
        not output_dir.exists(),
        f"Evaluation run already exists: {run_id}",
    )

    started_at = timestamp()

    fingerprints_before = source_fingerprints()

    config = load_json(EVALUATION_CONFIG_PATH)

    validate_evaluation_config(config)

    prediction_path = Path(prediction_path).resolve()

    prediction_hash = sha256_file(prediction_path)

    predictions = load_json(prediction_path)

    require(
        isinstance(predictions, list),
        "Predictions must be a JSON list",
    )

    validator = PredictionValidator()

    validation_errors = validator.validate_batch(
        predictions,
        expected_split=dataset_split,
        expected_method=method,
        require_complete=True,
    )

    require(
        not validation_errors,
        f"Prediction validation failed: "
        f"{len(validation_errors)} errors",
    )

    require(
        len(predictions) == 200,
        "Incomplete development prediction coverage",
    )

    prediction_counts = Counter(
        field["field_name"]
        for record in predictions
        for field in record["fields"]
    )

    if method == "baseline":
        require(
            dict(prediction_counts) == EXPECTED_BASELINE_COUNTS,
            "Unexpected frozen baseline prediction counts",
        )

        batch_summary = load_json(
            prediction_path.parent / "summary.json"
        )

        require(
            batch_summary["prediction_sha256"]
            == prediction_hash,
            "Baseline prediction checksum mismatch",
        )

        require(
            batch_summary["batch_completed"] is True,
            "Baseline batch is incomplete",
        )

        require(
            batch_summary["test_documents_processed"] is False,
            "Unexpected held-out processing",
        )

    loader = GroundTruthLoader()

    ground_truth = loader.load(dataset_split)

    require(
        ground_truth["field_counts"]
        == EXPECTED_GROUND_TRUTH_COUNTS,
        "Ground-truth counts differ from development analysis",
    )

    selected_fields = ground_truth["selected_fields"]

    result = evaluate_dataset(
        predictions,
        ground_truth,
        selected_fields,
        config["iou_threshold"],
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

    prediction_unchanged = (
        sha256_file(prediction_path) == prediction_hash
    )

    annotations_unchanged = all(
        sha256_file(
            ANNOTATION_DIR / f"{document_id}.json"
        ) == source_hash
        for document_id, source_hash
        in ground_truth["annotation_sha256"].items()
    )

    sources_unchanged = (
        source_fingerprints() == fingerprints_before
    )

    require(
        prediction_unchanged,
        "Prediction file changed during evaluation",
    )

    require(
        annotations_unchanged,
        "Original annotations changed during evaluation",
    )

    require(
        sources_unchanged,
        "Evaluation source files changed during evaluation",
    )

    summary = {
        "evaluation_version": config["evaluation_version"],
        "run_id": run_id,
        "dataset_split": dataset_split,
        "method": method,
        "started_at_utc": started_at,
        "finished_at_utc": timestamp(),
        "documents_evaluated": len(predictions),
        "selected_fields": selected_fields,
        "iou_threshold": config["iou_threshold"],
        "prediction_count": sum(prediction_counts.values()),
        "ground_truth_count": ground_truth["total_occurrences"],
        "prediction_field_counts": dict(prediction_counts),
        "ground_truth_field_counts": ground_truth["field_counts"],
        "document_status_counts": {
            status: status_counts.get(status, 0)
            for status in ("success", "partial", "failed")
        },
        "document_failure_rate": (
            status_counts.get("failed", 0) / len(predictions)
        ),
        "documents_without_predictions": sum(
            not record["fields"]
            for record in predictions
        ),
        "processing_time_statistics": processing_time_statistics(
            predictions
        ),
        "processing_time_note": (
            "Statistics use the processing_time_seconds "
            "stored in prediction records."
        ),
        "annotation_quality": {
            "invalid_bbox_counts": ground_truth[
                "invalid_bbox_counts"
            ],
            "dimension_mismatch_documents": ground_truth[
                "dimension_mismatch_documents"
            ],
            "excluded_document_field_groups": ground_truth[
                "excluded_document_field_groups"
            ],
            "original_annotations_used": True,
            "coordinate_scaling_applied": False,
        },
        "normalization_policy": (
            "Recomputed from original raw text using "
            "comparison_text; stored normalized_text is "
            "not used for matching."
        ),
        "stored_normalization_difference_counts": result[
            "normalization_differences"
        ],
        "metrics": result["metrics"],
        "prediction_sha256": prediction_hash,
        "split_sha256": ground_truth["split_sha256"],
        "field_config_sha256": ground_truth[
            "field_config_sha256"
        ],
        "source_fingerprints": fingerprints_before,
        "prediction_file_unchanged": prediction_unchanged,
        "annotations_unchanged": annotations_unchanged,
        "source_files_unchanged": sources_unchanged,
        "metric_accounting_passed": True,
        "annotation_files_accessed": True,
        "test_annotations_accessed": False,
        "evaluation_passed": True,
    }

    details = {
        "run_id": run_id,
        "dataset_split": dataset_split,
        "method": method,
        "prediction_sha256": prediction_hash,
        "annotation_sha256": ground_truth["annotation_sha256"],
        "documents": result["document_details"],
    }

    output_dir.mkdir(parents=True, exist_ok=False)

    details_path = output_dir / "matching_details.json"

    save_json(details_path, details)

    summary["matching_details_sha256"] = sha256_file(
        details_path
    )

    save_json(output_dir / "summary.json", summary)

    print_results(summary)

    print("\nReports saved to:", output_dir)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate complete development predictions"
    )

    parser.add_argument(
        "prediction_path",
        type=Path,
    )

    parser.add_argument(
        "--split",
        choices=["development"],
        default="development",
    )

    parser.add_argument(
        "--method",
        choices=["baseline", "improved", "human_reviewed"],
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        run_evaluation(
            args.prediction_path,
            args.split,
            args.method,
            args.run_id,
        )

        return 0

    except KeyboardInterrupt:
        print("\nEvaluation interrupted", file=sys.stderr)
        return 130

    except Exception as error:
        print(
            f"EVALUATION FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
