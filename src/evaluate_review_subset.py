
"""Evaluate baseline, improved and human-reviewed predictions
on the identical frozen development review subset.

The original evaluation implementation and annotation policy
are reused without modification.
"""

import argparse
import shutil
import sys
import tempfile

from collections import Counter
from pathlib import Path

from evaluate_predictions import (
    ROOT,
    EVALUATION_CONFIG_PATH,
    evaluate_dataset,
    verify_metric_accounting,
    validate_evaluation_config,
    processing_time_statistics,
    source_fingerprints,
    validate_run_id,
    require,
    save_json,
    timestamp,
)

from evaluation_metrics import METRIC_NAMES

from load_ground_truth import (
    ANNOTATION_DIR,
    load_json,
    sha256_file,
    load_frozen_context,
    get_first_page,
    parse_annotation,
)

from validate_predictions import PredictionValidator


VERSION = "1.0"

EXPECTED_REVIEW_COUNT = 20

MANIFEST_PATH = (
    ROOT
    / "artifacts/label_studio/imports"
    / "review_manifest_v1.json"
)

REVIEW_ROOT = (
    ROOT
    / "artifacts/label_studio/reviewed"
    / "human_review_dev_v1"
)

OUTPUT_ROOT = ROOT / "reports/human_review"

PREDICTION_PATHS = {
    "baseline": (
        ROOT
        / "artifacts/predictions/baseline/development"
        / "baseline_dev_v1/predictions.json"
    ),
    "improved": (
        ROOT
        / "artifacts/predictions/improved/development"
        / "field_policy_integrated_dev_v1/predictions.json"
    ),
    "human_reviewed": REVIEW_ROOT / "predictions.json",
}

EXPECTED_PREDICTION_HASHES = {
    "baseline": (
        "c54148262f85192449266a44a61a1cd3c"
        "6532f0d9a8e96ae9423a1d55cff5c96"
    ),
    "improved": (
        "bb591b384a6b78dddea74f77f92442e2"
        "d76252a2f476acbcbfb560bedf42080f"
    ),
    "human_reviewed": (
        "cd2e0bfa7e5a1989340152b209ec8f785"
        "a588c79d746049ad70147e1b3c78619"
    ),
}

EXPECTED_EVALUATION_CONFIG_HASH = (
    "b6d70ad0e3989f8a6725e89669523df0a"
    "7ddbf2e14433b14a041f9b70dde4c8b"
)

EXPECTED_CATEGORY_COUNTS = {
    "low_confidence": 4,
    "sparse_predictions": 4,
    "purchase_order": 4,
    "ambiguous_candidates": 4,
    "random_development": 4,
}

EXPECTED_REVIEWED_FIELDS = 67
EXPECTED_IMPROVED_SUBSET_FIELDS = 47


def fingerprint_paths(paths):
    """Calculate fingerprints without modifying input files."""

    return {
        str(Path(path).resolve()): sha256_file(path)
        for path in paths
    }


def count_fields(predictions):
    """Count field occurrences without removing duplicates."""

    return Counter(
        field["field_name"]
        for record in predictions
        for field in record["fields"]
    )


def validate_manifest(manifest, context):
    """Validate the frozen review selection."""

    require(
        isinstance(manifest, dict),
        "Review manifest must be an object",
    )

    require(
        manifest["dataset_split"] == "development",
        "Only development review is permitted",
    )

    documents = manifest["documents"]

    require(
        isinstance(documents, list),
        "Manifest documents must be a list",
    )

    require(
        len(documents) == EXPECTED_REVIEW_COUNT,
        "Unexpected review document count",
    )

    require(
        manifest["selected_document_count"]
        == EXPECTED_REVIEW_COUNT,
        "Manifest count mismatch",
    )

    document_ids = [
        document["document_id"]
        for document in documents
    ]

    require(
        len(set(document_ids)) == len(document_ids),
        "Duplicate manifest document IDs",
    )

    development_ids = set(
        context["split"]["development"]
    )

    test_ids = set(
        context["split"]["test"]
    )

    require(
        set(document_ids).issubset(development_ids),
        "Manifest contains non-development documents",
    )

    require(
        not set(document_ids) & test_ids,
        "Held-out document detected in review manifest",
    )

    for document in documents:
        require(
            document["dataset_split"] == "development",
            "Invalid manifest document split",
        )

        require(
            document["page_number"] == 1,
            "Invalid manifest page scope",
        )

    categories = Counter(
        document["selection_category"]
        for document in documents
    )

    require(
        dict(categories) == EXPECTED_CATEGORY_COUNTS,
        "Unexpected selection category distribution",
    )

    require(
        dict(categories) == manifest["category_counts"],
        "Manifest category counts disagree",
    )

    return sorted(document_ids)


def select_predictions(
    predictions,
    document_ids,
    method,
    development_ids,
):
    """Select the identical review subset from each method."""

    require(
        isinstance(predictions, list),
        "Predictions must be a list",
    )

    expected_ids = set(document_ids)

    require(
        len(expected_ids) == len(document_ids),
        "Duplicate requested document IDs",
    )

    require(
        expected_ids.issubset(set(development_ids)),
        "Requested documents are outside development",
    )

    prediction_by_id = {}

    for record in predictions:
        document_id = record["document_id"]

        require(
            document_id not in prediction_by_id,
            f"Duplicate prediction: {document_id}",
        )

        require(
            record["dataset_split"] == "development",
            f"Invalid prediction split: {document_id}",
        )

        require(
            record["method"] == method,
            f"Invalid prediction method: {document_id}",
        )

        require(
            document_id in development_ids,
            f"Non-development prediction: {document_id}",
        )

        prediction_by_id[document_id] = record

    actual_ids = set(prediction_by_id)

    if method == "human_reviewed":
        require(
            actual_ids == expected_ids,
            "Human-reviewed coverage mismatch",
        )
    else:
        require(
            actual_ids == set(development_ids),
            f"Incomplete full-development predictions: {method}",
        )

    require(
        expected_ids.issubset(actual_ids),
        f"Missing review documents: {method}",
    )

    subset = [
        prediction_by_id[document_id]
        for document_id in sorted(expected_ids)
    ]

    for record in subset:
        require(
            all(
                page == 1
                for page in record["pages_processed"]
            ),
            "Out-of-scope processed page",
        )

        require(
            all(
                field["page_number"] == 1
                for field in record["fields"]
            ),
            "Out-of-scope predicted field",
        )

    return subset


def load_subset_ground_truth(
    document_ids,
    context,
    annotation_dir=None,
):
    """Load only selected original development annotations."""

    if annotation_dir is None:
        annotation_dir = ANNOTATION_DIR

    annotation_dir = Path(annotation_dir)

    requested_ids = set(document_ids)

    require(
        len(requested_ids) == len(document_ids),
        "Duplicate ground-truth document IDs",
    )

    require(
        requested_ids.issubset(
            set(context["split"]["development"])
        ),
        "Ground-truth request outside development",
    )

    require(
        not requested_ids & set(context["split"]["test"]),
        "Held-out annotation access prohibited",
    )

    documents = {}
    annotation_hashes = {}

    field_counts = Counter()
    invalid_bbox_counts = Counter()

    for document_id in sorted(requested_ids):

        annotation_path = (
            annotation_dir / f"{document_id}.json"
        )

        require(
            annotation_path.is_file(),
            f"Missing annotation: {document_id}",
        )

        original_hash = sha256_file(annotation_path)

        annotation = load_json(annotation_path)

        page_metadata = get_first_page(
            context["metadata"][document_id]
        )

        document = parse_annotation(
            document_id,
            annotation,
            page_metadata,
            context["selected_fields"],
        )

        require(
            sha256_file(annotation_path) == original_hash,
            f"Annotation changed during loading: {document_id}",
        )

        documents[document_id] = document

        annotation_hashes[document_id] = original_hash

        field_counts.update(
            document["field_counts"]
        )

        invalid_bbox_counts.update(
            document["invalid_bbox_counts"]
        )

    require(
        set(documents) == requested_ids,
        "Ground-truth coverage mismatch",
    )

    return {
        "dataset_split": "development",
        "documents": documents,
        "annotation_sha256": annotation_hashes,
        "selected_fields": list(
            context["selected_fields"]
        ),
        "split_sha256": context["split_sha256"],
        "field_config_sha256": context[
            "field_config_sha256"
        ],
        "documents_loaded": len(documents),
        "total_occurrences": sum(field_counts.values()),
        "field_counts": dict(field_counts),
        "invalid_bbox_counts": dict(
            invalid_bbox_counts
        ),
        "dimension_mismatch_documents": sum(
            not document["dimensions_match"]
            for document in documents.values()
        ),
        "excluded_document_field_groups": sum(
            len(document["excluded_groups"])
            for document in documents.values()
        ),
        "test_annotations_accessed": False,
    }


def verify_equal_ground_truth_support(summaries):
    """Ensure all methods have identical evaluation support."""

    require(
        len(summaries) > 0,
        "No evaluation summaries",
    )

    reference = next(iter(summaries.values()))

    for method, summary in summaries.items():

        require(
            summary["document_ids"]
            == reference["document_ids"],
            f"Document scope mismatch: {method}",
        )

        require(
            summary["ground_truth_field_counts"]
            == reference["ground_truth_field_counts"],
            f"Ground-truth count mismatch: {method}",
        )

        for metric in METRIC_NAMES:

            result = summary["metrics"][metric]
            expected = reference["metrics"][metric]

            require(
                result["micro_average"]["ground_truth_support"]
                == expected["micro_average"][
                    "ground_truth_support"
                ],
                f"Micro support mismatch: {method}, {metric}",
            )

            for field_name, counts in result[
                "per_field"
            ].items():

                reference_counts = expected[
                    "per_field"
                ][field_name]

                require(
                    counts["ground_truth_support"]
                    == reference_counts[
                        "ground_truth_support"
                    ],
                    f"Field support mismatch: "
                    f"{method}, {metric}, {field_name}",
                )

                exclusions = result[
                    "exclusions"
                ]["per_field"][field_name]

                reference_exclusions = expected[
                    "exclusions"
                ]["per_field"][field_name]

                for key in (
                    "document_field_groups",
                    "ground_truth_count",
                    "reason_group_counts",
                ):
                    require(
                        exclusions[key]
                        == reference_exclusions[key],
                        f"Annotation exclusion mismatch: "
                        f"{method}, {metric}, {field_name}",
                    )


def evaluate_method(
    predictions,
    ground_truth,
    config,
    method,
    run_id,
    prediction_hash,
):
    """Reuse the frozen evaluator for one method."""

    selected_fields = ground_truth["selected_fields"]

    prediction_counts = count_fields(predictions)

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

    summary = {
        "subset_evaluation_version": VERSION,
        "evaluation_version": config["evaluation_version"],
        "run_id": run_id,
        "dataset_split": "development",
        "evaluation_scope": "human_review_subset",
        "method": method,
        "documents_evaluated": len(predictions),
        "document_ids": sorted(
            record["document_id"]
            for record in predictions
        ),
        "selected_fields": selected_fields,
        "iou_threshold": config["iou_threshold"],
        "prediction_count": sum(
            prediction_counts.values()
        ),
        "ground_truth_count": ground_truth[
            "total_occurrences"
        ],
        "prediction_field_counts": dict(
            prediction_counts
        ),
        "ground_truth_field_counts": ground_truth[
            "field_counts"
        ],
        "document_status_counts": {
            status: status_counts.get(status, 0)
            for status in ("success", "partial", "failed")
        },
        "document_failure_rate": (
            status_counts.get("failed", 0)
            / len(predictions)
        ),
        "documents_without_predictions": sum(
            not record["fields"]
            for record in predictions
        ),
        "processing_time_statistics": (
            processing_time_statistics(predictions)
        ),
        "processing_time_note": (
            "Stored record durations are reported. "
            "Automated extraction durations and human "
            "annotation lead times are not directly "
            "comparable."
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
            "Frozen comparison_text normalization with "
            "raw-text fallback. Stored normalized_text "
            "is not used for matching."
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
        "metric_accounting_passed": True,
        "annotation_files_accessed": True,
        "test_annotations_accessed": False,
        "human_reviewed_predictions_used_as_ground_truth": False,
        "representative_population_sample": False,
    }

    details = {
        "run_id": run_id,
        "dataset_split": "development",
        "evaluation_scope": "human_review_subset",
        "method": method,
        "prediction_sha256": prediction_hash,
        "annotation_sha256": ground_truth[
            "annotation_sha256"
        ],
        "documents": result["document_details"],
    }

    return summary, details


def print_comparison(summaries):
    """Print aggregate results without changing metrics."""

    print("\nHUMAN REVIEW SUBSET EVALUATION")
    print("=" * 90)

    reference = next(iter(summaries.values()))

    print(
        "Documents per method:",
        reference["documents_evaluated"],
    )

    print(
        "Original ground-truth fields:",
        reference["ground_truth_count"],
    )

    for metric in METRIC_NAMES:

        print(f"\n{metric.upper()} METRICS")
        print("-" * 90)

        print(
            f"{'Method':<20}"
            f"{'TP':>6}"
            f"{'FP':>6}"
            f"{'FN':>6}"
            f"{'Precision':>12}"
            f"{'Recall':>12}"
            f"{'Micro F1':>12}"
            f"{'Macro F1':>12}"
        )

        for method, summary in summaries.items():

            result = summary["metrics"][metric]

            micro = result["micro_average"]
            macro = result["macro_average"]

            print(
                f"{method:<20}"
                f"{micro['tp']:>6}"
                f"{micro['fp']:>6}"
                f"{micro['fn']:>6}"
                f"{micro['precision']:>12.2%}"
                f"{micro['recall']:>12.2%}"
                f"{micro['f1']:>12.2%}"
                f"{macro['f1']:>12.2%}"
            )


def run_evaluation(run_id):

    validate_run_id(run_id)

    started_at = timestamp()

    output_dir = OUTPUT_ROOT / run_id

    require(
        not output_dir.exists(),
        f"Evaluation run already exists: {run_id}",
    )

    frozen_sources = source_fingerprints()

    protected_paths = [
        MANIFEST_PATH,
        REVIEW_ROOT / "summary.json",
        REVIEW_ROOT / "provenance.json",
        ROOT / "reports/split_validation.json",
        Path(__file__).resolve(),
        *PREDICTION_PATHS.values(),
    ]

    input_hashes = fingerprint_paths(
        protected_paths
    )

    require(
        sha256_file(EVALUATION_CONFIG_PATH)
        == EXPECTED_EVALUATION_CONFIG_HASH,
        "Frozen evaluation configuration changed",
    )

    config = load_json(EVALUATION_CONFIG_PATH)

    validate_evaluation_config(config)

    context = load_frozen_context()

    manifest = load_json(MANIFEST_PATH)

    document_ids = validate_manifest(
        manifest,
        context,
    )

    prediction_hashes = {
        method: sha256_file(path)
        for method, path in PREDICTION_PATHS.items()
    }

    require(
        prediction_hashes == EXPECTED_PREDICTION_HASHES,
        "Frozen prediction artifact checksum mismatch",
    )

    require(
        prediction_hashes["improved"]
        == manifest["source_prediction_sha256"],
        "Review source prediction mismatch",
    )

    review_summary = load_json(
        REVIEW_ROOT / "summary.json"
    )

    require(
        review_summary["predictions_sha256"]
        == prediction_hashes["human_reviewed"],
        "Human-reviewed prediction checksum mismatch",
    )

    require(
        review_summary["manifest_sha256"]
        == sha256_file(MANIFEST_PATH),
        "Review manifest checksum mismatch",
    )

    validator = PredictionValidator()

    development_ids = set(
        context["split"]["development"]
    )

    subsets = {}

    # Validate every prediction artifact before
    # accessing any original annotations.

    for method, path in PREDICTION_PATHS.items():

        predictions = load_json(path)

        require(
            isinstance(predictions, list),
            f"Invalid prediction artifact: {method}",
        )

        errors = validator.validate_batch(
            predictions,
            expected_split="development",
            expected_method=method,
            require_complete=(
                method != "human_reviewed"
            ),
        )

        require(
            not errors,
            f"{method} validation failed: "
            + "; ".join(errors[:10]),
        )

        subset = select_predictions(
            predictions,
            document_ids,
            method,
            development_ids,
        )

        require(
            len(subset) == EXPECTED_REVIEW_COUNT,
            f"Unexpected subset size: {method}",
        )

        subsets[method] = subset

        print(
            f"Validated {method}: "
            f"{len(subset)} documents, "
            f"{sum(count_fields(subset).values())} fields"
        )

    require(
        sum(count_fields(
            subsets["improved"]
        ).values()) == EXPECTED_IMPROVED_SUBSET_FIELDS,
        "Unexpected improved subset field count",
    )

    require(
        sum(count_fields(
            subsets["human_reviewed"]
        ).values()) == EXPECTED_REVIEWED_FIELDS,
        "Unexpected human-reviewed field count",
    )

    require(
        all(
            record["status"] == "success"
            for record in subsets["human_reviewed"]
        ),
        "Unsuccessful human review record",
    )

    require(
        all(
            field["confidence"] is None
            for record in subsets["human_reviewed"]
            for field in record["fields"]
        ),
        "Artificial confidence in human-reviewed predictions",
    )

    ground_truth = load_subset_ground_truth(
        document_ids,
        context,
    )

    print(
        "Original development annotations loaded:",
        ground_truth["documents_loaded"],
    )

    summaries = {}
    matching_details = {}

    for method, predictions in subsets.items():

        summary, details = evaluate_method(
            predictions,
            ground_truth,
            config,
            method,
            run_id,
            prediction_hashes[method],
        )

        summaries[method] = summary
        matching_details[method] = details

    verify_equal_ground_truth_support(summaries)

    annotations_unchanged = all(
        sha256_file(
            ANNOTATION_DIR / f"{document_id}.json"
        ) == expected_hash
        for document_id, expected_hash
        in ground_truth["annotation_sha256"].items()
    )

    sources_unchanged = (
        source_fingerprints() == frozen_sources
    )

    inputs_unchanged = (
        fingerprint_paths(protected_paths)
        == input_hashes
    )

    require(
        annotations_unchanged,
        "Original annotations changed",
    )

    require(
        sources_unchanged,
        "Frozen evaluation sources changed",
    )

    require(
        inputs_unchanged,
        "Protected evaluation inputs changed",
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write to a temporary directory first.
    # Publish the completed evaluation atomically.

    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:

        report_hashes = {}

        for method, summary in summaries.items():

            details_path = (
                temporary_dir
                / f"{method}_matching_details.json"
            )

            save_json(
                details_path,
                matching_details[method],
            )

            summary.update({
                "matching_details_sha256": sha256_file(
                    details_path
                ),
                "source_fingerprints": frozen_sources,
                "prediction_file_unchanged": True,
                "annotations_unchanged": True,
                "source_files_unchanged": True,
                "protected_inputs_unchanged": True,
                "identical_ground_truth_support": True,
                "evaluation_passed": True,
            })

            summary_path = (
                temporary_dir
                / f"{method}_summary.json"
            )

            save_json(summary_path, summary)

            report_hashes[details_path.name] = (
                sha256_file(details_path)
            )

            report_hashes[summary_path.name] = (
                sha256_file(summary_path)
            )

        evaluation_manifest = {
            "subset_evaluation_version": VERSION,
            "run_id": run_id,
            "started_at_utc": started_at,
            "finished_at_utc": timestamp(),
            "dataset_split": "development",
            "document_count": len(document_ids),
            "document_ids": document_ids,
            "methods": list(summaries),
            "selection_category_counts": manifest[
                "category_counts"
            ],
            "ground_truth_count": ground_truth[
                "total_occurrences"
            ],
            "ground_truth_field_counts": ground_truth[
                "field_counts"
            ],
            "annotation_sha256": ground_truth[
                "annotation_sha256"
            ],
            "prediction_sha256": prediction_hashes,
            "review_manifest_sha256": sha256_file(
                MANIFEST_PATH
            ),
            "source_fingerprints": frozen_sources,
            "protected_input_fingerprints": input_hashes,
            "report_sha256": report_hashes,
            "original_annotations_used": True,
            "human_reviewed_predictions_used_as_ground_truth": False,
            "human_review_provenance": (
                "Human corrections with AI assistance; "
                "not independently blinded review."
            ),
            "sample_limitation": (
                "Targeted development sample containing "
                "difficult cases and randomly selected "
                "documents. Results are not representative "
                "of the full dataset."
            ),
            "identical_document_coverage": True,
            "identical_ground_truth_support": True,
            "metric_accounting_passed": True,
            "annotations_unchanged": True,
            "source_files_unchanged": True,
            "protected_inputs_unchanged": True,
            "test_annotations_accessed": False,
            "evaluation_passed": True,
        }

        save_json(
            temporary_dir / "evaluation_manifest.json",
            evaluation_manifest,
        )

        require(
            not output_dir.exists(),
            "Evaluation output already exists",
        )

        temporary_dir.rename(output_dir)

    except BaseException:

        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)

        raise

    print_comparison(summaries)

    print("\nEVALUATION INTEGRITY")
    print("=" * 90)
    print("Methods evaluated:", len(summaries))
    print("Identical document coverage: True")
    print("Identical ground-truth support: True")
    print("Metric accounting passed: True")
    print("Original annotations unchanged: True")
    print("Frozen evaluation sources unchanged: True")
    print("Protected inputs unchanged: True")
    print("Test annotations accessed: False")
    print("Evaluation passed: True")
    print("Reports saved to:", output_dir)

    return evaluation_manifest


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate three methods on the frozen "
            "20-document development review subset"
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        run_evaluation(args.run_id)
        return 0

    except KeyboardInterrupt:
        print(
            "\nEvaluation interrupted",
            file=sys.stderr,
        )
        return 130

    except Exception as error:
        print(
            f"SUBSET EVALUATION FAILED: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
