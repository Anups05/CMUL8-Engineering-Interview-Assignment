
import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evaluation_metrics import (
    bbox_iou,
    calculate_metrics,
    text_matches,
)

from load_ground_truth import (
    load_frozen_context,
    load_json,
    sha256_file,
)

from normalize_fields import comparison_text


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    ROOT
    / "reports"
    / "evaluation"
    / "development"
    / "baseline"
    / "baseline_eval_v1"
)

PREDICTION_PATH = (
    ROOT
    / "artifacts"
    / "predictions"
    / "baseline"
    / "development"
    / "baseline_dev_v1"
    / "predictions.json"
)

OUTPUT_ROOT = ROOT / "reports" / "failure_analysis"

METRIC_NAMES = ("text", "localization", "joint")

CATEGORIES = (
    "absent_both",
    "missing_prediction",
    "unexpected_prediction",
    "correct_joint",
    "correct_text_wrong_location",
    "wrong_text_correct_location",
    "text_and_location_error",
    "mixed_or_partial_match",
    "localization_unscorable",
)

REVIEW_CATEGORIES = (
    "missing_prediction",
    "unexpected_prediction",
    "correct_text_wrong_location",
    "wrong_text_correct_location",
    "text_and_location_error",
    "mixed_or_partial_match",
    "localization_unscorable",
)

SOURCE_PATHS = (
    EVALUATION_DIR / "summary.json",
    EVALUATION_DIR / "matching_details.json",
    PREDICTION_PATH,
    ROOT / "artifacts" / "dataset_split.json",
    ROOT / "artifacts" / "image_metadata.json",
    ROOT / "schemas" / "field_config.json",
    ROOT / "schemas" / "evaluation_config.json",
    ROOT / "src" / "baseline_extractor.py",
    ROOT / "src" / "normalize_fields.py",
    ROOT / "src" / "evaluation_metrics.py",
    ROOT / "src" / "evaluate_predictions.py",
    ROOT / "src" / "load_ground_truth.py",
    ROOT / "src" / "analyze_baseline_failures.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def validate_run_id(run_id):
    require(
        isinstance(run_id, str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id),
        "Invalid failure analysis run ID",
    )

    return run_id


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


def source_fingerprints():
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in SOURCE_PATHS
    }


def validate_group_result(result, prediction_count, gt_count):
    if result["excluded"]:
        require(
            result["metrics"] is None,
            "Excluded group contains scored metrics",
        )

        require(
            result["excluded_prediction_count"]
            == prediction_count,
            "Excluded prediction support mismatch",
        )

        require(
            result["excluded_ground_truth_count"] == gt_count,
            "Excluded ground-truth support mismatch",
        )

        return

    metrics = result["metrics"]

    for key in ("tp", "fp", "fn"):
        require(
            type(metrics[key]) is int and metrics[key] >= 0,
            "Invalid metric count",
        )

    require(
        metrics["tp"] + metrics["fp"] == prediction_count,
        "Prediction support mismatch",
    )

    require(
        metrics["tp"] + metrics["fn"] == gt_count,
        "Ground-truth support mismatch",
    )

    matches = result["matches"]

    prediction_indices = [
        match["prediction_index"]
        for match in matches
    ]

    gt_indices = [
        match["ground_truth_index"]
        for match in matches
    ]

    require(
        len(matches) == metrics["tp"],
        "Match count differs from TP",
    )

    require(
        len(set(prediction_indices)) == len(matches),
        "Prediction matched more than once",
    )

    require(
        len(set(gt_indices)) == len(matches),
        "Ground truth matched more than once",
    )

    require(
        all(0 <= index < prediction_count
            for index in prediction_indices),
        "Invalid prediction match index",
    )

    require(
        all(0 <= index < gt_count for index in gt_indices),
        "Invalid ground-truth match index",
    )

    require(
        sorted(result["unmatched_prediction_indices"])
        == sorted(
            set(range(prediction_count))
            - set(prediction_indices)
        ),
        "Unmatched prediction indices are inconsistent",
    )

    require(
        sorted(result["unmatched_ground_truth_indices"])
        == sorted(set(range(gt_count)) - set(gt_indices)),
        "Unmatched ground-truth indices are inconsistent",
    )


def classify_group(predictions, ground_truth, results):
    prediction_count = len(predictions)
    gt_count = len(ground_truth)

    for metric in METRIC_NAMES:
        validate_group_result(
            results[metric],
            prediction_count,
            gt_count,
        )

    require(
        not results["text"]["excluded"],
        "Text evaluation cannot be excluded",
    )

    require(
        results["localization"]["excluded"]
        == results["joint"]["excluded"],
        "Localization and joint exclusions differ",
    )

    if prediction_count == 0 and gt_count == 0:
        return "absent_both"

    if prediction_count == 0:
        return "missing_prediction"

    if gt_count == 0:
        return "unexpected_prediction"

    if results["joint"]["excluded"]:
        return "localization_unscorable"

    text_tp = results["text"]["metrics"]["tp"]
    loc_tp = results["localization"]["metrics"]["tp"]
    joint_tp = results["joint"]["metrics"]["tp"]

    require(
        joint_tp <= min(text_tp, loc_tp),
        "Joint matches exceed individual matches",
    )

    if joint_tp == prediction_count == gt_count:
        return "correct_joint"

    if (
        text_tp == prediction_count == gt_count
        and joint_tp == 0
    ):
        return "correct_text_wrong_location"

    if (
        text_tp == 0
        and loc_tp == prediction_count == gt_count
    ):
        return "wrong_text_correct_location"

    if text_tp == 0 and loc_tp == 0:
        return "text_and_location_error"

    return "mixed_or_partial_match"


def normalization_differences(predictions):
    differences = []

    for index, prediction in enumerate(predictions):
        recomputed = comparison_text(
            prediction["field_name"],
            prediction["raw_text"],
        )

        if recomputed != prediction["normalized_text"]:
            differences.append({
                "prediction_index": index,
                "field_name": prediction["field_name"],
                "raw_text": prediction["raw_text"],
                "stored_normalized_text": (
                    prediction["normalized_text"]
                ),
                "recomputed_comparison_text": recomputed,
            })

    return differences


def pair_diagnostics(predictions, ground_truth):
    pairs = []

    for prediction_index, prediction in enumerate(predictions):
        for gt_index, expected in enumerate(ground_truth):
            same_page = (
                prediction["page_number"]
                == expected["page_number"]
            )

            scorable = (
                expected.get("bbox_valid", True)
                and expected.get("dimensions_match", True)
                and same_page
            )

            pairs.append({
                "prediction_index": prediction_index,
                "ground_truth_index": gt_index,
                "text_match": text_matches(
                    prediction,
                    expected,
                ),
                "same_page": same_page,
                "iou": (
                    bbox_iou(
                        prediction.get("bbox"),
                        expected.get("bbox"),
                    )
                    if scorable
                    else None
                ),
            })

    return pairs


def analyze_documents(documents, selected_fields):
    groups = []

    seen_documents = set()

    for document in sorted(
        documents,
        key=lambda item: item["document_id"],
    ):
        document_id = document["document_id"]

        require(
            document_id not in seen_documents,
            "Duplicate evaluation document",
        )

        seen_documents.add(document_id)

        require(
            set(document["fields"]) == set(selected_fields),
            "Unexpected evaluation field coverage",
        )

        for field_name in selected_fields:
            group = document["fields"][field_name]

            predictions = group["predictions"]
            ground_truth = group["ground_truth"]
            results = group["results"]

            for item in predictions + ground_truth:
                require(
                    item["field_name"] == field_name,
                    "Field group identity mismatch",
                )

                require(
                    item["document_id"] == document_id,
                    "Document group identity mismatch",
                )

                require(
                    item["page_number"] == 1,
                    "Out-of-scope occurrence",
                )

            category = classify_group(
                predictions,
                ground_truth,
                results,
            )

            differences = normalization_differences(
                predictions
            )

            groups.append({
                "case_id": f"{document_id}__{field_name}",
                "document_id": document_id,
                "field_name": field_name,
                "document_status": document[
                    "prediction_status"
                ],
                "category": category,
                "prediction_count": len(predictions),
                "ground_truth_count": len(ground_truth),
                "localization_excluded": results[
                    "localization"
                ]["excluded"],
                "exclusion_reasons": results[
                    "localization"
                ].get("exclusion_reasons", []),
                "normalization_differences": differences,
                "predictions": predictions,
                "ground_truth": ground_truth,
                "results": results,
                "pair_diagnostics": pair_diagnostics(
                    predictions,
                    ground_truth,
                ),
            })

    return groups


def summarize_groups(groups, selected_fields):
    category_counts = Counter(
        group["category"] for group in groups
    )

    per_field = {}

    for field_name in selected_fields:
        field_groups = [
            group
            for group in groups
            if group["field_name"] == field_name
        ]

        counts = Counter(
            group["category"] for group in field_groups
        )

        per_field[field_name] = {
            "groups": len(field_groups),
            "prediction_count": sum(
                group["prediction_count"]
                for group in field_groups
            ),
            "ground_truth_count": sum(
                group["ground_truth_count"]
                for group in field_groups
            ),
            "category_counts": {
                category: counts.get(category, 0)
                for category in CATEGORIES
            },
            "normalization_difference_count": sum(
                len(group["normalization_differences"])
                for group in field_groups
            ),
            "localization_excluded_groups": sum(
                group["localization_excluded"]
                for group in field_groups
            ),
        }

    metrics = {}

    for metric in METRIC_NAMES:
        field_metrics = {}

        for field_name in selected_fields:
            counts = Counter()
            excluded_gt = 0
            excluded_predictions = 0
            excluded_groups = 0

            for group in groups:
                if group["field_name"] != field_name:
                    continue

                result = group["results"][metric]

                if result["excluded"]:
                    excluded_groups += 1

                    excluded_gt += result[
                        "excluded_ground_truth_count"
                    ]

                    excluded_predictions += result[
                        "excluded_prediction_count"
                    ]

                    continue

                counts.update({
                    key: result["metrics"][key]
                    for key in ("tp", "fp", "fn")
                })

            field_metrics[field_name] = {
                **calculate_metrics(
                    counts["tp"],
                    counts["fp"],
                    counts["fn"],
                ),
                "excluded_groups": excluded_groups,
                "excluded_ground_truth_count": excluded_gt,
                "excluded_prediction_count": (
                    excluded_predictions
                ),
            }

        metrics[metric] = {
            "per_field": field_metrics,
            "micro_average": calculate_metrics(
                sum(
                    item["tp"]
                    for item in field_metrics.values()
                ),
                sum(
                    item["fp"]
                    for item in field_metrics.values()
                ),
                sum(
                    item["fn"]
                    for item in field_metrics.values()
                ),
            ),
        }

    return {
        "total_document_field_groups": len(groups),
        "category_counts": {
            category: category_counts.get(category, 0)
            for category in CATEGORIES
        },
        "per_field": per_field,
        "metrics": metrics,
        "normalization_difference_count": sum(
            len(group["normalization_differences"])
            for group in groups
        ),
        "localization_excluded_groups": sum(
            group["localization_excluded"]
            for group in groups
        ),
    }


def verify_reconciliation(analysis, evaluation):
    require(
        analysis["total_document_field_groups"]
        == (
            evaluation["documents_evaluated"]
            * len(evaluation["selected_fields"])
        ),
        "Document-field group count mismatch",
    )

    require(
        sum(analysis["category_counts"].values())
        == analysis["total_document_field_groups"],
        "Failure categories do not partition groups",
    )

    checks = 0

    for metric in METRIC_NAMES:
        for field_name in evaluation["selected_fields"]:
            actual = analysis["metrics"][metric][
                "per_field"
            ][field_name]

            expected = evaluation["metrics"][metric][
                "per_field"
            ][field_name]

            for key in ("tp", "fp", "fn"):
                require(
                    actual[key] == expected[key],
                    f"Metric reconciliation failed: "
                    f"{metric}/{field_name}/{key}",
                )

                checks += 1

            exclusions = evaluation["metrics"][metric][
                "exclusions"
            ]["per_field"][field_name]

            for actual_key, expected_key in (
                ("excluded_groups", "document_field_groups"),
                ("excluded_ground_truth_count",
                 "ground_truth_count"),
                ("excluded_prediction_count",
                 "prediction_count"),
            ):
                require(
                    actual[actual_key]
                    == exclusions[expected_key],
                    "Exclusion reconciliation failed",
                )

                checks += 1

        for key in ("tp", "fp", "fn"):
            require(
                analysis["metrics"][metric][
                    "micro_average"
                ][key]
                == evaluation["metrics"][metric][
                    "micro_average"
                ][key],
                "Micro-average reconciliation failed",
            )

            checks += 1

    for field_name in evaluation["selected_fields"]:
        field = analysis["per_field"][field_name]

        require(
            field["normalization_difference_count"]
            == evaluation[
                "stored_normalization_difference_counts"
            ].get(field_name, 0),
            "Normalization reconciliation failed",
        )

        checks += 1

    return checks


def select_review_cases(groups, max_cases=24):
    require(
        type(max_cases) is int and max_cases > 0,
        "Invalid review sample size",
    )

    selected = []
    selected_ids = set()

    def add_case(group):
        case_id = group["case_id"]

        if (
            len(selected) < max_cases
            and case_id not in selected_ids
        ):
            selected.append(group)
            selected_ids.add(case_id)

    ordered = sorted(
        groups,
        key=lambda group: group["case_id"],
    )

    for group in ordered:
        if group["normalization_differences"]:
            add_case(group)

    buckets = defaultdict(list)

    for group in ordered:
        if group["category"] in REVIEW_CATEGORIES:
            key = (
                group["field_name"],
                group["category"],
            )

            buckets[key].append(group)

    field_names = sorted({
        group["field_name"]
        for group in ordered
    })

    for category in REVIEW_CATEGORIES:
        for field_name in field_names:
            candidates = buckets.get(
                (field_name, category),
                [],
            )

            if candidates:
                add_case(candidates[0])

    for group in ordered:
        if group["category"] in REVIEW_CATEGORIES:
            add_case(group)

    return selected


def write_review_template(path, selected_cases):
    columns = [
        "case_id",
        "document_id",
        "field_name",
        "observed_category",
        "review_status",
        "root_cause",
        "secondary_cause",
        "ocr_value_available",
        "evidence_notes",
        "proposed_improvement",
    ]

    with Path(path).open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        for case in selected_cases:
            writer.writerow({
                "case_id": case["case_id"],
                "document_id": case["document_id"],
                "field_name": case["field_name"],
                "observed_category": case["category"],
                "review_status": "pending",
                "root_cause": "",
                "secondary_cause": "",
                "ocr_value_available": "",
                "evidence_notes": "",
                "proposed_improvement": "",
            })


def load_verified_inputs():
    context = load_frozen_context()

    evaluation = load_json(
        EVALUATION_DIR / "summary.json"
    )

    details_path = (
        EVALUATION_DIR / "matching_details.json"
    )

    require(
        evaluation["evaluation_passed"] is True,
        "Source evaluation did not pass",
    )

    require(
        evaluation["metric_accounting_passed"] is True,
        "Source metric accounting did not pass",
    )

    require(
        evaluation["dataset_split"] == "development"
        and evaluation["method"] == "baseline",
        "Unexpected source evaluation",
    )

    require(
        evaluation["test_annotations_accessed"] is False,
        "Source evaluation accessed held-out annotations",
    )

    require(
        evaluation["split_sha256"]
        == context["split_sha256"],
        "Evaluation split checksum mismatch",
    )

    require(
        evaluation["field_config_sha256"]
        == context["field_config_sha256"],
        "Evaluation field configuration mismatch",
    )

    require(
        sha256_file(details_path)
        == evaluation["matching_details_sha256"],
        "Matching details checksum mismatch",
    )

    require(
        sha256_file(PREDICTION_PATH)
        == evaluation["prediction_sha256"],
        "Baseline prediction checksum mismatch",
    )

    details = load_json(details_path)

    require(
        details["dataset_split"] == "development"
        and details["method"] == "baseline",
        "Unexpected matching details provenance",
    )

    require(
        details["prediction_sha256"]
        == evaluation["prediction_sha256"],
        "Matching details prediction hash mismatch",
    )

    require(
        details["run_id"] == evaluation["run_id"],
        "Evaluation run ID mismatch",
    )

    document_ids = [
        document["document_id"]
        for document in details["documents"]
    ]

    require(
        len(document_ids) == 200
        and len(set(document_ids)) == 200,
        "Incomplete or duplicate evaluation documents",
    )

    require(
        set(document_ids)
        == set(context["split"]["development"]),
        "Evaluation document coverage mismatch",
    )

    require(
        not set(document_ids)
        & set(context["split"]["test"]),
        "Held-out document detected",
    )

    require(
        set(evaluation["selected_fields"])
        == set(context["selected_fields"]),
        "Selected field coverage mismatch",
    )

    return evaluation, details


def run_analysis(run_id, max_cases):
    validate_run_id(run_id)

    output_dir = OUTPUT_ROOT / run_id

    require(
        not output_dir.exists(),
        "Failure analysis run already exists",
    )

    started_at = timestamp()
    fingerprints_before = source_fingerprints()

    evaluation, details = load_verified_inputs()

    selected_fields = evaluation["selected_fields"]

    groups = analyze_documents(
        details["documents"],
        selected_fields,
    )

    analysis = summarize_groups(
        groups,
        selected_fields,
    )

    checks = verify_reconciliation(
        analysis,
        evaluation,
    )

    review_cases = select_review_cases(
        groups,
        max_cases=max_cases,
    )

    require(
        source_fingerprints() == fingerprints_before,
        "Source files changed during failure analysis",
    )

    summary = {
        "run_id": run_id,
        "dataset_split": "development",
        "method": "baseline",
        "started_at_utc": started_at,
        "finished_at_utc": timestamp(),
        "source_evaluation_run_id": evaluation["run_id"],
        "documents_analyzed": 200,
        "selected_fields": selected_fields,
        "prediction_count": evaluation["prediction_count"],
        "ground_truth_count": evaluation["ground_truth_count"],
        **analysis,
        "review_cases_selected": len(review_cases),
        "review_category_counts": dict(Counter(
            case["category"]
            for case in review_cases
        )),
        "review_field_counts": dict(Counter(
            case["field_name"]
            for case in review_cases
        )),
        "reconciliation_checks_passed": checks,
        "metric_reconciliation_passed": True,
        "source_fingerprints": fingerprints_before,
        "source_files_unchanged": True,
        "original_annotation_files_accessed": False,
        "test_annotations_accessed": False,
        "ocr_rerun": False,
        "baseline_predictions_modified": False,
        "root_causes_manually_verified": False,
        "analysis_passed": True,
    }

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_dir = Path(tempfile.mkdtemp(
        prefix=".failure_analysis_",
        dir=output_dir.parent,
    ))

    try:
        save_json(
            temporary_dir / "failure_details.json",
            {
                "run_id": run_id,
                "groups": groups,
            },
        )

        save_json(
            temporary_dir / "review_cases.json",
            {
                "run_id": run_id,
                "cases": review_cases,
            },
        )

        write_review_template(
            temporary_dir / "manual_review.csv",
            review_cases,
        )

        summary["failure_details_sha256"] = sha256_file(
            temporary_dir / "failure_details.json"
        )

        summary["review_cases_sha256"] = sha256_file(
            temporary_dir / "review_cases.json"
        )

        save_json(
            temporary_dir / "summary.json",
            summary,
        )

        require(
            not output_dir.exists(),
            "Output directory already exists",
        )

        temporary_dir.rename(output_dir)

    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)

    print("\nBASELINE FAILURE ANALYSIS")
    print("=" * 70)

    print("Documents analyzed:", 200)

    print(
        "Document-field groups:",
        analysis["total_document_field_groups"],
    )

    print("\nFAILURE CATEGORY COUNTS")

    for category, count in analysis[
        "category_counts"
    ].items():
        print(f"{category:<36} {count:>6}")

    print("\nPER-FIELD FAILURE COUNTS")

    for field_name, field in analysis["per_field"].items():
        print(f"\n{field_name}")

        for category, count in field[
            "category_counts"
        ].items():
            if count:
                print(f"  {category:<34} {count:>6}")

    print(
        "\nNormalization differences:",
        analysis["normalization_difference_count"],
    )

    print(
        "Localization excluded groups:",
        analysis["localization_excluded_groups"],
    )

    print("Review cases selected:", len(review_cases))
    print("Reconciliation checks passed:", checks)
    print("Source files unchanged: True")
    print("Test annotations accessed: False")
    print("Analysis passed: True")
    print("Reports saved to:", output_dir)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze development baseline failures"
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--max-review-cases",
        type=int,
        default=24,
    )

    args = parser.parse_args()

    try:
        run_analysis(
            args.run_id,
            args.max_review_cases,
        )

        return 0

    except KeyboardInterrupt:
        print("\nAnalysis interrupted", file=sys.stderr)
        return 130

    except Exception as error:
        print(
            f"FAILURE ANALYSIS FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
