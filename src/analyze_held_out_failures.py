
"""Retrospective failure analysis of finalized held-out predictions.

Uses existing matching reports without rerunning OCR, modifying
predictions, loading original annotations, or tuning the pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from held_out_evaluation_guard import HeldOutEvaluationGuard

from compare_held_out import load_verified_inputs


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_ROOT = (
    ROOT
    / "reports/evaluation/test/held_out_evaluation_v1"
)

OUTPUT_ROOT = ROOT / "reports/failure_analysis"

METHODS = ("baseline", "improved")

METRICS = ("text", "localization", "joint")

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

EXPECTED_DOCUMENT_COUNT = 150

EXPECTED_COUNTS = {
    "baseline": {
        "text": (208, 128, 286),
        "localization": (170, 166, 324),
        "joint": (150, 186, 344),
    },
    "improved": {
        "text": (252, 218, 242),
        "localization": (249, 221, 245),
        "joint": (225, 245, 269),
    },
}

CASE_QUOTAS = {
    "purchase_order": 3,
    "invoice_date": 2,
    "invoice_number": 2,
    "total_amount": 2,
    "amount_due": 2,
}


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, payload):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def save_csv(path, rows):

    require(bool(rows), f"No rows for {path.name}")

    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)


def calculate_metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# Matching report validation
# ============================================================


def validate_matching_result(group, metric):

    predictions = group["predictions"]

    ground_truth = group["ground_truth"]

    result = group["results"][metric]

    require(
        result["excluded"] is False,
        "Unexpected excluded held-out field group.",
    )

    values = result["metrics"]

    matches = result["matches"]

    unmatched_predictions = result[
        "unmatched_prediction_indices"
    ]

    unmatched_ground_truth = result[
        "unmatched_ground_truth_indices"
    ]

    matched_predictions = [
        match["prediction_index"]
        for match in matches
    ]

    matched_ground_truth = [
        match["ground_truth_index"]
        for match in matches
    ]

    prediction_indices = (
        matched_predictions + unmatched_predictions
    )

    ground_truth_indices = (
        matched_ground_truth + unmatched_ground_truth
    )

    require(
        all(type(index) is int for index in prediction_indices),
        "Invalid prediction index type.",
    )

    require(
        all(type(index) is int for index in ground_truth_indices),
        "Invalid ground-truth index type.",
    )

    require(
        sorted(prediction_indices)
        == list(range(len(predictions))),
        "Prediction matching partition mismatch.",
    )

    require(
        sorted(ground_truth_indices)
        == list(range(len(ground_truth))),
        "Ground-truth matching partition mismatch.",
    )

    require(
        values["tp"] == len(matches),
        "True-positive accounting mismatch.",
    )

    require(
        values["fp"] == len(unmatched_predictions),
        "False-positive accounting mismatch.",
    )

    require(
        values["fn"] == len(unmatched_ground_truth),
        "False-negative accounting mismatch.",
    )

    require(
        values["prediction_support"] == len(predictions),
        "Prediction support mismatch.",
    )

    require(
        values["ground_truth_support"] == len(ground_truth),
        "Ground-truth support mismatch.",
    )

    for match in matches:

        if metric in ("text", "joint"):

            require(
                match["text_match"] is True,
                "Invalid text match.",
            )

        if metric in ("localization", "joint"):

            require(
                match["iou"] >= 0.5,
                "Invalid localization match.",
            )


def load_matching_documents(method, expected_ids):

    path = (
        EVALUATION_ROOT
        / f"{method}_matching_details.json"
    )

    payload = load_json(path)

    require(
        payload["dataset_split"] == "test",
        f"Unexpected split: {method}",
    )

    require(
        payload["method"] == method,
        f"Unexpected method: {method}",
    )

    require(
        payload["document_count"]
        == EXPECTED_DOCUMENT_COUNT,
        f"Unexpected document count: {method}",
    )

    require(
        payload["iou_threshold"] == 0.5,
        "Unexpected IoU threshold.",
    )

    require(
        set(payload["selected_fields"]) == set(FIELDS),
        "Unexpected selected fields.",
    )

    records = payload["document_details"]

    ids = [
        document["document_id"]
        for document in records
    ]

    require(
        len(ids) == len(set(ids))
        == EXPECTED_DOCUMENT_COUNT,
        f"Duplicate or missing documents: {method}",
    )

    require(
        set(ids) == expected_ids,
        f"Unexpected held-out coverage: {method}",
    )

    documents = {
        document["document_id"]: document
        for document in records
    }

    totals = {
        metric: Counter()
        for metric in METRICS
    }

    for document in documents.values():

        require(
            set(document["fields"]) == set(FIELDS),
            "Document field inventory mismatch.",
        )

        for group in document["fields"].values():

            for metric in METRICS:

                validate_matching_result(group, metric)

                values = group["results"][metric]["metrics"]

                for key in ("tp", "fp", "fn"):

                    totals[metric][key] += values[key]

    for metric in METRICS:

        actual = tuple(
            totals[metric][key]
            for key in ("tp", "fp", "fn")
        )

        require(
            actual == EXPECTED_COUNTS[method][metric],
            f"Finalized metric mismatch: {method}/{metric}",
        )

    return documents


# ============================================================
# Observable failure categories
# ============================================================


def matched_ground_truth_indices(group, metric):

    return {
        match["ground_truth_index"]
        for match in group["results"][metric]["matches"]
    }


def matched_prediction_indices(group, metric):

    return {
        match["prediction_index"]
        for match in group["results"][metric]["matches"]
    }


def classify_unmatched_ground_truth(group, index):

    if not group["predictions"]:

        return "missing_field_prediction"

    text_matched = index in matched_ground_truth_indices(
        group, "text"
    )

    location_matched = index in matched_ground_truth_indices(
        group, "localization"
    )

    if text_matched and location_matched:

        return "separate_text_and_location_matches"

    if text_matched:

        return "text_match_without_joint_match"

    if location_matched:

        return "location_match_without_joint_match"

    return "neither_text_nor_location_matched"


def classify_unmatched_prediction(group, index):

    if not group["ground_truth"]:

        return "prediction_without_reference_field"

    text_matched = index in matched_prediction_indices(
        group, "text"
    )

    location_matched = index in matched_prediction_indices(
        group, "localization"
    )

    if text_matched and location_matched:

        return "separate_text_and_location_matches"

    if text_matched:

        return "text_match_without_joint_match"

    if location_matched:

        return "location_match_without_joint_match"

    return "unmatched_prediction"


def build_failure_records(documents):

    failures = []

    for document_id, document in sorted(documents.items()):

        for field in FIELDS:

            group = document["fields"][field]

            joint = group["results"]["joint"]

            for index in joint[
                "unmatched_ground_truth_indices"
            ]:

                occurrence = group["ground_truth"][index]

                failures.append({
                    "document_id": document_id,
                    "field_name": field,
                    "error_type": "false_negative",
                    "occurrence_index": index,
                    "occurrence_id": occurrence[
                        "occurrence_id"
                    ],
                    "observed_category": (
                        classify_unmatched_ground_truth(
                            group, index
                        )
                    ),
                    "raw_text": occurrence["raw_text"],
                    "bbox": occurrence["bbox"],
                })

            for index in joint[
                "unmatched_prediction_indices"
            ]:

                occurrence = group["predictions"][index]

                failures.append({
                    "document_id": document_id,
                    "field_name": field,
                    "error_type": "false_positive",
                    "occurrence_index": index,
                    "occurrence_id": (
                        f"{document_id}:{field}:pred:{index}"
                    ),
                    "observed_category": (
                        classify_unmatched_prediction(
                            group, index
                        )
                    ),
                    "raw_text": occurrence["raw_text"],
                    "bbox": occurrence["bbox"],
                })

    return failures


# ============================================================
# Document and field comparisons
# ============================================================


def group_counts(group, metric="joint"):

    values = group["results"][metric]["metrics"]

    return {
        key: values[key]
        for key in ("tp", "fp", "fn")
    }


def document_counts(document, metric="joint"):

    totals = Counter()

    for group in document["fields"].values():

        totals.update(group_counts(group, metric))

    return {
        key: totals[key]
        for key in ("tp", "fp", "fn")
    }


def comparison_row(baseline, improved):

    old = calculate_metrics(**baseline)

    new = calculate_metrics(**improved)

    old_errors = old["fp"] + old["fn"]

    new_errors = new["fp"] + new["fn"]

    return {
        "baseline_tp": old["tp"],
        "baseline_fp": old["fp"],
        "baseline_fn": old["fn"],
        "improved_tp": new["tp"],
        "improved_fp": new["fp"],
        "improved_fn": new["fn"],
        "baseline_f1_percent": round(
            old["f1"] * 100, 6
        ),
        "improved_f1_percent": round(
            new["f1"] * 100, 6
        ),
        "delta_f1_pp": round(
            (new["f1"] - old["f1"]) * 100, 6
        ),
        "delta_tp": new["tp"] - old["tp"],
        "delta_fp": new["fp"] - old["fp"],
        "delta_fn": new["fn"] - old["fn"],
        "baseline_errors": old_errors,
        "improved_errors": new_errors,
        "delta_errors": new_errors - old_errors,
    }


def build_document_comparison(baseline, improved):

    rows = []

    for document_id in sorted(baseline):

        row = comparison_row(
            document_counts(baseline[document_id]),
            document_counts(improved[document_id]),
        )

        delta = row["delta_f1_pp"]

        rows.append({
            "document_id": document_id,
            **row,
            "direction": (
                "improved"
                if delta > 0
                else "regressed"
                if delta < 0
                else "unchanged"
            ),
        })

    return rows


def build_field_summary(baseline, improved):

    rows = []

    for field in FIELDS:

        for metric in METRICS:

            old = Counter()

            new = Counter()

            for document_id in baseline:

                old.update(
                    group_counts(
                        baseline[document_id]["fields"][field],
                        metric,
                    )
                )

                new.update(
                    group_counts(
                        improved[document_id]["fields"][field],
                        metric,
                    )
                )

            rows.append({
                "field_name": field,
                "metric": metric,
                **comparison_row(
                    {
                        key: old[key]
                        for key in ("tp", "fp", "fn")
                    },
                    {
                        key: new[key]
                        for key in ("tp", "fp", "fn")
                    },
                ),
            })

    return rows


def verify_comparable_ground_truth(baseline, improved):

    total = 0

    for document_id in baseline:

        for field in FIELDS:

            old = baseline[document_id]["fields"][field]

            new = improved[document_id]["fields"][field]

            require(
                old["ground_truth"] == new["ground_truth"],
                f"Ground truth differs: {document_id}/{field}",
            )

            total += len(old["ground_truth"])

    require(
        total == 494,
        "Unexpected ground-truth occurrence count.",
    )


# ============================================================
# Deterministic qualitative case selection
# ============================================================


def build_case_pool(baseline, improved, failures):

    pool = []

    for failure in failures:

        document_id = failure["document_id"]

        field = failure["field_name"]

        old = baseline[document_id]["fields"][field]

        new = improved[document_id]["fields"][field]

        comparison = comparison_row(
            group_counts(old),
            group_counts(new),
        )

        regression = (
            comparison["delta_f1_pp"] < 0
            or comparison["delta_errors"] > 0
        )

        pool.append({
            **failure,
            **comparison,
            "regression_group": regression,
            "selection_priority": (
                0 if regression else 1
            ),
        })

    return sorted(
        pool,
        key=lambda item: (
            item["selection_priority"],
            item["delta_f1_pp"],
            -item["delta_errors"],
            -item["improved_errors"],
            item["document_id"],
            item["field_name"],
            item["error_type"],
            item["occurrence_index"],
        ),
    )


def select_cases(pool):

    selected = []

    used_groups = set()

    used_documents = set()

    used_categories = set()

    def choose(candidates, reason):

        available = [
            case
            for case in candidates
            if (
                case["document_id"],
                case["field_name"],
            ) not in used_groups
        ]

        require(
            bool(available),
            f"Insufficient cases: {reason}",
        )

        # Prefer distinct documents and observable failure types.
        available.sort(
            key=lambda case: (
                case["document_id"] in used_documents,
                (
                    case["error_type"],
                    case["observed_category"],
                ) in used_categories,
                case["selection_priority"],
                case["delta_f1_pp"],
                -case["delta_errors"],
                case["document_id"],
                case["occurrence_index"],
            )
        )

        case = dict(available[0])

        case["case_id"] = (
            f"HOF-{len(selected) + 1:03d}"
        )

        case["selection_reason"] = reason

        selected.append(case)

        used_groups.add((
            case["document_id"],
            case["field_name"],
        ))

        used_documents.add(case["document_id"])

        used_categories.add((
            case["error_type"],
            case["observed_category"],
        ))

    for field, quota in CASE_QUOTAS.items():

        candidates = [
            case
            for case in pool
            if case["field_name"] == field
        ]

        for _ in range(quota):

            choose(candidates, f"field_quota:{field}")

    regression_candidates = [
        case
        for case in pool
        if case["regression_group"]
        and (
            case["document_id"],
            case["field_name"],
        ) not in used_groups
    ]

    if regression_candidates:

        choose(
            regression_candidates,
            "additional_regression",
        )

    else:

        choose(
            pool,
            "additional_persistent_failure",
        )

    require(
        len(selected) == 12,
        "Unexpected selected case count.",
    )

    return selected


def case_csv_rows(cases):

    return [
        {
            "case_id": case["case_id"],
            "document_id": case["document_id"],
            "field_name": case["field_name"],
            "error_type": case["error_type"],
            "observed_category": case["observed_category"],
            "occurrence_index": case["occurrence_index"],
            "raw_text": case["raw_text"],
            "bbox": json.dumps(case["bbox"]),
            "baseline_f1_percent": case[
                "baseline_f1_percent"
            ],
            "improved_f1_percent": case[
                "improved_f1_percent"
            ],
            "delta_f1_pp": case["delta_f1_pp"],
            "selection_reason": case["selection_reason"],
        }
        for case in cases
    ]


def manual_review_rows(cases):

    return [
        {
            "case_id": case["case_id"],
            "document_id": case["document_id"],
            "field_name": case["field_name"],
            "error_type": case["error_type"],
            "observed_category": case["observed_category"],
            "review_status": "pending",
            "root_cause": "",
            "secondary_cause": "",
            "ocr_value_available": "",
            "evidence_notes": "",
            "proposed_improvement": "",
        }
        for case in cases
    ]


# ============================================================
# Human-readable report
# ============================================================


def build_markdown(summary, field_rows, cases):

    lines = [
        "# Final Held-out Failure Analysis",
        "",
        "## Scope",
        "",
        "- Held-out documents: 150",
        "- Document-field groups: 750",
        "- Ground-truth occurrences: 494",
        "- Joint IoU threshold: 0.50",
        "- Analysis is retrospective; no pipeline tuning.",
        "",
        "## Joint extraction errors",
        "",
        "| Method | TP | FP | FN | Total error occurrences |",
        "|---|---:|---:|---:|---:|",
        "| Baseline | 150 | 186 | 344 | 530 |",
        "| Improved | 225 | 245 | 269 | 514 |",
        "",
        "The improved method recovers 75 additional true positives "
        "and reduces false negatives by 75, while adding 59 false "
        "positives.",
        "",
        "## Document-level joint F1 comparison",
        "",
    ]

    for direction, count in sorted(
        summary["document_directions"].items()
    ):

        lines.append(f"- {direction}: {count}")

    lines.extend([
        "",
        "## Observable improved failure categories",
        "",
        "| Error type | Observed category | Count |",
        "|---|---|---:|",
    ])

    for row in summary["failure_category_counts"]:

        lines.append(
            f"| {row['error_type']} "
            f"| {row['observed_category']} "
            f"| {row['count']} |"
        )

    lines.extend([
        "",
        "## Per-field joint performance",
        "",
        "| Field | Baseline F1 | Improved F1 | Delta (pp) "
        "| Improved FP | Improved FN |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for row in field_rows:

        if row["metric"] != "joint":

            continue

        lines.append(
            f"| {row['field_name']} "
            f"| {row['baseline_f1_percent']:.2f}% "
            f"| {row['improved_f1_percent']:.2f}% "
            f"| {row['delta_f1_pp']:+.2f} "
            f"| {row['improved_fp']} "
            f"| {row['improved_fn']} |"
        )

    lines.extend([
        "",
        "## Selected qualitative cases",
        "",
        "| Case | Document | Field | Error | Observed category |",
        "|---|---|---|---|---|",
    ])

    for case in cases:

        lines.append(
            f"| {case['case_id']} "
            f"| {case['document_id']} "
            f"| {case['field_name']} "
            f"| {case['error_type']} "
            f"| {case['observed_category']} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
        "- False positives and false negatives are matching "
        "outcomes, not necessarily distinct underlying mistakes.",
        "- Independent text and localization matching can produce "
        "different assignments.",
        "- An unannotated prediction is not automatically an "
        "incorrect real-world field.",
        "- Observable categories do not establish root causes.",
        "- The 12 selected cases are purposive diagnostic examples.",
        "- Qualitative review is pending.",
        "- Future improvements must be evaluated on fresh data.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# Main analysis runner
# ============================================================


def run_analysis(run_id):

    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid run ID.",
    )

    output = OUTPUT_ROOT / run_id

    require(
        not output.exists(),
        f"Analysis output already exists: {output}",
    )

    manifest, _, _, protected = load_verified_inputs()

    authorization = HeldOutEvaluationGuard().verify()

    expected_ids = set(authorization["document_ids"])

    baseline = load_matching_documents(
        "baseline", expected_ids
    )

    improved = load_matching_documents(
        "improved", expected_ids
    )

    verify_comparable_ground_truth(baseline, improved)

    document_rows = build_document_comparison(
        baseline, improved
    )

    field_rows = build_field_summary(
        baseline, improved
    )

    baseline_failures = build_failure_records(baseline)

    improved_failures = build_failure_records(improved)

    require(
        len(baseline_failures) == 530,
        "Unexpected baseline joint error count.",
    )

    require(
        len(improved_failures) == 514,
        "Unexpected improved joint error count.",
    )

    improved_error_types = Counter(
        row["error_type"]
        for row in improved_failures
    )

    require(
        improved_error_types["false_positive"] == 245,
        "Improved false-positive mismatch.",
    )

    require(
        improved_error_types["false_negative"] == 269,
        "Improved false-negative mismatch.",
    )

    require(
        len(document_rows) == 150,
        "Document comparison count mismatch.",
    )

    require(
        len(field_rows) == 15,
        "Field comparison count mismatch.",
    )

    category_counts = Counter(
        (
            row["error_type"],
            row["observed_category"],
        )
        for row in improved_failures
    )

    category_rows = [
        {
            "error_type": error_type,
            "observed_category": category,
            "count": count,
        }
        for (error_type, category), count
        in sorted(category_counts.items())
    ]

    pool = build_case_pool(
        baseline,
        improved,
        improved_failures,
    )

    cases = select_cases(pool)

    directions = Counter(
        row["direction"]
        for row in document_rows
    )

    summary = {
        "schema_version": "1.0",
        "run_id": run_id,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_run_id": manifest["run_id"],
        "dataset_split": "test",
        "document_count": 150,
        "document_field_group_count": 750,
        "ground_truth_count": 494,
        "iou_threshold": 0.5,
        "baseline_joint_error_count": 530,
        "improved_joint_error_count": 514,
        "improved_false_positives": 245,
        "improved_false_negatives": 269,
        "document_directions": dict(directions),
        "failure_category_counts": category_rows,
        "selected_case_count": len(cases),
        "selected_document_count": len({
            case["document_id"]
            for case in cases
        }),
        "qualitative_review_completed": False,
        "root_causes_verified": False,
        "selection_is_representative": False,
        "new_annotation_access": False,
        "ocr_rerun": False,
        "prediction_tuning_performed": False,
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): digest
            for path, digest in protected.items()
        },
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:

        save_csv(
            temporary / "document_comparison.csv",
            document_rows,
        )

        save_csv(
            temporary / "field_failure_summary.csv",
            field_rows,
        )

        save_csv(
            temporary / "failure_category_counts.csv",
            category_rows,
        )

        save_csv(
            temporary / "selected_failure_cases.csv",
            case_csv_rows(cases),
        )

        save_csv(
            temporary / "manual_review.csv",
            manual_review_rows(cases),
        )

        save_json(
            temporary / "selected_failure_cases.json",
            cases,
        )

        save_json(
            temporary / "failure_occurrences.json",
            {
                "baseline": baseline_failures,
                "improved": improved_failures,
            },
        )

        (
            temporary / "failure_analysis.md"
        ).write_text(
            build_markdown(summary, field_rows, cases),
            encoding="utf-8",
        )

        for path, expected_hash in protected.items():

            require(
                sha256_file(path) == expected_hash,
                f"Protected input changed: {path}",
            )

        HeldOutEvaluationGuard().verify()

        summary["inputs_unchanged"] = True

        summary["analysis_completed"] = True

        summary["output_sha256"] = {
            path.name: sha256_file(path)
            for path in sorted(temporary.iterdir())
        }

        save_json(
            temporary / "summary.json",
            summary,
        )

        require(
            not output.exists(),
            "Output appeared during analysis.",
        )

        temporary.rename(output)

    except BaseException:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

        raise

    print("FINAL HELD-OUT FAILURE ANALYSIS")
    print("=" * 65)

    print("Documents:", len(document_rows))
    print("Document-field groups: 750")
    print("Ground-truth occurrences: 494")

    print("\nJoint error occurrences")
    print("Baseline:", len(baseline_failures))
    print("Improved:", len(improved_failures))

    print("\nDocument-level joint F1 directions")

    for direction, count in sorted(directions.items()):

        print(f"{direction}: {count}")

    print("\nImproved failure categories")

    for row in category_rows:

        print(
            row["error_type"],
            row["observed_category"],
            row["count"],
        )

    print("\nSelected qualitative cases:", len(cases))

    print(
        "Unique selected documents:",
        summary["selected_document_count"],
    )

    print("\nPASS: Matching index accounting")
    print("PASS: Finalized metric accounting")
    print("PASS: Comparable ground truth")
    print("PASS: Protected inputs unchanged")
    print("PASS: No new annotation access")
    print("PASS: No OCR rerun")
    print("PASS: No prediction tuning")

    print(f"\nOutput: {output}")

    print("\nQUANTITATIVE FAILURE ANALYSIS: PASSED")

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    try:

        run_analysis(args.run_id)

    except Exception as exc:

        parser.exit(
            2,
            f"FAILURE ANALYSIS FAILED: {exc}\n",
        )


if __name__ == "__main__":

    main()
