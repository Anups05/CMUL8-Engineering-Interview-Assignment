
"""Compare three extraction methods on the frozen review subset."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = ROOT / "reports/human_review"

METHODS = (
    "baseline",
    "improved",
    "human_reviewed",
)

METRICS = (
    "text",
    "localization",
    "joint",
)

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

SCORES = (
    "precision",
    "recall",
    "f1",
)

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
    "human_reviewed": (
        ROOT
        / "artifacts/label_studio/reviewed"
        / "human_review_dev_v1/predictions.json"
    ),
}

EXPECTED_PREDICTION_COUNTS = {
    "baseline": 30,
    "improved": 47,
    "human_reviewed": 67,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def snapshot(paths):
    return {
        str(Path(path).resolve()): sha256_file(path)
        for path in paths
    }


def validate_run_id(run_id):

    require(
        isinstance(run_id, str)
        and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid run ID",
    )


def relative_change(before, after):

    if before == 0:
        return None

    return (after - before) / before * 100


def error_reduction(before, after):

    if before == 0:
        return None

    return (before - after) / before * 100


def percentage_point_change(before, after):

    return (after - before) * 100


def direction(before, after):

    if math.isclose(
        before,
        after,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        return "unchanged"

    return (
        "improved"
        if after > before
        else "regressed"
    )


def verify_scores(counts):

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    for value in (tp, fp, fn):
        require(
            type(value) is int and value >= 0,
            "Invalid metric count",
        )

    expected = {
        "precision": (
            tp / (tp + fp)
            if tp + fp else 0.0
        ),
        "recall": (
            tp / (tp + fn)
            if tp + fn else 0.0
        ),
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),
    }

    for key, value in expected.items():

        require(
            math.isclose(
                counts[key],
                value,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ),
            f"Invalid calculated {key}",
        )


def load_verified_evaluation(evaluation_dir):

    manifest_path = (
        evaluation_dir / "evaluation_manifest.json"
    )

    manifest = load_json(manifest_path)

    require(
        manifest["dataset_split"] == "development",
        "Only development comparisons are allowed",
    )

    require(
        manifest["document_count"] == 20,
        "Unexpected document count",
    )

    require(
        len(manifest["document_ids"]) == 20
        and len(set(manifest["document_ids"])) == 20,
        "Invalid document coverage",
    )

    require(
        manifest["ground_truth_count"] == 62,
        "Unexpected ground-truth count",
    )

    require(
        set(manifest["methods"]) == set(METHODS),
        "Unexpected method set",
    )

    required_true = (
        "evaluation_passed",
        "metric_accounting_passed",
        "identical_document_coverage",
        "identical_ground_truth_support",
        "annotations_unchanged",
        "source_files_unchanged",
        "protected_inputs_unchanged",
        "original_annotations_used",
    )

    for key in required_true:
        require(
            manifest[key] is True,
            f"Evaluation integrity failed: {key}",
        )

    require(
        manifest["test_annotations_accessed"] is False,
        "Held-out annotations accessed",
    )

    require(
        manifest[
            "human_reviewed_predictions_used_as_ground_truth"
        ] is False,
        "Invalid ground-truth source",
    )

    expected_files = {
        f"{method}_{suffix}.json"
        for method in METHODS
        for suffix in (
            "summary",
            "matching_details",
        )
    }

    require(
        set(manifest["report_sha256"]) == expected_files,
        "Unexpected evaluation report set",
    )

    for filename, expected_hash in (
        manifest["report_sha256"].items()
    ):

        require(
            sha256_file(
                evaluation_dir / filename
            ) == expected_hash,
            f"Report fingerprint mismatch: {filename}",
        )

    summaries = {}

    for method in METHODS:

        summary = load_json(
            evaluation_dir / f"{method}_summary.json"
        )

        require(
            summary["method"] == method,
            "Method mismatch",
        )

        require(
            summary["dataset_split"] == "development",
            "Invalid summary split",
        )

        require(
            summary["document_ids"]
            == manifest["document_ids"],
            "Document coverage mismatch",
        )

        require(
            summary["documents_evaluated"] == 20,
            "Incorrect document count",
        )

        require(
            summary["ground_truth_count"] == 62,
            "Ground-truth count mismatch",
        )

        require(
            summary["prediction_count"]
            == EXPECTED_PREDICTION_COUNTS[method],
            "Prediction count mismatch",
        )

        require(
            summary["prediction_sha256"]
            == manifest["prediction_sha256"][method],
            "Prediction fingerprint mismatch",
        )

        require(
            set(summary["selected_fields"]) == set(FIELDS),
            "Selected field mismatch",
        )

        require(
            summary["evaluation_passed"] is True,
            "Evaluation did not pass",
        )

        require(
            summary["test_annotations_accessed"] is False,
            "Held-out annotation access detected",
        )

        for metric in METRICS:

            result = summary["metrics"][metric]

            micro = result["micro_average"]
            macro = result["macro_average"]
            per_field = result["per_field"]
            exclusions = result["exclusions"]

            verify_scores(micro)

            require(
                set(per_field) == set(FIELDS),
                "Per-field coverage mismatch",
            )

            require(
                micro["tp"] + micro["fp"]
                + exclusions["prediction_count"]
                == summary["prediction_count"],
                "Prediction accounting mismatch",
            )

            require(
                micro["tp"] + micro["fn"]
                + exclusions["ground_truth_count"]
                == summary["ground_truth_count"],
                "Ground-truth accounting mismatch",
            )

            for counts in per_field.values():
                verify_scores(counts)

            for key in ("tp", "fp", "fn"):

                require(
                    micro[key] == sum(
                        item[key]
                        for item in per_field.values()
                    ),
                    "Micro aggregation mismatch",
                )

            require(
                macro["fields_included"] == len(FIELDS),
                "Macro field count mismatch",
            )

            for key in SCORES:

                expected = sum(
                    item[key]
                    for item in per_field.values()
                ) / len(FIELDS)

                require(
                    math.isclose(
                        macro[key],
                        expected,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    ),
                    "Macro aggregation mismatch",
                )

        summaries[method] = summary

    for metric in METRICS:

        supports = {
            summaries[method]["metrics"][metric]
            ["micro_average"]["ground_truth_support"]
            for method in METHODS
        }

        require(
            len(supports) == 1,
            "Unequal ground-truth support",
        )

        for field in FIELDS:

            supports = {
                summaries[method]["metrics"][metric]
                ["per_field"][field]["ground_truth_support"]
                for method in METHODS
            }

            require(
                len(supports) == 1,
                "Unequal per-field ground-truth support",
            )

    return manifest, summaries


def comparison_row(
    metric,
    scope,
    score,
    baseline,
    improved,
    human,
):

    return {
        "metric": metric,
        "scope": scope,
        "score": score,
        "baseline": baseline,
        "improved": improved,
        "human_reviewed": human,

        "improved_vs_baseline_pp":
            percentage_point_change(
                baseline, improved
            ),

        "human_vs_improved_pp":
            percentage_point_change(
                improved, human
            ),

        "human_vs_baseline_pp":
            percentage_point_change(
                baseline, human
            ),

        "human_vs_improved_relative_pct":
            relative_change(
                improved, human
            ),

        "improved_vs_baseline_direction":
            direction(
                baseline, improved
            ),

        "human_vs_improved_direction":
            direction(
                improved, human
            ),
    }


def build_aggregate_comparison(summaries):

    rows = []

    for metric in METRICS:

        for scope in (
            "micro_average",
            "macro_average",
        ):

            for score in SCORES:

                values = {
                    method: summaries[method]
                    ["metrics"][metric][scope][score]
                    for method in METHODS
                }

                rows.append(
                    comparison_row(
                        metric,
                        scope,
                        score,
                        values["baseline"],
                        values["improved"],
                        values["human_reviewed"],
                    )
                )

    require(
        len(rows) == 18,
        "Incorrect aggregate comparison row count",
    )

    return rows


def build_per_field_comparison(summaries):

    rows = []

    for metric in METRICS:

        for field in FIELDS:

            for score in SCORES:

                values = {
                    method: summaries[method]
                    ["metrics"][metric]
                    ["per_field"][field][score]
                    for method in METHODS
                }

                rows.append(
                    comparison_row(
                        metric,
                        field,
                        score,
                        values["baseline"],
                        values["improved"],
                        values["human_reviewed"],
                    )
                )

    require(
        len(rows) == 45,
        "Incorrect per-field comparison row count",
    )

    return rows


def build_error_analysis(summaries):

    rows = []

    for metric in METRICS:

        for scope in ("micro_average", *FIELDS):

            def get_counts(method):

                result = summaries[method][
                    "metrics"
                ][metric]

                if scope == "micro_average":
                    return result["micro_average"]

                return result["per_field"][scope]

            baseline = get_counts("baseline")
            improved = get_counts("improved")
            human = get_counts("human_reviewed")

            row = {
                "metric": metric,
                "scope": scope,
            }

            for name, counts in (
                ("baseline", baseline),
                ("improved", improved),
                ("human_reviewed", human),
            ):

                for key in ("tp", "fp", "fn"):
                    row[f"{name}_{key}"] = counts[key]

            row.update({
                "human_vs_improved_tp_change":
                    human["tp"] - improved["tp"],

                "human_vs_improved_fp_change":
                    human["fp"] - improved["fp"],

                "human_vs_improved_fn_change":
                    human["fn"] - improved["fn"],

                "fp_reduction_pct":
                    error_reduction(
                        improved["fp"],
                        human["fp"],
                    ),

                "fn_reduction_pct":
                    error_reduction(
                        improved["fn"],
                        human["fn"],
                    ),
            })

            rows.append(row)

    require(
        len(rows) == 18,
        "Incorrect error analysis row count",
    )

    return rows


def build_document_comparison(manifest):

    expected_ids = set(
        manifest["document_ids"]
    )

    records = {}

    for method, path in PREDICTION_PATHS.items():

        require(
            sha256_file(path)
            == manifest["prediction_sha256"][method],
            f"Prediction file changed: {method}",
        )

        predictions = load_json(path)

        indexed = {}

        for record in predictions:

            document_id = record["document_id"]

            require(
                document_id not in indexed,
                "Duplicate prediction document",
            )

            require(
                record["dataset_split"] == "development",
                "Non-development prediction detected",
            )

            require(
                record["method"] == method,
                "Prediction method mismatch",
            )

            indexed[document_id] = record

        require(
            expected_ids.issubset(indexed),
            "Missing review documents",
        )

        if method == "human_reviewed":

            require(
                set(indexed) == expected_ids,
                "Unexpected reviewed document",
            )

        records[method] = indexed

    rows = []

    for document_id in sorted(expected_ids):

        counts = {
            method: len(
                records[method][document_id]["fields"]
            )
            for method in METHODS
        }

        before = counts["improved"]
        after = counts["human_reviewed"]

        row = {
            "document_id": document_id,
            "baseline_field_count":
                counts["baseline"],

            "improved_field_count":
                before,

            "human_reviewed_field_count":
                after,

            "net_field_count_change":
                after - before,

            "field_count_direction": (
                "increased" if after > before
                else "decreased" if after < before
                else "unchanged"
            ),

            "previously_empty_recovered":
                before == 0 and after > 0,

            "human_annotation_lead_time_seconds":
                records["human_reviewed"]
                [document_id]["processing_time_seconds"],
        }

        rows.append(row)

    for method in METHODS:

        require(
            sum(
                row[f"{method}_field_count"]
                for row in rows
            ) == EXPECTED_PREDICTION_COUNTS[method],
            "Document field count reconciliation failed",
        )

    return rows


def build_regression_analysis(
    aggregate_rows,
    field_rows,
):

    result = {}

    for name, rows in (
        ("aggregate", aggregate_rows),
        ("per_field", field_rows),
    ):

        result[name] = {}

        for comparison in (
            "improved_vs_baseline",
            "human_vs_improved",
        ):

            key = f"{comparison}_direction"

            counts = Counter(
                row[key]
                for row in rows
            )

            result[name][comparison] = {
                "improved": counts.get("improved", 0),
                "regressed": counts.get("regressed", 0),
                "unchanged": counts.get("unchanged", 0),

                "regressions": [
                    row
                    for row in rows
                    if row[key] == "regressed"
                ],
            }

    return result


def write_csv(path, rows):

    require(
        bool(rows),
        "Cannot write empty CSV",
    )

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def build_markdown(
    summaries,
    aggregate_rows,
    field_rows,
    error_rows,
    document_rows,
    regression_analysis,
):

    lines = [
        "# Human Review Comparison",
        "",
        "## Evaluation scope",
        "",
        "- Dataset split: development.",
        "- Identical documents per method: 20.",
        "- Original ground-truth fields: 62.",
        "- IoU threshold: 0.5.",
        "- Original dataset annotations retained.",
        "- Human-reviewed predictions are not ground truth.",
        "- No held-out test annotations accessed.",
        "",
        "## Aggregate performance",
        "",
        "| Metric | Scope | Score | Baseline | Improved | "
        "Human reviewed | Review gain (pp) |",

        "|---|---|---|---:|---:|---:|---:|",
    ]

    for row in aggregate_rows:

        lines.append(
            f"| {row['metric']} "
            f"| {row['scope']} "
            f"| {row['score']} "
            f"| {row['baseline']:.2%} "
            f"| {row['improved']:.2%} "
            f"| {row['human_reviewed']:.2%} "
            f"| {row['human_vs_improved_pp']:+.2f} |"
        )

    lines.extend([
        "",
        "## Per-field joint F1",
        "",
        "| Field | Baseline | Improved | "
        "Human reviewed | Review gain (pp) |",

        "|---|---:|---:|---:|---:|",
    ])

    for row in field_rows:

        if (
            row["metric"] == "joint"
            and row["score"] == "f1"
        ):

            lines.append(
                f"| {row['scope']} "
                f"| {row['baseline']:.2%} "
                f"| {row['improved']:.2%} "
                f"| {row['human_reviewed']:.2%} "
                f"| {row['human_vs_improved_pp']:+.2f} |"
            )

    lines.extend([
        "",
        "## Error reduction",
        "",
        "| Metric | Improved TP | Reviewed TP | "
        "Improved FP | Reviewed FP | "
        "Improved FN | Reviewed FN |",

        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for row in error_rows:

        if row["scope"] != "micro_average":
            continue

        lines.append(
            f"| {row['metric']} "
            f"| {row['improved_tp']} "
            f"| {row['human_reviewed_tp']} "
            f"| {row['improved_fp']} "
            f"| {row['human_reviewed_fp']} "
            f"| {row['improved_fn']} "
            f"| {row['human_reviewed_fn']} |"
        )

    joint = next(
        row for row in error_rows
        if row["metric"] == "joint"
        and row["scope"] == "micro_average"
    )

    lines.extend([
        "",
        f"- Joint FP reduction: "
        f"{joint['fp_reduction_pct']:.2f}%.",

        f"- Joint FN reduction: "
        f"{joint['fn_reduction_pct']:.2f}%.",

        "",
        "## Document-level review activity",
        "",
    ])

    directions = Counter(
        row["field_count_direction"]
        for row in document_rows
    )

    recovered = sum(
        row["previously_empty_recovered"]
        for row in document_rows
    )

    lead_time = sum(
        row["human_annotation_lead_time_seconds"]
        for row in document_rows
    )

    lines.extend([
        f"- Increased field counts: "
        f"{directions.get('increased', 0)}.",

        f"- Decreased field counts: "
        f"{directions.get('decreased', 0)}.",

        f"- Unchanged field counts: "
        f"{directions.get('unchanged', 0)}.",

        f"- Previously empty documents with "
        f"reviewed fields: {recovered}.",

        f"- Total recorded annotation lead time: "
        f"{lead_time:.2f} seconds.",

        "- Field count changes alone do not establish "
        "document-level accuracy improvements.",

        "",
        "## Regressions",
        "",
    ])

    for scope in ("aggregate", "per_field"):

        for comparison in (
            "improved_vs_baseline",
            "human_vs_improved",
        ):

            result = regression_analysis[
                scope
            ][comparison]

            lines.extend([
                f"### {scope}: {comparison}",
                "",
                f"- Improved: {result['improved']}",
                f"- Regressed: {result['regressed']}",
                f"- Unchanged: {result['unchanged']}",
                "",
            ])

            for row in result["regressions"]:

                lines.append(
                    f"- {row['metric']} / "
                    f"{row['scope']} / "
                    f"{row['score']}: "
                    f"{row[f'{comparison}_pp']:+.2f} pp"
                )

            lines.append("")

    lines.extend([
        "## Limitations",
        "",
        "- The review sample is targeted and is not "
        "representative of the full dataset.",
        "- Human corrections were AI-assisted and "
        "were not independently blinded.",
        "- Reviewed performance is not automated "
        "extraction performance.",
        "- Disagreements with original annotations "
        "may reflect review errors or annotation ambiguity.",
        "- Recorded annotation lead time is not "
        "necessarily active editing time.",
        "- Automated inference time and human annotation "
        "lead time are not directly comparable.",
        "- No model training or held-out evaluation "
        "was performed during this comparison.",
        "",
    ])

    return "\n".join(lines)


def run_comparison(evaluation_run_id, run_id):

    validate_run_id(evaluation_run_id)
    validate_run_id(run_id)

    evaluation_dir = (
        OUTPUT_ROOT / evaluation_run_id
    )

    output_dir = OUTPUT_ROOT / run_id

    require(
        evaluation_dir.is_dir(),
        "Evaluation directory does not exist",
    )

    require(
        not output_dir.exists(),
        "Comparison run already exists",
    )

    input_paths = [
        evaluation_dir / "evaluation_manifest.json",
        *[
            evaluation_dir / f"{method}_{suffix}.json"
            for method in METHODS
            for suffix in (
                "summary",
                "matching_details",
            )
        ],
        *PREDICTION_PATHS.values(),
    ]

    before = snapshot(input_paths)

    manifest, summaries = load_verified_evaluation(
        evaluation_dir
    )

    require(
        manifest["run_id"] == evaluation_run_id,
        "Evaluation run ID mismatch",
    )

    aggregate_rows = build_aggregate_comparison(
        summaries
    )

    field_rows = build_per_field_comparison(
        summaries
    )

    error_rows = build_error_analysis(
        summaries
    )

    document_rows = build_document_comparison(
        manifest
    )

    regression_analysis = build_regression_analysis(
        aggregate_rows,
        field_rows,
    )

    directions = Counter(
        row["field_count_direction"]
        for row in document_rows
    )

    comparison = {
        "comparison_version": "1.0",
        "run_id": run_id,
        "evaluation_run_id": evaluation_run_id,

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_split": "development",
        "document_count": 20,
        "ground_truth_count": 62,

        "prediction_counts":
            EXPECTED_PREDICTION_COUNTS,

        "aggregate_comparison":
            aggregate_rows,

        "per_field_comparison":
            field_rows,

        "error_analysis":
            error_rows,

        "document_comparison":
            document_rows,

        "regression_analysis":
            regression_analysis,

        "document_field_count_directions":
            dict(directions),

        "previously_empty_documents_recovered":
            sum(
                row["previously_empty_recovered"]
                for row in document_rows
            ),

        "input_fingerprints": before,

        "representative_population_sample": False,

        "human_review_provenance":
            "Human corrections with AI assistance; "
            "not independently blinded.",

        "human_reviewed_predictions_used_as_ground_truth":
            False,

        "test_annotations_accessed": False,

        "new_ocr_performed": False,

        "comparison_passed": True,
    }

    report = build_markdown(
        summaries,
        aggregate_rows,
        field_rows,
        error_rows,
        document_rows,
        regression_analysis,
    )

    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:

        outputs = {
            "aggregate_comparison.csv":
                aggregate_rows,

            "per_field_comparison.csv":
                field_rows,

            "error_analysis.csv":
                error_rows,

            "document_comparison.csv":
                document_rows,
        }

        for filename, rows in outputs.items():

            write_csv(
                temporary_dir / filename,
                rows,
            )

        report_path = (
            temporary_dir
            / "human_review_comparison.md"
        )

        report_path.write_text(
            report,
            encoding="utf-8",
        )

        require(
            snapshot(input_paths) == before,
            "Comparison inputs changed",
        )

        comparison["inputs_unchanged"] = True

        comparison["report_sha256"] = {
            path.name: sha256_file(path)
            for path in sorted(
                temporary_dir.iterdir()
            )
            if path.is_file()
        }

        save_json(
            temporary_dir / "comparison.json",
            comparison,
        )

        require(
            not output_dir.exists(),
            "Comparison output already exists",
        )

        temporary_dir.rename(output_dir)

    except BaseException:

        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)

        raise

    print("\nHUMAN REVIEW COMPARISON")
    print("=" * 80)

    for metric in METRICS:

        row = next(
            row for row in aggregate_rows
            if row["metric"] == metric
            and row["scope"] == "micro_average"
            and row["score"] == "f1"
        )

        print(
            f"{metric:<15} "
            f"Baseline={row['baseline']:.2%} "
            f"Improved={row['improved']:.2%} "
            f"Reviewed={row['human_reviewed']:.2%} "
            f"Gain={row['human_vs_improved_pp']:+.2f} pp"
        )

    print("\nCOMPARISON SUMMARY")
    print("=" * 80)
    print("Documents compared:", len(document_rows))
    print("Aggregate comparison rows:", len(aggregate_rows))
    print("Per-field comparison rows:", len(field_rows))
    print("Error analysis rows:", len(error_rows))
    print("Document comparison rows:", len(document_rows))

    print(
        "Previously empty documents recovered:",
        comparison["previously_empty_documents_recovered"],
    )

    print("Inputs unchanged: True")
    print("Test annotations accessed: False")
    print("Comparison passed: True")
    print("Reports saved to:", output_dir)

    return comparison


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline, improved and "
            "human-reviewed development results"
        )
    )

    parser.add_argument(
        "--evaluation-run-id",
        default="subset_evaluation_v1",
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:

        run_comparison(
            args.evaluation_run_id,
            args.run_id,
        )

        return 0

    except Exception as error:

        print(
            f"COMPARISON FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
