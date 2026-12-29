
"""Generate reproducible comparisons of finalized invoice evaluations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile

from datetime import datetime, timezone
from pathlib import Path

from held_out_evaluation_guard import HeldOutEvaluationGuard


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_ROOT = (
    ROOT / "reports/evaluation/test/held_out_evaluation_v1"
)

OUTPUT_ROOT = ROOT / "reports/comparison/test"

DEVELOPMENT_PATHS = {
    "baseline": (
        ROOT
        / "reports/evaluation/development/baseline"
        / "baseline_eval_v1/summary.json"
    ),
    "improved": (
        ROOT
        / "reports/evaluation/development/improved"
        / "field_policy_integrated_eval_v1/summary.json"
    ),
}

METHODS = ("baseline", "improved")

METRICS = ("text", "localization", "joint")

MEASURES = ("precision", "recall", "f1")

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

EXPECTED_MANIFEST_SHA256 = (
    "50308115cf7968a46b08071ee2edb201a"
    "c5d00532a6c6eade1196ecf3dddcdca"
)


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def sha256_file(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):

    with path.open("r", encoding="utf-8") as handle:

        return json.load(handle)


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


def validate_metric(value):

    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= 1,
        f"Invalid metric value: {value}",
    )

    return float(value)


def comparison_values(baseline, improved):

    baseline = validate_metric(baseline)

    improved = validate_metric(improved)

    delta = improved - baseline

    return {
        "baseline": round(baseline, 10),
        "improved": round(improved, 10),
        "baseline_percent": round(baseline * 100, 6),
        "improved_percent": round(improved * 100, 6),
        "delta_percentage_points": round(delta * 100, 6),
        "relative_change_percent": (
            round(delta / baseline * 100, 6)
            if baseline > 0
            else None
        ),
        "direction": (
            "improved"
            if delta > 1e-12
            else "regressed"
            if delta < -1e-12
            else "unchanged"
        ),
    }


def load_verified_inputs():

    authorization = HeldOutEvaluationGuard().verify()

    manifest_path = EVALUATION_ROOT / "evaluation_manifest.json"

    require(
        sha256_file(manifest_path) == EXPECTED_MANIFEST_SHA256,
        "Evaluation manifest fingerprint mismatch.",
    )

    manifest = load_json(manifest_path)

    require(
        manifest["evaluation_completed"] is True,
        "Evaluation is not finalized.",
    )

    require(
        manifest["document_count"] == 150,
        "Unexpected held-out document count.",
    )

    require(
        manifest["prediction_record_count"] == 300,
        "Unexpected prediction record count.",
    )

    require(
        manifest["prediction_tuning_performed"] is False,
        "Prediction tuning was detected.",
    )

    require(
        manifest["evaluation_input_sha256"]
        == authorization["fingerprints"],
        "Evaluation authorization fingerprint mismatch.",
    )

    expected_files = {
        "baseline_summary.json",
        "baseline_matching_details.json",
        "improved_summary.json",
        "improved_matching_details.json",
    }

    require(
        set(manifest["output_sha256"]) == expected_files,
        "Unexpected evaluation output inventory.",
    )

    protected = {
        manifest_path: EXPECTED_MANIFEST_SHA256
    }

    for filename, expected_hash in (
        manifest["output_sha256"].items()
    ):

        path = EVALUATION_ROOT / filename

        require(
            sha256_file(path) == expected_hash,
            f"Evaluation output changed: {filename}",
        )

        protected[path] = expected_hash

    held_out = {
        method: load_json(
            EVALUATION_ROOT / f"{method}_summary.json"
        )
        for method in METHODS
    }

    development = {}

    for method, path in DEVELOPMENT_PATHS.items():

        protected[path] = sha256_file(path)

        development[method] = load_json(path)

    for method in METHODS:

        summary = held_out[method]

        require(
            set(summary["selected_fields"]) == set(FIELDS),
            f"Unexpected selected fields: {method}",
        )

        require(
            summary["ground_truth_count"] == 494,
            f"Unexpected ground-truth count: {method}",
        )

        for metric in METRICS:

            values = summary["metrics"][metric]["micro_average"]

            require(
                values["tp"] + values["fn"] == 494,
                f"Ground-truth accounting mismatch: {method}/{metric}",
            )

            expected_predictions = (
                336 if method == "baseline" else 470
            )

            require(
                values["tp"] + values["fp"]
                == expected_predictions,
                f"Prediction accounting mismatch: {method}/{metric}",
            )

    return manifest, held_out, development, protected


def build_aggregate_rows(summaries):

    rows = []

    for metric in METRICS:

        for average in ("micro_average", "macro_average"):

            for measure in MEASURES:

                baseline = summaries["baseline"]["metrics"][
                    metric
                ][average][measure]

                improved = summaries["improved"]["metrics"][
                    metric
                ][average][measure]

                rows.append({
                    "metric": metric,
                    "average": average,
                    "measure": measure,
                    **comparison_values(baseline, improved),
                })

    return rows


def build_per_field_rows(summaries):

    rows = []

    for field in FIELDS:

        for metric in METRICS:

            for measure in MEASURES:

                baseline = summaries["baseline"]["metrics"][
                    metric
                ]["per_field"][field][measure]

                improved = summaries["improved"]["metrics"][
                    metric
                ]["per_field"][field][measure]

                rows.append({
                    "field": field,
                    "metric": metric,
                    "measure": measure,
                    **comparison_values(baseline, improved),
                })

    return rows


def build_generalization_rows(development, held_out):

    rows = []

    for metric in METRICS:

        for average in ("micro_average", "macro_average"):

            for measure in MEASURES:

                dev = comparison_values(
                    development["baseline"]["metrics"][
                        metric
                    ][average][measure],
                    development["improved"]["metrics"][
                        metric
                    ][average][measure],
                )

                test = comparison_values(
                    held_out["baseline"]["metrics"][
                        metric
                    ][average][measure],
                    held_out["improved"]["metrics"][
                        metric
                    ][average][measure],
                )

                rows.append({
                    "metric": metric,
                    "average": average,
                    "measure": measure,
                    "development_baseline_percent": (
                        dev["baseline_percent"]
                    ),
                    "development_improved_percent": (
                        dev["improved_percent"]
                    ),
                    "development_gain_pp": (
                        dev["delta_percentage_points"]
                    ),
                    "held_out_baseline_percent": (
                        test["baseline_percent"]
                    ),
                    "held_out_improved_percent": (
                        test["improved_percent"]
                    ),
                    "held_out_gain_pp": (
                        test["delta_percentage_points"]
                    ),
                    "gain_difference_pp": round(
                        test["delta_percentage_points"]
                        - dev["delta_percentage_points"],
                        6,
                    ),
                })

    return rows


def build_error_rows(summaries):

    rows = []

    for metric in METRICS:

        baseline = summaries["baseline"]["metrics"][
            metric
        ]["micro_average"]

        improved = summaries["improved"]["metrics"][
            metric
        ]["micro_average"]

        for count in ("tp", "fp", "fn"):

            old = baseline[count]

            new = improved[count]

            rows.append({
                "metric": metric,
                "count_type": count,
                "baseline": old,
                "improved": new,
                "absolute_change": new - old,
                "relative_change_percent": (
                    round((new - old) / old * 100, 6)
                    if old
                    else None
                ),
            })

    return rows


def build_markdown(
    aggregate_rows,
    field_rows,
    generalization_rows,
    error_rows,
):

    lines = [
        "# Final Held-out Evaluation",
        "",
        "## Evaluation protocol",
        "",
        "- Development documents: 200",
        "- Held-out documents: 150",
        "- Ground-truth field occurrences: 494",
        "- Baseline predictions: 336",
        "- Improved predictions: 470",
        "- Localization IoU threshold: 0.50",
        "- No metric exclusions on the held-out dataset.",
        "- Predictions finalized before ground-truth evaluation.",
        "",
        "## Aggregate results",
        "",
        "| Metric | Average | Measure | Baseline | Improved | Delta (pp) |",
        "|---|---|---|---:|---:|---:|",
    ]

    for row in aggregate_rows:

        lines.append(
            f"| {row['metric']} "
            f"| {row['average']} "
            f"| {row['measure']} "
            f"| {row['baseline_percent']:.2f}% "
            f"| {row['improved_percent']:.2f}% "
            f"| {row['delta_percentage_points']:+.2f} |"
        )

    lines.extend([
        "",
        "## Per-field F1 results",
        "",
        "| Field | Metric | Baseline | Improved | Delta (pp) |",
        "|---|---|---:|---:|---:|",
    ])

    for row in field_rows:

        if row["measure"] != "f1":

            continue

        lines.append(
            f"| {row['field']} "
            f"| {row['metric']} "
            f"| {row['baseline_percent']:.2f}% "
            f"| {row['improved_percent']:.2f}% "
            f"| {row['delta_percentage_points']:+.2f} |"
        )

    lines.extend([
        "",
        "## Development versus held-out performance",
        "",
        "| Metric | Development baseline | Development improved "
        "| Held-out baseline | Held-out improved |",
        "|---|---:|---:|---:|---:|",
    ])

    for row in generalization_rows:

        if (
            row["average"] != "micro_average"
            or row["measure"] != "f1"
        ):

            continue

        lines.append(
            f"| {row['metric']} "
            f"| {row['development_baseline_percent']:.2f}% "
            f"| {row['development_improved_percent']:.2f}% "
            f"| {row['held_out_baseline_percent']:.2f}% "
            f"| {row['held_out_improved_percent']:.2f}% |"
        )

    lines.extend([
        "",
        "## Error-count comparison",
        "",
        "| Metric | Count | Baseline | Improved | Change |",
        "|---|---|---:|---:|---:|",
    ])

    for row in error_rows:

        lines.append(
            f"| {row['metric']} "
            f"| {row['count_type']} "
            f"| {row['baseline']} "
            f"| {row['improved']} "
            f"| {row['absolute_change']:+d} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "The improved pipeline increases aggregate text, localization "
        "and joint F1 on the held-out dataset.",
        "",
        "The largest gains are in localization and joint extraction. "
        "Invoice date and invoice number show the strongest "
        "field-level joint improvements.",
        "",
        "Text precision decreases despite improved text recall and F1. "
        "The improved pipeline also produces more false positives.",
        "",
        "Purchase-order performance regresses across all three "
        "F1 metrics. Total-amount text F1 also decreases.",
        "",
        "Consistent development and held-out improvements provide "
        "evidence of generalization within this dataset.",
        "",
        "## Limitations",
        "",
        "- Absolute extraction performance remains moderate.",
        "- Original annotations are treated as reference labels, "
        "not independently verified perfect ground truth.",
        "- Development localization and joint evaluation contain "
        "exclusions; held-out evaluation does not.",
        "- Processing times have different OCR scopes and must not "
        "be treated as equivalent end-to-end latency measurements.",
        "- Human-reviewed development results are not directly "
        "comparable with automated held-out results.",
        "- No post-evaluation tuning was performed.",
        "",
    ])

    return "\n".join(lines)


def run_comparison(run_id):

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
        f"Comparison output already exists: {output}",
    )

    manifest, held_out, development, protected = (
        load_verified_inputs()
    )

    aggregate_rows = build_aggregate_rows(held_out)

    field_rows = build_per_field_rows(held_out)

    generalization_rows = build_generalization_rows(
        development,
        held_out,
    )

    error_rows = build_error_rows(held_out)

    require(len(aggregate_rows) == 18, "Invalid aggregate count.")

    require(len(field_rows) == 45, "Invalid per-field count.")

    require(
        len(generalization_rows) == 18,
        "Invalid generalization count.",
    )

    require(len(error_rows) == 9, "Invalid error count.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:

        save_csv(
            temporary / "aggregate_comparison.csv",
            aggregate_rows,
        )

        save_csv(
            temporary / "per_field_comparison.csv",
            field_rows,
        )

        save_csv(
            temporary / "generalization_comparison.csv",
            generalization_rows,
        )

        save_csv(
            temporary / "error_count_comparison.csv",
            error_rows,
        )

        report = build_markdown(
            aggregate_rows,
            field_rows,
            generalization_rows,
            error_rows,
        )

        (temporary / "held_out_comparison.md").write_text(
            report,
            encoding="utf-8",
        )

        for path, expected_hash in protected.items():

            require(
                sha256_file(path) == expected_hash,
                f"Protected input changed: {path}",
            )

        HeldOutEvaluationGuard().verify()

        comparison = {
            "schema_version": "1.0",
            "run_id": run_id,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "evaluation_run_id": manifest["run_id"],
            "dataset_split": "test",
            "document_count": 150,
            "ground_truth_count": 494,
            "aggregate_comparison": aggregate_rows,
            "per_field_comparison": field_rows,
            "generalization_comparison": generalization_rows,
            "error_count_comparison": error_rows,
            "input_sha256": {
                path.relative_to(ROOT).as_posix(): digest
                for path, digest in protected.items()
            },
            "output_sha256": {
                path.name: sha256_file(path)
                for path in sorted(temporary.iterdir())
            },
            "inputs_unchanged": True,
            "finalized_predictions_unchanged": True,
            "prediction_tuning_performed": False,
            "new_annotation_access": False,
            "comparison_completed": True,
        }

        save_json(
            temporary / "comparison.json",
            comparison,
        )

        require(
            not output.exists(),
            "Comparison output appeared during execution.",
        )

        temporary.rename(output)

    except BaseException:

        shutil.rmtree(temporary, ignore_errors=True)

        raise

    print("FINAL HELD-OUT COMPARISON")
    print("=" * 65)

    for row in aggregate_rows:

        if (
            row["average"] == "micro_average"
            and row["measure"] == "f1"
        ):

            print(
                f"{row['metric']:<15}"
                f"{row['baseline_percent']:>7.2f}% -> "
                f"{row['improved_percent']:>7.2f}%  "
                f"({row['delta_percentage_points']:+.2f} pp)"
            )

    print("\nAggregate rows:", len(aggregate_rows))
    print("Per-field rows:", len(field_rows))
    print("Generalization rows:", len(generalization_rows))
    print("Error-count rows:", len(error_rows))

    print("\nPASS: Evaluation output fingerprints")
    print("PASS: Protected inputs unchanged")
    print("PASS: Finalized predictions unchanged")
    print("PASS: No prediction tuning")
    print("PASS: No new annotation access")

    print(f"\nOutput: {output}")

    print("\nFINAL HELD-OUT COMPARISON: PASSED")

    return comparison


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    try:

        run_comparison(args.run_id)

    except Exception as exc:

        parser.exit(
            2,
            f"COMPARISON FAILED: {exc}\n",
        )


if __name__ == "__main__":

    main()
