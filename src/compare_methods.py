
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_ROOT = ROOT / "reports" / "evaluation" / "development"

OUTPUT_ROOT = ROOT / "reports" / "comparison" / "development"

VERSION = "1.0"

METRICS = ("text", "localization", "joint")

MEASURES = ("precision", "recall", "f1")

AVERAGES = ("micro_average", "macro_average")

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_FIELD_HASH = (
    "3df82ae63c0a85697bd962898953b0475"
    "b33a5e38f2df24489e82afded972a37"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path, data):
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        handle.write("\n")


def validate_run_id(run_id):
    require(
        isinstance(run_id, str)
        and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        f"Invalid run ID: {run_id}",
    )


def validate_score(value):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1,
        f"Invalid metric value: {value}",
    )


def validate_evaluation(summary, expected_method):
    require(
        summary["method"] == expected_method,
        "Unexpected evaluation method.",
    )

    require(
        summary["dataset_split"] == "development",
        "Only development evaluations are permitted.",
    )

    require(
        summary["documents_evaluated"] == 200,
        "Expected 200 development documents.",
    )

    require(
        summary["evaluation_passed"] is True,
        "Evaluation did not pass.",
    )

    require(
        summary["metric_accounting_passed"] is True,
        "Metric accounting did not pass.",
    )

    require(
        summary["test_annotations_accessed"] is False,
        "Held-out test annotations must remain untouched.",
    )

    require(
        summary["prediction_file_unchanged"] is True
        and summary["annotations_unchanged"] is True
        and summary["source_files_unchanged"] is True,
        "Evaluation integrity checks failed.",
    )

    require(
        set(summary["selected_fields"]) == set(FIELDS),
        "Unexpected selected fields.",
    )

    require(
        summary["split_sha256"] == EXPECTED_SPLIT_HASH,
        "Dataset split fingerprint mismatch.",
    )

    require(
        summary["field_config_sha256"] == EXPECTED_FIELD_HASH,
        "Field configuration fingerprint mismatch.",
    )

    for metric in METRICS:
        section = summary["metrics"][metric]

        require(
            set(section["per_field"]) == set(FIELDS),
            f"Invalid field coverage for {metric}.",
        )

        for average in AVERAGES:
            for measure in MEASURES:
                validate_score(section[average][measure])

        for field in FIELDS:
            for measure in MEASURES:
                validate_score(
                    section["per_field"][field][measure]
                )


def validate_comparability(baseline, improved):
    validate_evaluation(baseline, "baseline")
    validate_evaluation(improved, "improved")

    shared_properties = (
        "evaluation_version",
        "dataset_split",
        "documents_evaluated",
        "selected_fields",
        "iou_threshold",
        "ground_truth_count",
        "ground_truth_field_counts",
        "normalization_policy",
        "split_sha256",
        "field_config_sha256",
        "source_fingerprints",
    )

    for property_name in shared_properties:
        require(
            baseline[property_name] == improved[property_name],
            f"Comparison mismatch: {property_name}",
        )

    for metric in METRICS:
        base_section = baseline["metrics"][metric]
        imp_section = improved["metrics"][metric]

        require(
            base_section["micro_average"]["ground_truth_support"]
            == imp_section["micro_average"]["ground_truth_support"],
            f"Ground-truth support mismatch: {metric}",
        )

        for field in FIELDS:
            base_field = base_section["per_field"][field]
            imp_field = imp_section["per_field"][field]

            require(
                base_field["ground_truth_support"]
                == imp_field["ground_truth_support"],
                f"Field support mismatch: {metric}/{field}",
            )

        for key in ("document_field_groups", "ground_truth_count"):
            require(
                base_section["exclusions"][key]
                == imp_section["exclusions"][key],
                f"Exclusion mismatch: {metric}/{key}",
            )

        for field in FIELDS:
            base_exclusions = base_section["exclusions"]["per_field"][field]
            imp_exclusions = imp_section["exclusions"]["per_field"][field]

            for key in (
                "document_field_groups",
                "ground_truth_count",
                "reason_group_counts",
            ):
                require(
                    base_exclusions[key] == imp_exclusions[key],
                    f"Field exclusion mismatch: {metric}/{field}/{key}",
                )


def compare_values(baseline_value, improved_value):
    validate_score(baseline_value)
    validate_score(improved_value)

    difference = improved_value - baseline_value

    relative_change = (
        difference / baseline_value * 100
        if baseline_value > 0
        else None
    )

    if math.isclose(
        difference,
        0.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        direction = "unchanged"
    elif difference > 0:
        direction = "improved"
    else:
        direction = "regressed"

    return {
        "baseline": baseline_value,
        "improved": improved_value,
        "baseline_percent": baseline_value * 100,
        "improved_percent": improved_value * 100,
        "absolute_change_pp": difference * 100,
        "relative_change_percent": relative_change,
        "direction": direction,
    }


def build_aggregate_comparison(baseline, improved):
    rows = []

    for metric in METRICS:
        for average in AVERAGES:
            for measure in MEASURES:
                base_value = baseline["metrics"][metric][average][measure]

                imp_value = improved["metrics"][metric][average][measure]

                rows.append({
                    "metric": metric,
                    "average": average,
                    "measure": measure,
                    **compare_values(base_value, imp_value),
                })

    return rows


def build_field_comparison(baseline, improved):
    rows = []

    for field in FIELDS:
        for metric in METRICS:
            base_field = baseline["metrics"][metric]["per_field"][field]

            imp_field = improved["metrics"][metric]["per_field"][field]

            for measure in MEASURES:
                rows.append({
                    "field": field,
                    "metric": metric,
                    "measure": measure,
                    "ground_truth_support": base_field[
                        "ground_truth_support"
                    ],
                    "baseline_prediction_support": base_field[
                        "prediction_support"
                    ],
                    "improved_prediction_support": imp_field[
                        "prediction_support"
                    ],
                    "baseline_tp": base_field["tp"],
                    "improved_tp": imp_field["tp"],
                    "baseline_fp": base_field["fp"],
                    "improved_fp": imp_field["fp"],
                    "baseline_fn": base_field["fn"],
                    "improved_fn": imp_field["fn"],
                    **compare_values(
                        base_field[measure],
                        imp_field[measure],
                    ),
                })

    return rows


def build_count_comparison(baseline, improved):
    rows = []

    for metric in METRICS:
        base = baseline["metrics"][metric]["micro_average"]
        imp = improved["metrics"][metric]["micro_average"]

        for key in ("tp", "fp", "fn", "prediction_support"):
            rows.append({
                "metric": metric,
                "measure": key,
                "baseline": base[key],
                "improved": imp[key],
                "change": imp[key] - base[key],
            })

    return rows


def build_operational_comparison(baseline, improved):
    rows = []

    for key in (
        "prediction_count",
        "ground_truth_count",
        "documents_without_predictions",
        "document_failure_rate",
    ):
        rows.append({
            "measure": key,
            "baseline": baseline[key],
            "improved": improved[key],
            "change": improved[key] - baseline[key],
        })

    return rows


def build_runtime_comparison(baseline, improved):
    base = baseline["processing_time_statistics"]
    imp = improved["processing_time_statistics"]

    rows = []

    for key in (
        "total_seconds",
        "mean_seconds",
        "median_seconds",
        "minimum_seconds",
        "maximum_seconds",
    ):
        rows.append({
            "measure": key,
            "baseline": base[key],
            "improved": imp[key],
            "change": imp[key] - base[key],
        })

    return rows


def build_exclusion_comparison(baseline, improved):
    result = {}

    for metric in METRICS:
        result[metric] = {
            "baseline": baseline["metrics"][metric]["exclusions"],
            "improved": improved["metrics"][metric]["exclusions"],
        }

    return result


def write_csv(path, rows):
    require(bool(rows), "Cannot write empty comparison table.")

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return f"{value * 100:.2f}%"


def signed(value):
    return f"{value:+.2f}"


def build_markdown(report):
    lines = [
        "# Baseline vs Improved Extraction",
        "",
        "## Evaluation scope",
        "",
        "- Dataset: development",
        "- Documents: 200",
        "- Selected fields: 5",
        f"- Ground-truth occurrences: {report['ground_truth_count']}",
        f"- IoU threshold: {report['iou_threshold']}",
        "- Original annotations and evaluation policy preserved.",
        "- Held-out test annotations were not accessed.",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Average | Measure | Baseline | Improved | Change (pp) |",
        "|---|---|---|---:|---:|---:|",
    ]

    for row in report["aggregate_metrics"]:
        lines.append(
            f"| {row['metric']} "
            f"| {row['average']} "
            f"| {row['measure']} "
            f"| {percent(row['baseline'])} "
            f"| {percent(row['improved'])} "
            f"| {signed(row['absolute_change_pp'])} |"
        )

    lines.extend([
        "",
        "## Field-level F1",
        "",
        "| Field | Metric | Baseline | Improved | Change (pp) |",
        "|---|---|---:|---:|---:|",
    ])

    for row in report["field_metrics"]:
        if row["measure"] != "f1":
            continue

        lines.append(
            f"| {row['field']} "
            f"| {row['metric']} "
            f"| {percent(row['baseline'])} "
            f"| {percent(row['improved'])} "
            f"| {signed(row['absolute_change_pp'])} |"
        )

    lines.extend([
        "",
        "## Matching counts",
        "",
        "| Metric | Measure | Baseline | Improved | Change |",
        "|---|---|---:|---:|---:|",
    ])

    for row in report["matching_counts"]:
        lines.append(
            f"| {row['metric']} "
            f"| {row['measure']} "
            f"| {row['baseline']} "
            f"| {row['improved']} "
            f"| {row['change']:+d} |"
        )

    lines.extend([
        "",
        "## Operational comparison",
        "",
        "| Measure | Baseline | Improved | Change |",
        "|---|---:|---:|---:|",
    ])

    for row in report["operational_metrics"]:
        lines.append(
            f"| {row['measure']} "
            f"| {row['baseline']} "
            f"| {row['improved']} "
            f"| {row['change']} |"
        )

    lines.extend([
        "",
        "## Recorded processing times",
        "",
        "| Measure | Baseline | Improved | Change |",
        "|---|---:|---:|---:|",
    ])

    for row in report["runtime_metrics"]:
        lines.append(
            f"| {row['measure']} "
            f"| {row['baseline']:.6f} "
            f"| {row['improved']:.6f} "
            f"| {row['change']:+.6f} |"
        )

    lines.extend([
        "",
        "## Evaluation exclusions",
        "",
        "| Metric | Method | Excluded groups | Excluded ground truth | Excluded predictions |",
        "|---|---|---:|---:|---:|",
    ])

    for metric, methods in report["exclusions"].items():
        for method, values in methods.items():
            lines.append(
                f"| {metric} "
                f"| {method} "
                f"| {values['document_field_groups']} "
                f"| {values['ground_truth_count']} "
                f"| {values['prediction_count']} |"
            )

    lines.extend([
        "",
        "## Observed regressions",
        "",
    ])

    regressions = [
        row for row in report["field_metrics"]
        if row["measure"] == "f1"
        and row["direction"] == "regressed"
    ]

    if regressions:
        for row in regressions:
            lines.append(
                f"- {row['field']} / {row['metric']} F1: "
                f"{signed(row['absolute_change_pp'])} percentage points."
            )
    else:
        lines.append("- No field-level F1 regressions detected.")

    lines.extend([
        "",
        "## Limitations",
        "",
        "- These are development results, not held-out test results.",
        "- Additional predictions do not necessarily indicate higher accuracy.",
        "- The comparison does not isolate individual component effects.",
        "- Baseline timing uses cached OCR, while the improved pipeline "
        "includes additional OCR passes.",
        "- Recorded runtimes are not directly comparable as end-to-end OCR timings.",
        "- Unresolved coordinate mismatches remain excluded according "
        "to the existing evaluation policy.",
        "",
        "## Reproducibility",
        "",
        f"- Comparison version: {report['version']}",
        f"- Comparison run: {report['run_id']}",
        f"- Baseline evaluation: {report['baseline_run_id']}",
        f"- Improved evaluation: {report['improved_run_id']}",
        f"- Dataset split SHA256: `{report['split_sha256']}`",
        f"- Field configuration SHA256: `{report['field_config_sha256']}`",
        f"- Baseline summary SHA256: `{report['input_hashes']['baseline']}`",
        f"- Improved summary SHA256: `{report['input_hashes']['improved']}`",
        "",
    ])

    return "\n".join(lines)


def run_comparison(baseline_run_id, improved_run_id, run_id):
    for value in (baseline_run_id, improved_run_id, run_id):
        validate_run_id(value)

    baseline_path = (
        EVALUATION_ROOT
        / "baseline"
        / baseline_run_id
        / "summary.json"
    )

    improved_path = (
        EVALUATION_ROOT
        / "improved"
        / improved_run_id
        / "summary.json"
    )

    output_dir = OUTPUT_ROOT / run_id

    require(
        baseline_path.is_file(),
        f"Missing baseline evaluation: {baseline_path}",
    )

    require(
        improved_path.is_file(),
        f"Missing improved evaluation: {improved_path}",
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    input_hashes = {
        "baseline": sha256_file(baseline_path),
        "improved": sha256_file(improved_path),
    }

    baseline = load_json(baseline_path)
    improved = load_json(improved_path)

    require(
        baseline["run_id"] == baseline_run_id,
        "Baseline run identity mismatch.",
    )

    require(
        improved["run_id"] == improved_run_id,
        "Improved run identity mismatch.",
    )

    validate_comparability(baseline, improved)

    aggregate = build_aggregate_comparison(
        baseline,
        improved,
    )

    field_metrics = build_field_comparison(
        baseline,
        improved,
    )

    require(
        len(aggregate) == 18,
        "Unexpected aggregate metric count.",
    )

    require(
        len(field_metrics) == 45,
        "Unexpected field metric count.",
    )

    report = {
        "version": VERSION,
        "run_id": run_id,
        "created_at_utc": timestamp(),
        "dataset_split": "development",
        "documents_evaluated": 200,
        "selected_fields": list(FIELDS),
        "ground_truth_count": baseline["ground_truth_count"],
        "iou_threshold": baseline["iou_threshold"],
        "baseline_run_id": baseline_run_id,
        "improved_run_id": improved_run_id,
        "split_sha256": baseline["split_sha256"],
        "field_config_sha256": baseline["field_config_sha256"],
        "input_hashes": input_hashes,
        "evaluation_source_fingerprints": baseline[
            "source_fingerprints"
        ],
        "aggregate_metrics": aggregate,
        "field_metrics": field_metrics,
        "matching_counts": build_count_comparison(
            baseline,
            improved,
        ),
        "operational_metrics": build_operational_comparison(
            baseline,
            improved,
        ),
        "runtime_metrics": build_runtime_comparison(
            baseline,
            improved,
        ),
        "exclusions": build_exclusion_comparison(
            baseline,
            improved,
        ),
        "comparison_checks_passed": True,
        "annotations_accessed_by_comparison": False,
        "held_out_test_accessed": False,
        "runtime_comparability_warning": (
            "Recorded processing times have different OCR scopes."
        ),
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:
        write_csv(
            temp_dir / "comparison.csv",
            aggregate,
        )

        write_csv(
            temp_dir / "per_field_comparison.csv",
            field_metrics,
        )

        (temp_dir / "comparison.md").write_text(
            build_markdown(report),
            encoding="utf-8",
        )

        require(
            sha256_file(baseline_path) == input_hashes["baseline"],
            "Baseline summary changed during comparison.",
        )

        require(
            sha256_file(improved_path) == input_hashes["improved"],
            "Improved summary changed during comparison.",
        )

        report["input_files_unchanged"] = True

        save_json(
            temp_dir / "comparison.json",
            report,
        )

        temp_dir.rename(output_dir)

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\nBASELINE VS IMPROVED COMPARISON")
    print("=" * 70)

    for row in aggregate:
        if row["measure"] != "f1":
            continue

        print(
            f"{row['metric']:14} "
            f"{row['average']:14} "
            f"{percent(row['baseline']):>8} -> "
            f"{percent(row['improved']):>8} "
            f"({signed(row['absolute_change_pp'])} pp)"
        )

    print(f"\nAggregate metric rows: {len(aggregate)}")
    print(f"Field metric rows: {len(field_metrics)}")
    print("Comparison checks passed: True")
    print("Input files unchanged: True")
    print("Held-out test accessed: False")
    print(f"Output directory: {output_dir}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline and improved development evaluations."
        )
    )

    parser.add_argument(
        "--baseline-run-id",
        default="baseline_eval_v1",
    )

    parser.add_argument(
        "--improved-run-id",
        default="improved_eval_v1",
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    run_comparison(
        baseline_run_id=args.baseline_run_id,
        improved_run_id=args.improved_run_id,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
