
import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_ROOT = (
    ROOT / "reports" / "evaluation" / "development"
)

OUTPUT_ROOT = (
    ROOT / "reports" / "ablation" / "development"
)

VERSION = "1.0"

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

METRICS = (
    "text",
    "localization",
    "joint",
)

RUNS = (
    ("baseline", "baseline", "baseline_eval_v1"),
    ("control", "improved", "ablation_control_eval_v1"),
    ("contrast", "improved", "ablation_contrast_eval_v1"),
    ("sparse", "improved", "ablation_sparse_eval_v1"),
    ("full", "improved", "improved_eval_v1"),
    ("no_bbox", "improved", "ablation_no_bbox_eval_v1"),
    ("offline_policy", "improved", "field_policy_eval_v1"),
    (
        "integrated_policy",
        "improved",
        "field_policy_integrated_eval_v1",
    ),
)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty report")

    with path.open(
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


def validate_run_id(run_id):
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError("Invalid run ID")


def build_report(run_id):
    validate_run_id(run_id)

    output = OUTPUT_ROOT / run_id

    if output.exists():
        raise FileExistsError(output)

    paths = {
        name: EVALUATION_ROOT / method / eval_id / "summary.json"
        for name, method, eval_id in RUNS
    }

    before = {
        name: sha256_file(path)
        for name, path in paths.items()
    }

    summaries = {
        name: load_json(path)
        for name, path in paths.items()
    }

    reference = summaries["baseline"]

    aggregate_rows = []
    field_rows = []

    for name, method, eval_id in RUNS:

        summary = summaries[name]

        if (
            summary["source_fingerprints"]
            != reference["source_fingerprints"]
        ):
            raise ValueError(
                f"Incompatible evaluation sources: {name}"
            )

        row = {
            "configuration": name,
            "method": method,
            "evaluation_run_id": eval_id,
        }

        for metric in METRICS:

            block = summary["metrics"][metric]

            for averaging in (
                "micro_average",
                "macro_average",
            ):

                for measure in (
                    "precision",
                    "recall",
                    "f1",
                ):

                    key = f"{metric}_{averaging}_{measure}"

                    row[key] = block[averaging][measure]

            for field in FIELDS:

                values = block["per_field"][field]

                field_rows.append({
                    "configuration": name,
                    "field_name": field,
                    "metric": metric,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1"],
                })

        row["processing_seconds"] = (
            None
            if name == "offline_policy"
            else summary["processing_time_statistics"][
                "total_seconds"
            ]
        )

        row["runtime_measured"] = (
            name != "offline_policy"
        )

        aggregate_rows.append(row)

    index = {
        row["configuration"]: row
        for row in aggregate_rows
    }

    offline = index["offline_policy"]
    integrated = index["integrated_policy"]
    full = index["full"]
    baseline = index["baseline"]

    for metric in METRICS:
        for averaging in (
            "micro_average",
            "macro_average",
        ):
            for measure in (
                "precision",
                "recall",
                "f1",
            ):
                key = f"{metric}_{averaging}_{measure}"

                if abs(
                    offline[key] - integrated[key]
                ) > 1e-12:
                    raise ValueError(
                        f"Offline/integrated mismatch: {key}"
                    )

    if len(aggregate_rows) != 8:
        raise ValueError("Incomplete experiment coverage")

    if len(field_rows) != 120:
        raise ValueError("Incomplete field metric coverage")

    joint_key = "joint_micro_average_f1"

    best_joint = max(
        row[joint_key]
        for row in aggregate_rows
        if row["runtime_measured"]
    )

    if abs(integrated[joint_key] - best_joint) > 1e-12:
        raise ValueError(
            "Integrated policy is not the best measured joint F1"
        )

    runtime_reduction = (
        1
        - integrated["processing_seconds"]
        / full["processing_seconds"]
    )

    joint_gain = (
        integrated[joint_key]
        - baseline[joint_key]
    )

    after = {
        name: sha256_file(path)
        for name, path in paths.items()
    }

    if before != after:
        raise RuntimeError(
            "Evaluation input files changed"
        )

    report = {
        "version": VERSION,
        "run_id": run_id,
        "dataset_split": "development",
        "experiment_count": len(aggregate_rows),
        "field_metric_row_count": len(field_rows),
        "evaluation_input_hashes": before,
        "evaluation_inputs_unchanged": True,
        "offline_integrated_metrics_equal": True,
        "recommended_configuration": "integrated_policy",
        "joint_f1_gain_over_baseline": joint_gain,
        "runtime_reduction_vs_full": runtime_reduction,
        "ground_truth_annotations_read_by_report": False,
        "held_out_test_accessed": False,
        "aggregate_results": aggregate_rows,
        "per_field_results": field_rows,
        "limitations": [
            "Configuration selected using development results.",
            "Baseline runtime excludes cached OCR generation.",
            "Offline policy runtime was not measured.",
            "Runtime values are not cold-start benchmarks.",
            "Purchase order extraction remains weak.",
            "Independent branch merging may introduce cross-field conflicts.",
            "Held-out generalization has not yet been measured.",
        ],
    }

    lines = [
        "# Development Ablation Study",
        "",
        "| Configuration | Text F1 | Localization F1 | Joint F1 | Processing seconds |",
        "|---|---:|---:|---:|---:|",
    ]

    for row in aggregate_rows:

        runtime = row["processing_seconds"]

        runtime_text = (
            "Not measured"
            if runtime is None
            else f"{runtime:.3f}"
        )

        lines.append(
            f"| {row['configuration']} "
            f"| {row['text_micro_average_f1']:.2%} "
            f"| {row['localization_micro_average_f1']:.2%} "
            f"| {row['joint_micro_average_f1']:.2%} "
            f"| {runtime_text} |"
        )

    lines.extend([
        "",
        "## Recommended configuration",
        "",
        "Integrated field policy with bounding-box refinement.",
        "",
        "- Invoice date and invoice number: control + sparse OCR.",
        "- Total amount, amount due and purchase order: control OCR.",
        "- No contrast OCR in the selected configuration.",
        "",
        f"Joint F1 gain: {joint_gain * 100:.2f} percentage points.",
        f"Runtime reduction versus full improved: {runtime_reduction:.2%}.",
        "",
        "## Limitations",
        "",
    ])

    lines.extend(
        f"- {item}"
        for item in report["limitations"]
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}-",
            dir=OUTPUT_ROOT,
        )
    )

    try:
        save_json(
            temporary / "ablation_summary.json",
            report,
        )

        write_csv(
            temporary / "aggregate_ablation.csv",
            aggregate_rows,
        )

        write_csv(
            temporary / "per_field_ablation.csv",
            field_rows,
        )

        (
            temporary / "ablation_report.md"
        ).write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        temporary.rename(output)

    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print("\nDEVELOPMENT ABLATION REPORT")
    print("=" * 65)
    print("Configurations:", len(aggregate_rows))
    print("Per-field metric rows:", len(field_rows))
    print("Offline/integrated metrics equal: True")
    print("Evaluation inputs unchanged: True")
    print("Recommended configuration: integrated_policy")
    print(f"Joint F1: {integrated[joint_key]:.2%}")
    print(f"Joint F1 gain: {joint_gain * 100:.2f} pp")
    print(f"Runtime reduction: {runtime_reduction:.2%}")
    print("Held-out test accessed: False")
    print("Output:", output)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate development ablation evaluations."
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    build_report(args.run_id)


if __name__ == "__main__":
    main()
