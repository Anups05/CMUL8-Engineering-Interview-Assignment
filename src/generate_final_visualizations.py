
"""Generate publication-ready charts from finalized experiment reports.

Run using an isolated Matplotlib environment:

uv run --no-project --python 3.11 --with matplotlib==3.11.2 \
    python src/generate_final_visualizations.py \
    --run-id final_results_v1

No OCR, extraction, evaluation or original annotation access.
"""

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

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = ROOT / "reports/visualizations"

VERSION = "1.0"

EXPECTED_MATPLOTLIB_VERSION = "3.11.2"

DPI = 300

EXPECTED_FREEZE_SHA256 = (
    "5bc262be0cfc425a14906782800a5f699"
    "e43d4ee84d8bf1306b97278c027d88f"
)

METRICS = (
    "text",
    "localization",
    "joint",
)

METRIC_LABELS = (
    "Text",
    "Localization",
    "Joint",
)

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

FIELD_LABELS = (
    "Invoice date",
    "Invoice number",
    "Total amount",
    "Amount due",
    "Purchase order",
)

COLORS = {
    "baseline": "#94A3B8",
    "improved": "#2563EB",
    "human_reviewed": "#059669",
    "positive": "#059669",
    "negative": "#DC2626",
    "neutral": "#64748B",
    "highlight": "#D97706",
    "text": "#172033",
    "grid": "#E2E8F0",
}

TEST_ROOT = (
    ROOT
    / "reports/evaluation/test"
    / "held_out_evaluation_v1"
)

REVIEW_ROOT = (
    ROOT
    / "reports/human_review"
    / "subset_evaluation_v1"
)

FAILURE_ROOT = (
    ROOT
    / "reports/failure_analysis"
    / "held_out_final_analysis_v1"
)

ABLATION_ROOT = (
    ROOT
    / "reports/ablation/development"
    / "ablation_dev_v1"
)

INPUT_PATHS = {
    "test_baseline":
        TEST_ROOT / "baseline_summary.json",

    "test_improved":
        TEST_ROOT / "improved_summary.json",

    "test_manifest":
        TEST_ROOT / "evaluation_manifest.json",

    "development_baseline":
        ROOT
        / "reports/evaluation/development/baseline"
        / "baseline_eval_v1/summary.json",

    "development_improved":
        ROOT
        / "reports/evaluation/development/improved"
        / "field_policy_integrated_eval_v1/summary.json",

    "review_baseline":
        REVIEW_ROOT / "baseline_summary.json",

    "review_improved":
        REVIEW_ROOT / "improved_summary.json",

    "review_human":
        REVIEW_ROOT / "human_reviewed_summary.json",

    "review_manifest":
        REVIEW_ROOT / "evaluation_manifest.json",

    "ablation_summary":
        ABLATION_ROOT / "ablation_summary.json",

    "ablation_csv":
        ABLATION_ROOT / "aggregate_ablation.csv",

    "failure_summary":
        FAILURE_ROOT / "summary.json",

    "failure_causes":
        FAILURE_ROOT / "root_cause_distribution.csv",

    "comparison":
        ROOT
        / "reports/comparison/test"
        / "held_out_comparison_v1/comparison.json",

    "final_freeze":
        ROOT / "artifacts/freezes/final_pipeline_v1.json",

    "pyproject":
        ROOT / "pyproject.toml",

    "lockfile":
        ROOT / "uv.lock",
}

EXPECTED_CHARTS = (
    "01_held_out_micro_metrics.png",
    "02_held_out_macro_f1.png",
    "03_per_field_joint_f1.png",
    "04_development_vs_test.png",
    "05_ablation_study.png",
    "06_human_review_comparison.png",
    "07_joint_error_comparison.png",
    "08_root_cause_distribution.png",
    "09_document_improvement.png",
)

LIMITATIONS = [
    "Held-out results describe the frozen pipeline on "
    "150 test invoices, not all possible invoice layouts.",

    "Development localization and joint evaluation "
    "exclude seven reference and seven prediction "
    "occurrences because of dimension mismatches.",

    "Development and held-out splits contain different "
    "documents and field distributions.",

    "The 20-document human review subset is purposively "
    "selected and is not statistically representative.",

    "Human review was AI-assisted and was not an "
    "independent blinded assessment.",

    "The 12 qualitative root-cause cases are diagnostic "
    "examples, not population-wide error frequencies.",

    "Ablation charts compare extraction quality rather "
    "than incomparable processing-time scopes.",

    "No pipeline modifications or post-test tuning "
    "were performed during visualization.",
]


# ============================================================
# Validation and file utilities
# ============================================================


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    payload = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    require(
        isinstance(payload, dict),
        f"Expected JSON object: {path}",
    )

    return payload


def load_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        return list(csv.DictReader(handle))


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


def validate_run_id(run_id):

    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        f"Invalid run ID: {run_id}",
    )


def percent(value):

    value = float(value)

    require(
        math.isfinite(value)
        and 0.0 <= value <= 1.0,
        f"Invalid metric ratio: {value}",
    )

    return value * 100.0


def close_enough(first, second):

    return math.isclose(
        float(first),
        float(second),
        rel_tol=1e-8,
        abs_tol=1e-8,
    )


def document_count(payload):

    if "document_count" in payload:

        return payload["document_count"]

    return payload["documents_evaluated"]


def metric_value(
    payload,
    metric,
    average="micro_average",
    measure="f1",
):

    return percent(
        payload["metrics"][metric][average][measure]
    )


def validate_metric_counts(metric, label):

    for key in ("tp", "fp", "fn"):

        require(
            type(metric[key]) is int
            and metric[key] >= 0,
            f"Invalid matching count: {label}/{key}",
        )

    tp = metric["tp"]
    fp = metric["fp"]
    fn = metric["fn"]

    require(
        tp + fp == metric["prediction_support"],
        f"Prediction support mismatch: {label}",
    )

    require(
        tp + fn == metric["ground_truth_support"],
        f"Ground-truth support mismatch: {label}",
    )

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else 0.0
    )

    for name, expected in (
        ("precision", precision),
        ("recall", recall),
        ("f1", f1),
    ):

        require(
            close_enough(metric[name], expected),
            f"Metric accounting mismatch: {label}/{name}",
        )


def validate_evaluation(
    payload,
    expected_split,
    expected_method,
    expected_documents,
):

    require(
        payload["dataset_split"] == expected_split,
        "Evaluation split mismatch.",
    )

    require(
        payload["method"] == expected_method,
        "Evaluation method mismatch.",
    )

    require(
        document_count(payload) == expected_documents,
        "Evaluation document count mismatch.",
    )

    require(
        set(payload["selected_fields"]) == set(FIELDS),
        "Selected field mismatch.",
    )

    require(
        close_enough(payload["iou_threshold"], 0.5),
        "Unexpected IoU threshold.",
    )

    require(
        payload["metric_accounting_passed"] is True,
        "Metric accounting was not verified.",
    )

    for name in METRICS:

        metric = payload["metrics"][name]

        validate_metric_counts(
            metric["micro_average"],
            name,
        )

        require(
            set(metric["per_field"]) == set(FIELDS),
            f"Per-field coverage mismatch: {name}",
        )

        for field in FIELDS:

            validate_metric_counts(
                metric["per_field"][field],
                f"{name}/{field}",
            )

        for key in (
            "tp",
            "fp",
            "fn",
            "prediction_support",
            "ground_truth_support",
        ):

            expected = sum(
                metric["per_field"][field][key]
                for field in FIELDS
            )

            require(
                metric["micro_average"][key] == expected,
                f"Aggregate accounting mismatch: {name}/{key}",
            )

        for measure in (
            "precision",
            "recall",
            "f1",
        ):

            expected = sum(
                metric["per_field"][field][measure]
                for field in FIELDS
            ) / len(FIELDS)

            require(
                close_enough(
                    metric["macro_average"][measure],
                    expected,
                ),
                f"Macro accounting mismatch: {name}/{measure}",
            )


def validate_comparable(payloads):

    reference = payloads[0]

    for payload in payloads[1:]:

        require(
            document_count(payload)
            == document_count(reference),
            "Comparison document counts differ.",
        )

        require(
            payload["ground_truth_count"]
            == reference["ground_truth_count"],
            "Comparison ground-truth counts differ.",
        )

        require(
            payload["split_sha256"]
            == reference["split_sha256"],
            "Comparison split fingerprints differ.",
        )

        require(
            payload["field_config_sha256"]
            == reference["field_config_sha256"],
            "Comparison field fingerprints differ.",
        )

        for metric in METRICS:

            first = reference["metrics"][metric]
            second = payload["metrics"][metric]

            for field in FIELDS:

                require(
                    first["per_field"][field][
                        "ground_truth_support"
                    ]
                    == second["per_field"][field][
                        "ground_truth_support"
                    ],
                    "Comparison field support differs.",
                )


# ============================================================
# Source fingerprint protection
# ============================================================


def protect_file(path, fingerprints):

    path = path.resolve()

    require(
        path.is_relative_to(ROOT),
        f"Input escapes project root: {path}",
    )

    require(
        path.is_file(),
        f"Missing input file: {path}",
    )

    digest = sha256_file(path)

    if path in fingerprints:

        require(
            fingerprints[path] == digest,
            f"Input changed during verification: {path}",
        )

    fingerprints[path] = digest

    return digest


def verify_inventory(
    directory,
    inventory,
    fingerprints,
):

    require(
        isinstance(inventory, dict)
        and bool(inventory),
        "Missing fingerprint inventory.",
    )

    for filename, expected in inventory.items():

        relative = Path(filename)

        require(
            not relative.is_absolute(),
            "Absolute fingerprint path is not allowed.",
        )

        path = (directory / relative).resolve()

        require(
            path.is_relative_to(directory.resolve()),
            f"Fingerprint path escapes directory: {path}",
        )

        require(
            protect_file(path, fingerprints) == expected,
            f"Fingerprint mismatch: {path}",
        )


def verify_unchanged(fingerprints):

    for path, expected in fingerprints.items():

        require(
            sha256_file(path) == expected,
            f"Protected input changed: {path}",
        )


def load_inputs():

    fingerprints = {}

    data = {}

    for name, path in INPUT_PATHS.items():

        protect_file(path, fingerprints)

        if path.suffix == ".json":

            data[name] = load_json(path)

        elif path.suffix == ".csv":

            data[name] = load_csv(path)

    require(
        fingerprints[
            INPUT_PATHS["final_freeze"].resolve()
        ] == EXPECTED_FREEZE_SHA256,
        "Final freeze fingerprint mismatch.",
    )

    freeze = data["final_freeze"]

    require(
        freeze["final_test_freeze"] is True,
        "Final pipeline freeze is missing.",
    )

    require(
        freeze["freeze_validation_passed"] is True,
        "Final pipeline freeze is invalid.",
    )

    for group in (
        "source_and_configuration_hashes",
        "input_artifact_hashes",
        "baseline_cache_hashes",
    ):

        verify_inventory(
            ROOT,
            freeze[group],
            fingerprints,
        )

    manifest = data["test_manifest"]

    require(
        manifest["evaluation_completed"] is True,
        "Held-out evaluation is incomplete.",
    )

    require(
        manifest["prediction_tuning_performed"] is False,
        "Post-test tuning detected.",
    )

    verify_inventory(
        TEST_ROOT,
        manifest["output_sha256"],
        fingerprints,
    )

    verify_inventory(
        ROOT,
        manifest["evaluation_input_sha256"],
        fingerprints,
    )

    failure = data["failure_summary"]

    require(
        failure["finalization_completed"] is True,
        "Final failure analysis is incomplete.",
    )

    require(
        failure["prediction_tuning_performed"] is False,
        "Failure analysis tuning detected.",
    )

    verify_inventory(
        FAILURE_ROOT,
        failure["output_sha256"],
        fingerprints,
    )

    comparison = data["comparison"]

    require(
        comparison["comparison_completed"] is True,
        "Held-out comparison is incomplete.",
    )

    verify_inventory(
        INPUT_PATHS["comparison"].parent,
        comparison["output_sha256"],
        fingerprints,
    )

    verify_inventory(
        ROOT,
        comparison["input_sha256"],
        fingerprints,
    )

    protect_file(
        Path(__file__),
        fingerprints,
    )

    return data, fingerprints


# ============================================================
# Experiment validation
# ============================================================


def validate_inputs(data):

    specifications = (
        ("test_baseline", "test", "baseline", 150),
        ("test_improved", "test", "improved", 150),

        (
            "development_baseline",
            "development",
            "baseline",
            200,
        ),

        (
            "development_improved",
            "development",
            "improved",
            200,
        ),

        (
            "review_baseline",
            "development",
            "baseline",
            20,
        ),

        (
            "review_improved",
            "development",
            "improved",
            20,
        ),

        (
            "review_human",
            "development",
            "human_reviewed",
            20,
        ),
    )

    for key, split, method, count in specifications:

        validate_evaluation(
            data[key],
            split,
            method,
            count,
        )

    for keys in (
        ("test_baseline", "test_improved"),

        (
            "development_baseline",
            "development_improved",
        ),

        (
            "review_baseline",
            "review_improved",
            "review_human",
        ),
    ):

        validate_comparable(
            [data[key] for key in keys]
        )

    for key in (
        "test_baseline",
        "test_improved",
    ):

        require(
            data[key]["ground_truth_count"] == 494,
            "Held-out ground-truth count mismatch.",
        )

        require(
            data[key]["prediction_tuning_performed"]
            is False,
            "Held-out prediction tuning detected.",
        )

    review_ids = data["review_baseline"]["document_ids"]

    require(
        len(review_ids) == len(set(review_ids)) == 20,
        "Invalid human review document coverage.",
    )

    for key in (
        "review_baseline",
        "review_improved",
        "review_human",
    ):

        require(
            set(data[key]["document_ids"])
            == set(review_ids),
            "Human review document identities differ.",
        )

        require(
            data[key]["ground_truth_count"] == 62,
            "Human review ground-truth count mismatch.",
        )

    ablation = data["ablation_summary"]

    require(
        ablation["experiment_count"] == 8,
        "Unexpected ablation experiment count.",
    )

    require(
        ablation["recommended_configuration"]
        == "integrated_policy",
        "Unexpected recommended configuration.",
    )

    rows = data["ablation_csv"]

    require(
        len(rows) == 8,
        "Ablation CSV must contain eight configurations.",
    )

    names = [
        row["configuration"]
        for row in rows
    ]

    require(
        len(set(names)) == 8,
        "Duplicate ablation configurations.",
    )

    require(
        "integrated_policy" in names,
        "Integrated configuration missing.",
    )

    for row in rows:

        percent(row["joint_micro_average_f1"])

    summary_rows = {
        row["configuration"]: row
        for row in ablation["aggregate_results"]
    }

    require(
        set(summary_rows) == set(names),
        "Ablation JSON and CSV configurations differ.",
    )

    for row in rows:

        require(
            close_enough(
                row["joint_micro_average_f1"],
                summary_rows[row["configuration"]][
                    "joint_micro_average_f1"
                ],
            ),
            "Ablation JSON and CSV metrics differ.",
        )

    failure = data["failure_summary"]

    require(
        failure["reviewed_case_count"] == 12,
        "Unexpected qualitative review count.",
    )

    cause_rows = data["failure_causes"]

    require(
        len(cause_rows) == 7,
        "Unexpected root-cause category count.",
    )

    causes = {
        row["root_cause"]: int(row["count"])
        for row in cause_rows
    }

    require(
        len(causes) == len(cause_rows),
        "Duplicate root-cause categories.",
    )

    require(
        sum(causes.values()) == 12,
        "Root-cause accounting mismatch.",
    )

    require(
        causes == {
            row["root_cause"]: row["count"]
            for row in failure["root_cause_distribution"]
        },
        "Root-cause CSV and JSON differ.",
    )

    directions = failure["document_directions"]

    require(
        len(directions) == 3,
        "Unexpected document direction categories.",
    )

    require(
        all(
            type(value) is int and value >= 0
            for value in directions.values()
        ),
        "Invalid document direction count.",
    )

    require(
        sum(directions.values()) == 150,
        "Document direction accounting mismatch.",
    )

    for key, method in (
        ("test_baseline", "baseline"),
        ("test_improved", "improved"),
    ):

        joint = data[key]["metrics"]["joint"][
            "micro_average"
        ]

        require(
            joint["fp"] + joint["fn"]
            == failure[f"{method}_joint_error_count"],
            "Joint error accounting mismatch.",
        )


# ============================================================
# Visualization styling
# ============================================================


def configure_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelcolor": COLORS["text"],
        "axes.edgecolor": COLORS["grid"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.7,
        "text.color": COLORS["text"],
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
    })


def make_figure(
    title,
    subtitle,
    figsize=(11, 6.5),
):

    fig, ax = plt.subplots(figsize=figsize)

    fig.suptitle(
        title,
        x=0.08,
        y=0.96,
        ha="left",
        fontsize=19,
        fontweight="bold",
    )

    fig.text(
        0.08,
        0.90,
        subtitle,
        fontsize=10,
        color=COLORS["neutral"],
    )

    return fig, ax


def save_chart(
    fig,
    path,
    footer,
    horizontal=False,
):

    try:

        fig.text(
            0.08,
            0.035,
            footer,
            fontsize=9,
            color=COLORS["neutral"],
            wrap=True,
        )

        fig.tight_layout(
            rect=(
                0.04,
                0.10,
                0.98,
                0.86,
            )
        )

        fig.savefig(
            path,
            format="png",
            dpi=DPI,
        )

        require(
            path.stat().st_size > 1000,
            f"Unexpectedly small chart: {path}",
        )

        with path.open("rb") as handle:

            require(
                handle.read(8) == b"\x89PNG\r\n\x1a\n",
                f"Invalid PNG output: {path}",
            )

    finally:

        plt.close(fig)


def grouped_bars(
    ax,
    labels,
    series,
    ylabel="Score (%)",
    percentage=True,
):

    count = len(series)

    width = min(0.75 / count, 0.32)

    positions = list(range(len(labels)))

    highest = 0.0

    for index, (name, values, color) in enumerate(series):

        offset = (
            index - (count - 1) / 2
        ) * width

        bars = ax.bar(
            [position + offset for position in positions],
            values,
            width=width,
            color=color,
            label=name,
        )

        highest = max(highest, max(values))

        labels_text = [
            f"{value:.1f}" if percentage else f"{value:d}"
            for value in values
        ]

        ax.bar_label(
            bars,
            labels=labels_text,
            padding=4,
            fontsize=9,
        )

    ax.set_xticks(
        positions,
        labels,
    )

    ax.set_ylabel(ylabel)

    if percentage:

        ax.set_ylim(0, 110)

        ax.set_yticks(
            [0, 20, 40, 60, 80, 100]
        )

    else:

        ax.set_ylim(
            0,
            max(1, highest * 1.20),
        )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=count,
    )


# ============================================================
# Chart 01: Held-out micro metrics
# ============================================================


def plot_test_micro(data, output):

    baseline = data["test_baseline"]

    improved = data["test_improved"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6),
        sharey=True,
    )

    fig.suptitle(
        "Held-out extraction performance",
        fontsize=20,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.97,
    )

    fig.text(
        0.06,
        0.91,
        "150 held-out invoices | 494 reference fields",
        color=COLORS["neutral"],
    )

    measures = (
        "precision",
        "recall",
        "f1",
    )

    for ax, metric, label in zip(
        axes,
        METRICS,
        METRIC_LABELS,
    ):

        grouped_bars(
            ax,
            ["Precision", "Recall", "F1"],
            [
                (
                    "Baseline",
                    [
                        metric_value(
                            baseline,
                            metric,
                            measure=measure,
                        )
                        for measure in measures
                    ],
                    COLORS["baseline"],
                ),
                (
                    "Improved",
                    [
                        metric_value(
                            improved,
                            metric,
                            measure=measure,
                        )
                        for measure in measures
                    ],
                    COLORS["improved"],
                ),
            ],
        )

        ax.set_title(
            label,
            pad=28,
            fontsize=13,
        )

        if ax is not axes[0]:

            ax.set_ylabel("")

    save_chart(
        fig,
        output / EXPECTED_CHARTS[0],
        "Micro averages | Normalized exact text match | "
        "Localization IoU threshold = 0.50",
    )


# ============================================================
# Chart 02: Held-out macro F1
# ============================================================


def plot_test_macro(data, output):

    fig, ax = make_figure(
        "Held-out macro F1",
        "Equal weighting across the five selected fields",
    )

    grouped_bars(
        ax,
        METRIC_LABELS,
        [
            (
                "Baseline",
                [
                    metric_value(
                        data["test_baseline"],
                        metric,
                        "macro_average",
                    )
                    for metric in METRICS
                ],
                COLORS["baseline"],
            ),
            (
                "Improved",
                [
                    metric_value(
                        data["test_improved"],
                        metric,
                        "macro_average",
                    )
                    for metric in METRICS
                ],
                COLORS["improved"],
            ),
        ],
        ylabel="Macro F1 (%)",
    )

    save_chart(
        fig,
        output / EXPECTED_CHARTS[1],
        "Macro F1 gives each field type equal importance.",
    )


# ============================================================
# Chart 03: Per-field joint F1
# ============================================================


def plot_per_field(data, output):

    fig, ax = make_figure(
        "Joint extraction F1 by field",
        "Held-out evaluation | 150 invoices",
        figsize=(12, 7),
    )

    baseline = data["test_baseline"]["metrics"][
        "joint"
    ]["per_field"]

    improved = data["test_improved"]["metrics"][
        "joint"
    ]["per_field"]

    positions = list(range(len(FIELDS)))

    width = 0.32

    for name, values, offset, color in (
        (
            "Baseline",
            baseline,
            -width / 2,
            COLORS["baseline"],
        ),
        (
            "Improved",
            improved,
            width / 2,
            COLORS["improved"],
        ),
    ):

        bars = ax.barh(
            [position + offset for position in positions],
            [
                percent(values[field]["f1"])
                for field in FIELDS
            ],
            height=width,
            label=name,
            color=color,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=5,
        )

    ax.set_yticks(
        positions,
        FIELD_LABELS,
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 105)

    ax.set_xlabel("Joint F1 (%)")

    ax.grid(False, axis="y")
    ax.grid(True, axis="x")

    ax.legend(loc="lower right")

    save_chart(
        fig,
        output / EXPECTED_CHARTS[2],
        "Purchase order performance regresses; "
        "the chart retains all five fields.",
    )


# ============================================================
# Chart 04: Development vs held-out
# ============================================================


def plot_generalization(data, output):

    fig, ax = make_figure(
        "Development versus held-out performance",
        "Development: 200 invoices | Held-out: 150 invoices",
        figsize=(12, 7),
    )

    grouped_bars(
        ax,
        [
            "Development\nbaseline",
            "Development\nimproved",
            "Held-out\nbaseline",
            "Held-out\nimproved",
        ],
        [
            (
                label,
                [
                    metric_value(
                        data[key],
                        metric,
                    )
                    for key in (
                        "development_baseline",
                        "development_improved",
                        "test_baseline",
                        "test_improved",
                    )
                ],
                color,
            )
            for metric, label, color in zip(
                METRICS,
                METRIC_LABELS,
                (
                    COLORS["baseline"],
                    COLORS["human_reviewed"],
                    COLORS["improved"],
                ),
            )
        ],
        ylabel="Micro F1 (%)",
    )

    save_chart(
        fig,
        output / EXPECTED_CHARTS[3],
        "Different document populations; development "
        "localization/joint metrics exclude seven "
        "reference and seven prediction occurrences.",
    )


# ============================================================
# Chart 05: Ablation study
# ============================================================


def plot_ablation(data, output):

    rows = sorted(
        data["ablation_csv"],
        key=lambda row: float(
            row["joint_micro_average_f1"]
        ),
    )

    labels = [
        row["configuration"]
        .replace("_", " ")
        .title()
        for row in rows
    ]

    values = [
        percent(row["joint_micro_average_f1"])
        for row in rows
    ]

    colors = [
        COLORS["improved"]
        if row["configuration"] == "integrated_policy"
        else COLORS["baseline"]
        if row["configuration"] == "baseline"
        else COLORS["neutral"]
        for row in rows
    ]

    fig, ax = make_figure(
        "Development ablation study",
        "Eight evaluated configurations | Joint micro F1",
        figsize=(12, 7.5),
    )

    bars = ax.barh(
        labels,
        values,
        color=colors,
        height=0.65,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5,
    )

    ax.set_xlim(0, 65)

    ax.set_xlabel("Joint micro F1 (%)")

    ax.grid(False, axis="y")
    ax.grid(True, axis="x")

    save_chart(
        fig,
        output / EXPECTED_CHARTS[4],
        "Blue identifies the selected integrated field "
        "policy. Offline and integrated policy results "
        "are equivalent, not independent experiments.",
    )


# ============================================================
# Chart 06: Human review
# ============================================================


def plot_human_review(data, output):

    fig, ax = make_figure(
        "Effect of human annotation review",
        "Same 20 development invoices | 62 reference fields",
        figsize=(12, 7),
    )

    grouped_bars(
        ax,
        METRIC_LABELS,
        [
            (
                "Baseline",
                [
                    metric_value(
                        data["review_baseline"],
                        metric,
                    )
                    for metric in METRICS
                ],
                COLORS["baseline"],
            ),
            (
                "Improved",
                [
                    metric_value(
                        data["review_improved"],
                        metric,
                    )
                    for metric in METRICS
                ],
                COLORS["improved"],
            ),
            (
                "Human reviewed",
                [
                    metric_value(
                        data["review_human"],
                        metric,
                    )
                    for metric in METRICS
                ],
                COLORS["human_reviewed"],
            ),
        ],
        ylabel="Micro F1 (%)",
    )

    save_chart(
        fig,
        output / EXPECTED_CHARTS[5],
        "Purposive, non-representative development "
        "subset. AI-assisted human review; "
        "not an independent blinded assessment.",
    )


# ============================================================
# Chart 07: Joint error comparison
# ============================================================


def plot_joint_errors(data, output):

    baseline = data["test_baseline"]["metrics"][
        "joint"
    ]["micro_average"]

    improved = data["test_improved"]["metrics"][
        "joint"
    ]["micro_average"]

    fig, ax = make_figure(
        "Joint matching outcomes",
        "Held-out evaluation | Field occurrence counts",
    )

    grouped_bars(
        ax,
        [
            "True positives",
            "False positives",
            "False negatives",
        ],
        [
            (
                "Baseline",
                [
                    baseline[key]
                    for key in ("tp", "fp", "fn")
                ],
                COLORS["baseline"],
            ),
            (
                "Improved",
                [
                    improved[key]
                    for key in ("tp", "fp", "fn")
                ],
                COLORS["improved"],
            ),
        ],
        ylabel="Field occurrences",
        percentage=False,
    )

    save_chart(
        fig,
        output / EXPECTED_CHARTS[6],
        "More correct values are recovered, but false "
        "positives also increase. FP and FN are matching "
        "outcomes, not necessarily distinct mistakes.",
    )


# ============================================================
# Chart 08: Root-cause distribution
# ============================================================


def plot_root_causes(data, output):

    rows = sorted(
        data["failure_causes"],
        key=lambda row: (
            int(row["count"]),
            row["root_cause"],
        ),
    )

    labels = [
        row["root_cause"]
        .replace("_", " ")
        .capitalize()
        for row in rows
    ]

    counts = [
        int(row["count"])
        for row in rows
    ]

    fig, ax = make_figure(
        "Qualitative failure root causes",
        "12 selected diagnostic cases from held-out invoices",
        figsize=(12, 7.5),
    )

    bars = ax.barh(
        labels,
        counts,
        color=[
            COLORS["highlight"]
            if row["root_cause"]
            == "wrong_field_association"
            else COLORS["neutral"]
            for row in rows
        ],
        height=0.65,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{count} ({count / 12 * 100:.1f}%)"
            for count in counts
        ],
        padding=6,
    )

    ax.set_xlim(
        0,
        max(counts) + 2,
    )

    ax.set_xlabel("Reviewed cases")

    ax.set_xticks(
        range(max(counts) + 1)
    )

    ax.grid(False, axis="y")
    ax.grid(True, axis="x")

    save_chart(
        fig,
        output / EXPECTED_CHARTS[7],
        "AI-assisted root-cause assessments, not "
        "independently human-verified. Sample frequencies "
        "must not be generalized to all failures.",
    )


# ============================================================
# Chart 09: Document-level improvement
# ============================================================


def plot_document_directions(data, output):

    directions = data["failure_summary"][
        "document_directions"
    ]

    rows = list(directions.items())

    labels = [
        name.replace("_", " ").capitalize()
        for name, _ in rows
    ]

    counts = [
        count
        for _, count in rows
    ]

    def direction_color(name):

        name = name.lower()

        if name in (
            "improved",
            "better",
            "increased",
            "positive",
        ):

            return COLORS["positive"]

        if name in (
            "regressed",
            "worse",
            "decreased",
            "negative",
        ):

            return COLORS["negative"]

        return COLORS["neutral"]

    fig, ax = make_figure(
        "Document-level joint F1 changes",
        "Comparison across all 150 held-out invoices",
    )

    bars = ax.bar(
        labels,
        counts,
        color=[
            direction_color(name)
            for name, _ in rows
        ],
        width=0.55,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{count}\n({count / 150 * 100:.1f}%)"
            for count in counts
        ],
        padding=6,
    )

    ax.set_ylim(
        0,
        max(counts) * 1.30,
    )

    ax.set_ylabel("Invoices")

    save_chart(
        fig,
        output / EXPECTED_CHARTS[8],
        "Direction counts use the finalized document-level "
        "joint F1 comparison. They do not describe "
        "the magnitude of individual changes.",
    )


# ============================================================
# Summary and chart metadata
# ============================================================


def build_summary(
    run_id,
    data,
    fingerprints,
    output,
):

    baseline = data["test_baseline"]

    improved = data["test_improved"]

    metrics = {}

    for metric in METRICS:

        metrics[metric] = {}

        for average in (
            "micro_average",
            "macro_average",
        ):

            metrics[metric][average] = {}

            for measure in (
                "precision",
                "recall",
                "f1",
            ):

                before = metric_value(
                    baseline,
                    metric,
                    average,
                    measure,
                )

                after = metric_value(
                    improved,
                    metric,
                    average,
                    measure,
                )

                metrics[metric][average][measure] = {
                    "baseline_percent": before,
                    "improved_percent": after,
                    "change_percentage_points":
                        after - before,
                }

    return {
        "schema_version": VERSION,

        "run_id": run_id,

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "matplotlib_version":
            matplotlib.__version__,

        "rendering_backend":
            matplotlib.get_backend(),

        "dpi": DPI,

        "chart_count": len(EXPECTED_CHARTS),

        "held_out_document_count": 150,

        "development_document_count": 200,

        "human_review_document_count": 20,

        "qualitative_case_count": 12,

        "held_out_metrics": metrics,

        "document_directions":
            data["failure_summary"][
                "document_directions"
            ],

        "selected_ablation_configuration":
            data["ablation_summary"][
                "recommended_configuration"
            ],

        "input_sha256": {
            path.relative_to(ROOT).as_posix(): digest
            for path, digest in sorted(
                fingerprints.items()
            )
        },

        "output_sha256": {
            filename: sha256_file(output / filename)
            for filename in EXPECTED_CHARTS
        },

        "limitations": LIMITATIONS,

        "inputs_unchanged": True,

        "frozen_pipeline_unchanged": True,

        "new_annotation_access": False,

        "ocr_rerun": False,

        "evaluation_rerun": False,

        "prediction_tuning_performed": False,

        "visualization_completed": True,
    }


# ============================================================
# Main runner
# ============================================================


def run_visualizations(run_id):

    validate_run_id(run_id)

    require(
        matplotlib.__version__
        == EXPECTED_MATPLOTLIB_VERSION,
        "Unexpected Matplotlib version.",
    )

    output = OUTPUT_ROOT / run_id

    require(
        not output.exists(),
        f"Visualization run already exists: {output}",
    )

    print("FINAL RESULT VISUALIZATIONS")
    print("=" * 65)

    data, fingerprints = load_inputs()

    validate_inputs(data)

    print("PASS: Source fingerprints")
    print("PASS: Frozen pipeline integrity")
    print("PASS: Evaluation metric accounting")
    print("PASS: Comparable ground-truth support")
    print("PASS: Ablation accounting")
    print("PASS: Human review coverage")
    print("PASS: Failure analysis accounting")

    configure_style()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    generators = (
        plot_test_micro,
        plot_test_macro,
        plot_per_field,
        plot_generalization,
        plot_ablation,
        plot_human_review,
        plot_joint_errors,
        plot_root_causes,
        plot_document_directions,
    )

    try:

        for generator, filename in zip(
            generators,
            EXPECTED_CHARTS,
        ):

            generator(
                data,
                temporary,
            )

            print(f"PASS: {filename}")

        require(
            {
                path.name
                for path in temporary.iterdir()
            } == set(EXPECTED_CHARTS),
            "Unexpected visualization output inventory.",
        )

        verify_unchanged(fingerprints)

        summary = build_summary(
            run_id,
            data,
            fingerprints,
            temporary,
        )

        save_json(
            temporary / "summary.json",
            summary,
        )

        verify_unchanged(fingerprints)

        require(
            not output.exists(),
            "Output directory appeared during generation.",
        )

        temporary.rename(output)

    except BaseException:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

        raise

    finally:

        plt.close("all")

    print("\nCharts generated:", len(EXPECTED_CHARTS))

    print(
        "Protected input fingerprints:",
        len(fingerprints),
    )

    print("Resolution:", DPI, "DPI")

    print("PASS: Protected inputs unchanged")
    print("PASS: Frozen pipeline unchanged")

    print("New annotation access: False")
    print("OCR rerun: False")
    print("Evaluation rerun: False")
    print("Prediction tuning: False")

    print(f"\nOutput: {output}")

    print("\nFINAL VISUALIZATIONS: PASSED")

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:

        run_visualizations(
            args.run_id
        )

    except Exception as exc:

        parser.exit(
            2,
            f"VISUALIZATION FAILED: {exc}\n",
        )


if __name__ == "__main__":

    main()
