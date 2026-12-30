
import argparse
import hashlib
import json
import math
import os
import re

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = ROOT / "artifacts" / "freezes"

VERSION = "1.0"

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_FIELD_HASH = (
    "3df82ae63c0a85697bd962898953b0475"
    "b33a5e38f2df24489e82afded972a37"
)

PREDICTION_RUN = "field_policy_integrated_dev_v1"

EVALUATION_RUN = "field_policy_integrated_eval_v1"

PREDICTION_ROOT = (
    ROOT
    / "artifacts"
    / "predictions"
    / "improved"
    / "development"
    / PREDICTION_RUN
)

EVALUATION_ROOT = (
    ROOT
    / "reports"
    / "evaluation"
    / "development"
    / "improved"
    / EVALUATION_RUN
)

ABLATION_PATH = (
    ROOT
    / "reports"
    / "ablation"
    / "development"
    / "ablation_dev_v1"
    / "ablation_summary.json"
)

COMPARISON_PATH = (
    ROOT
    / "reports"
    / "comparison"
    / "development"
    / "integrated_policy_comparison_v1"
    / "comparison.json"
)

FIELD_POLICY = {
    "invoice_date": "control+sparse_text",
    "invoice_number": "control+sparse_text",
    "total_amount": "control",
    "amount_due": "control",
    "purchase_order": "control",
}

EXPECTED_FIELD_COUNTS = {
    "invoice_date": 151,
    "invoice_number": 195,
    "total_amount": 86,
    "amount_due": 44,
    "purchase_order": 102,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def relative_path(path):
    return path.relative_to(ROOT).as_posix()


def fingerprint_files(paths):
    return {
        relative_path(path): sha256_file(path)
        for path in sorted(set(paths))
    }


def verify_recorded_hashes(hashes):
    require(
        isinstance(hashes, dict) and bool(hashes),
        "Missing recorded fingerprints",
    )

    for name, expected in hashes.items():
        path = (ROOT / name).resolve()

        require(
            path.is_relative_to(ROOT),
            f"Invalid fingerprint path: {name}",
        )

        require(
            path.is_file(),
            f"Missing fingerprinted file: {name}",
        )

        require(
            sha256_file(path) == expected,
            f"Fingerprint mismatch: {name}",
        )


def build_freeze(run_id):

    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid freeze run ID",
    )

    output = OUTPUT_ROOT / f"{run_id}.json"

    if output.exists():
        raise FileExistsError(output)

    split_path = ROOT / "artifacts/dataset_split.json"

    field_path = ROOT / "schemas/field_config.json"

    require(
        sha256_file(split_path) == EXPECTED_SPLIT_HASH,
        "Frozen dataset split changed",
    )

    require(
        sha256_file(field_path) == EXPECTED_FIELD_HASH,
        "Frozen field configuration changed",
    )

    split = load_json(split_path)

    development = set(split["development"])
    test = set(split["test"])

    require(
        len(split["development"]) == len(development) == 200,
        "Invalid development split",
    )

    require(
        len(split["test"]) == len(test) == 150,
        "Invalid held-out split",
    )

    require(
        not development.intersection(test),
        "Dataset split overlap",
    )

    prediction_path = PREDICTION_ROOT / "predictions.json"

    prediction_summary_path = PREDICTION_ROOT / "summary.json"

    evaluation_path = EVALUATION_ROOT / "summary.json"

    input_paths = [
        split_path,
        field_path,
        prediction_path,
        prediction_summary_path,
        evaluation_path,
        ABLATION_PATH,
        COMPARISON_PATH,
    ]

    input_hashes = fingerprint_files(input_paths)

    predictions = load_json(prediction_path)

    summary = load_json(prediction_summary_path)

    evaluation = load_json(evaluation_path)

    ablation = load_json(ABLATION_PATH)

    require(
        summary["run_id"] == PREDICTION_RUN,
        "Unexpected prediction run",
    )

    require(
        summary["dataset_split"] == "development",
        "Unexpected prediction split",
    )

    require(
        summary["complete_development_batch"] is True,
        "Incomplete development batch",
    )

    for flag in (
        "baseline_cache_unchanged",
        "frozen_inputs_unchanged",
        "batch_validation_passed",
    ):
        require(
            summary[flag] is True,
            f"Prediction integrity check failed: {flag}",
        )

    require(
        summary["ground_truth_used"] is False,
        "Ground truth used during inference",
    )

    require(
        summary["held_out_test_accessed"] is False,
        "Held-out data accessed during inference",
    )

    pipeline = summary["configuration"]["pipeline"]

    require(
        pipeline["alternative_sources"] == ["sparse_text"],
        "Unexpected OCR sources",
    )

    require(
        pipeline["field_policy"] is True,
        "Field policy not enabled",
    )

    require(
        pipeline["enable_bbox_refinement"] is True,
        "Bounding-box refinement disabled",
    )

    require(
        pipeline["require_baseline_cache"] is True,
        "Baseline cache requirement disabled",
    )

    stats = summary["statistics"]

    require(
        stats["status_counts"] == {
            "success": 200,
            "partial": 0,
            "failed": 0,
        },
        "Unexpected document status counts",
    )

    require(
        stats["total_predicted_fields"] == 578,
        "Unexpected prediction count",
    )

    require(
        stats["field_counts"] == EXPECTED_FIELD_COUNTS,
        "Unexpected field distribution",
    )

    require(
        stats["baseline_cache_hits"] == 200,
        "Incomplete baseline cache usage",
    )

    require(
        stats["ocr_source_counts"] == {
            "control": 200,
            "sparse_text": 200,
        },
        "Unexpected OCR source counts",
    )

    ids = [item["document_id"] for item in predictions]

    require(
        len(ids) == len(set(ids)) == 200,
        "Invalid prediction coverage",
    )

    require(
        set(ids) == development,
        "Prediction coverage differs from development split",
    )

    require(
        all(
            item["dataset_split"] == "development"
            and item["method"] == "improved"
            and item["status"] == "success"
            for item in predictions
        ),
        "Invalid prediction identity",
    )

    require(
        sum(len(item["fields"]) for item in predictions) == 578,
        "Prediction field accounting failed",
    )

    for flag in (
        "evaluation_passed",
        "metric_accounting_passed",
        "annotations_unchanged",
        "prediction_file_unchanged",
        "source_files_unchanged",
    ):
        require(
            evaluation[flag] is True,
            f"Evaluation integrity check failed: {flag}",
        )

    require(
        evaluation["test_annotations_accessed"] is False,
        "Held-out annotations accessed",
    )

    require(
        ablation["recommended_configuration"]
        == "integrated_policy",
        "Unexpected ablation recommendation",
    )

    require(
        ablation["experiment_count"] == 8,
        "Incomplete ablation experiments",
    )

    require(
        ablation["offline_integrated_metrics_equal"] is True,
        "Offline/integrated metric mismatch",
    )

    require(
        ablation["evaluation_inputs_unchanged"] is True,
        "Ablation inputs changed",
    )

    require(
        ablation["held_out_test_accessed"] is False,
        "Held-out data accessed during ablation",
    )

    verify_recorded_hashes(
        summary["frozen_input_hashes"]
    )

    verify_recorded_hashes(
        summary["implementation_hashes"]
    )

    source_paths = list(
        (ROOT / "src").glob("*.py")
    )

    test_paths = list(
        (ROOT / "tests").glob("test_*.py")
    )

    configuration_paths = list(
        (ROOT / "schemas").glob("*.json")
    )

    dependency_paths = [
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]

    protected_paths = (
        source_paths
        + test_paths
        + configuration_paths
        + dependency_paths
    )

    protected_hashes = fingerprint_files(protected_paths)

    cache_paths = list(
        (
            ROOT
            / "artifacts"
            / "ocr_cache"
            / "development"
        ).rglob("*.json")
    )

    require(
        len(cache_paths) == 200,
        "Unexpected baseline cache count",
    )

    cache_hashes = fingerprint_files(cache_paths)

    metrics = {}

    for metric in (
        "text",
        "localization",
        "joint",
    ):
        metrics[metric] = {}

        for averaging in (
            "micro_average",
            "macro_average",
        ):
            values = evaluation["metrics"][metric][averaging]

            metrics[metric][averaging] = {
                measure: values[measure]
                for measure in (
                    "precision",
                    "recall",
                    "f1",
                )
            }

    joint_f1 = metrics["joint"]["micro_average"]["f1"]

    require(
        math.isclose(
            joint_f1,
            540 / 1205,
            rel_tol=1e-9,
        ),
        "Unexpected joint F1",
    )

    require(
        fingerprint_files(input_paths) == input_hashes,
        "Freeze input artifacts changed",
    )

    require(
        fingerprint_files(protected_paths) == protected_hashes,
        "Source files changed during freeze",
    )

    require(
        fingerprint_files(cache_paths) == cache_hashes,
        "OCR cache changed during freeze",
    )

    manifest = {
        "version": VERSION,
        "freeze_id": run_id,
        "created_at_utc": timestamp(),
        "freeze_type": "development_candidate",
        "candidate_name": "integrated_field_policy",
        "dataset_split": "development",
        "development_document_count": 200,
        "held_out_document_count": 150,
        "held_out_test_accessed": False,
        "final_test_freeze": False,
        "human_annotation_review_completed": False,
        "prediction_run_id": PREDICTION_RUN,
        "evaluation_run_id": EVALUATION_RUN,
        "ablation_run_id": "ablation_dev_v1",
        "comparison_run_id": "integrated_policy_comparison_v1",
        "selected_ocr_mode": "field_policy",
        "field_policy": FIELD_POLICY,
        "configuration": summary["configuration"],
        "development_metrics": metrics,
        "development_statistics": stats,
        "dataset_split_sha256": EXPECTED_SPLIT_HASH,
        "field_config_sha256": EXPECTED_FIELD_HASH,
        "input_artifact_hashes": input_hashes,
        "source_and_configuration_hashes": protected_hashes,
        "baseline_cache_hashes": cache_hashes,
        "source_files_unchanged": True,
        "input_artifacts_unchanged": True,
        "baseline_cache_unchanged": True,
        "freeze_validation_passed": True,
        "limitations": [
            "Configuration selected using development data.",
            "Human annotation review remains pending.",
            "Purchase order extraction remains weak.",
            "Text precision is lower than the baseline.",
            "Independent branches may introduce cross-field conflicts.",
            "Seven document-field groups are excluded from localization and joint evaluation.",
            "Runtime measurements are not cold-start OCR benchmarks.",
            "Held-out generalization has not been measured.",
        ],
    }

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output.with_suffix(".tmp")

    try:
        with temporary.open(
            "x",
            encoding="utf-8",
        ) as handle:
            json.dump(
                manifest,
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")

        if output.exists():
            raise FileExistsError(output)

        os.rename(temporary, output)

    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print("\nDEVELOPMENT CANDIDATE FREEZE")
    print("=" * 65)
    print("Freeze ID:", run_id)
    print("Candidate: integrated_field_policy")
    print("Development documents: 200")
    print("Held-out documents: 150")
    print("Predicted fields: 578")
    print(f"Joint F1: {joint_f1:.2%}")
    print("Protected source/configuration files:", len(protected_hashes))
    print("Baseline cache files:", len(cache_hashes))
    print("Frozen input hashes verified: True")
    print("Implementation hashes verified: True")
    print("Held-out test accessed: False")
    print("Final test freeze: False")
    print("Freeze validation passed: True")
    print("Output:", output)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Freeze the selected development candidate."
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    build_freeze(args.run_id)


if __name__ == "__main__":
    main()
