
"""Evaluate a field-specific policy using existing development predictions.

This is an offline development experiment, not a production extractor.
No OCR or annotation access is performed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from validate_predictions import PredictionValidator
from image_preprocessing import load_development_ids


ROOT = Path(__file__).resolve().parents[1]

PREDICTION_ROOT = (
    ROOT / "artifacts" / "predictions"
    / "improved" / "development"
)

CONTROL_PATH = (
    PREDICTION_ROOT
    / "ablation_control_v1"
    / "predictions.json"
)

SPARSE_PATH = (
    PREDICTION_ROOT
    / "ablation_sparse_v1"
    / "predictions.json"
)

FIELD_POLICY = {
    "invoice_date": "sparse",
    "invoice_number": "sparse",
    "total_amount": "control",
    "amount_due": "control",
    "purchase_order": "control",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def validate_run_id(run_id):
    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid run ID",
    )


def index_predictions(
    predictions,
    expected_ids,
    validator,
):
    require(
        isinstance(predictions, list),
        "Predictions must be a list",
    )

    index = {}

    for prediction in predictions:
        validator.validate_or_raise(prediction)

        document_id = prediction["document_id"]

        require(
            document_id in expected_ids,
            f"Non-development document: {document_id}",
        )

        require(
            document_id not in index,
            f"Duplicate document: {document_id}",
        )

        require(
            prediction["dataset_split"] == "development",
            f"Invalid split: {document_id}",
        )

        require(
            prediction["method"] == "improved",
            f"Invalid method: {document_id}",
        )

        require(
            prediction["status"] == "success",
            f"Unsuccessful source prediction: {document_id}",
        )

        index[document_id] = prediction

    require(
        set(index) == expected_ids,
        "Incomplete development coverage",
    )

    return index


def combine_document(control, sparse):
    document_id = control["document_id"]

    require(
        document_id == sparse["document_id"],
        "Document identity mismatch",
    )

    require(
        control["pages_processed"]
        == sparse["pages_processed"],
        f"Page coverage mismatch: {document_id}",
    )

    sources = {
        "control": control,
        "sparse": sparse,
    }

    fields = []

    for field_name, source_name in FIELD_POLICY.items():
        for field in sources[source_name]["fields"]:
            if field["field_name"] == field_name:
                fields.append(copy.deepcopy(field))

    # Runtime is unavailable for this synthetic policy.
    # Zero is a schema-compatible placeholder, not
    # an actual extraction performance measurement.
    return {
        "schema_version": control["schema_version"],
        "document_id": document_id,
        "dataset_split": "development",
        "method": "improved",
        "status": "success",
        "processing_time_seconds": 0.0,
        "pages_processed": copy.deepcopy(
            control["pages_processed"]
        ),
        "fields": fields,
        "errors": [],
    }


def run_experiment(run_id):
    validate_run_id(run_id)

    expected_ids = set(load_development_ids())

    require(
        len(expected_ids) == 200,
        "Unexpected development dataset size",
    )

    output_dir = PREDICTION_ROOT / run_id

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    source_paths = {
        "control": CONTROL_PATH,
        "sparse": SPARSE_PATH,
    }

    hashes_before = {
        name: sha256_file(path)
        for name, path in source_paths.items()
    }

    validator = PredictionValidator()

    control_index = index_predictions(
        load_json(CONTROL_PATH),
        expected_ids,
        validator,
    )

    sparse_index = index_predictions(
        load_json(SPARSE_PATH),
        expected_ids,
        validator,
    )

    predictions = []

    for document_id in sorted(expected_ids):
        prediction = combine_document(
            control_index[document_id],
            sparse_index[document_id],
        )

        validator.validate_or_raise(prediction)
        predictions.append(prediction)

    validation_errors = validator.validate_batch(
        predictions,
        expected_split="development",
        expected_method="improved",
        require_complete=True,
    )

    require(
        not validation_errors,
        f"Batch validation failed: {validation_errors}",
    )

    field_counts = Counter(
        field["field_name"]
        for prediction in predictions
        for field in prediction["fields"]
    )

    total_fields = sum(field_counts.values())

    hashes_after = {
        name: sha256_file(path)
        for name, path in source_paths.items()
    }

    require(
        hashes_before == hashes_after,
        "Source predictions changed",
    )

    summary = {
        "version": "1.0",
        "run_id": run_id,
        "dataset_split": "development",
        "method": "improved",
        "experiment_type": "offline_field_policy",
        "production_pipeline": False,
        "complete_development_batch": True,
        "document_count": len(predictions),
        "total_predicted_fields": total_fields,
        "field_counts": dict(field_counts),
        "field_policy": FIELD_POLICY,
        "source_prediction_paths": {
            name: str(path.relative_to(ROOT))
            for name, path in source_paths.items()
        },
        "source_prediction_sha256": hashes_before,
        "source_predictions_unchanged": True,
        "batch_validation_passed": True,
        "additional_ocr_calls": 0,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
        "runtime_measured": False,
        "runtime_warning": (
            "Prediction processing times are zero "
            "placeholders. Do not use them for "
            "runtime comparisons."
        ),
        "limitations": [
            "Policy selected from development metrics.",
            "Potential development-set overfitting.",
            "Existing predictions combined offline.",
            "Cross-field selection is not rerun.",
            "Production integration remains necessary.",
        ],
    }

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=PREDICTION_ROOT,
        )
    )

    try:
        save_json(
            temp_dir / "predictions.json",
            predictions,
        )

        save_json(
            temp_dir / "summary.json",
            summary,
        )

        temp_dir.rename(output_dir)

    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\nFIELD POLICY EXPERIMENT")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"Documents: {len(predictions)}")
    print(f"Predicted fields: {total_fields}")
    print(f"Field counts: {dict(field_counts)}")
    print(f"Field policy: {FIELD_POLICY}")
    print("Additional OCR calls: 0")
    print("Source predictions unchanged: True")
    print("Batch validation passed: True")
    print("Ground truth used: False")
    print("Held-out test accessed: False")
    print("Runtime measured: False")
    print(f"Output: {output_dir}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Offline development field-policy experiment"
        )
    )

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    run_experiment(args.run_id)


if __name__ == "__main__":
    main()
