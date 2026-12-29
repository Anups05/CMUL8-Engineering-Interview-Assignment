
"""Authorize evaluation of finalized held-out predictions."""

from __future__ import annotations

import json
from pathlib import Path

from held_out_guard import (
    PROJECT_ROOT,
    FINAL_FREEZE_PATH,
    HeldOutGuard,
    HeldOutAccessError,
    resolve_project_file,
    sha256_file,
    read_json,
    require,
)

from validate_predictions import PredictionValidator


VERSION = "1.0"

INFERENCE_RUN_ID = "held_out_inference_v1"

INFERENCE_ROOT = Path(
    "artifacts/predictions/held_out"
) / INFERENCE_RUN_ID

METHODS = ("baseline", "improved")

EXPECTED_DOCUMENT_COUNT = 150

EXPECTED_FREEZE_SHA256 = (
    "5bc262be0cfc425a14906782800a5f699"
    "e43d4ee84d8bf1306b97278c027d88f"
)

EXPECTED_MANIFEST_SHA256 = (
    "ae06164f3ab9c355f00f631776ffe6b39"
    "a4d4d99624b82fbe88d261c62566781"
)

EXPECTED_PREDICTION_HASHES = {
    "baseline": (
        "15f35752ef9a84576c12d59ef0b70e693"
        "85be934331238bfdcfd568f9892ba1f"
    ),
    "improved": (
        "5f2b42c1c62a11930defee808b809f361"
        "108a5ba2d6223ca77b75700fff3f019"
    ),
}

EXPECTED_FIELD_COUNTS = {
    "baseline": 336,
    "improved": 470,
}

REQUIRED_MANIFEST_FLAGS = {
    "predictions_finalized": True,
    "complete_coverage_verified": True,
    "batch_validation_passed": True,
    "development_cache_unchanged": True,
    "frozen_inputs_unchanged": True,
    "held_out_test_accessed": True,
    "ground_truth_used": False,
    "test_annotations_accessed": False,
}


def load_prediction_records(path):
    """Read a prediction list without accessing annotations."""

    try:
        records = json.loads(
            path.read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError) as exc:
        raise HeldOutAccessError(
            f"Unable to read predictions: {path}"
        ) from exc

    require(
        isinstance(records, list),
        "Predictions must be a JSON list.",
    )

    require(
        all(isinstance(record, dict) for record in records),
        "Invalid prediction record.",
    )

    return records


def validate_manifest(manifest, test_ids):
    """Verify the finalized inference contract."""

    require(
        manifest.get("run_id") == INFERENCE_RUN_ID,
        "Unexpected inference run identifier.",
    )

    require(
        manifest.get("dataset_split") == "test",
        "Inference split must be test.",
    )

    require(
        manifest.get("document_count")
        == EXPECTED_DOCUMENT_COUNT,
        "Inference document count mismatch.",
    )

    require(
        manifest.get("prediction_record_count")
        == EXPECTED_DOCUMENT_COUNT * len(METHODS),
        "Inference prediction record count mismatch.",
    )

    require(
        manifest.get("selected_ocr_mode") == "field_policy",
        "Unexpected inference OCR policy.",
    )

    require(
        manifest.get("methods") == list(METHODS),
        "Inference method inventory mismatch.",
    )

    document_ids = manifest.get("document_ids")

    require(
        isinstance(document_ids, list)
        and all(isinstance(item, str) for item in document_ids),
        "Invalid manifest document inventory.",
    )

    require(
        len(document_ids) == EXPECTED_DOCUMENT_COUNT,
        "Manifest document count mismatch.",
    )

    require(
        len(set(document_ids)) == len(document_ids),
        "Duplicate manifest document identifiers.",
    )

    require(
        set(document_ids) == set(test_ids),
        "Manifest does not match the frozen test partition.",
    )

    for key, expected in REQUIRED_MANIFEST_FLAGS.items():

        require(
            manifest.get(key) is expected,
            f"Invalid inference manifest flag: {key}",
        )

    require(
        manifest.get("final_freeze_sha256")
        == EXPECTED_FREEZE_SHA256,
        "Manifest final freeze fingerprint mismatch.",
    )

    for method in METHODS:

        require(
            manifest.get(f"{method}_prediction_sha256")
            == EXPECTED_PREDICTION_HASHES[method],
            f"Manifest prediction fingerprint mismatch: {method}",
        )


def validate_prediction_coverage(
    records,
    method,
    test_ids,
):
    """Require complete, unique held-out prediction coverage."""

    require(
        method in METHODS,
        f"Unsupported evaluation method: {method}",
    )

    require(
        len(records) == EXPECTED_DOCUMENT_COUNT,
        f"Incomplete prediction batch: {method}",
    )

    document_ids = []

    for record in records:

        document_id = record.get("document_id")

        require(
            isinstance(document_id, str),
            "Invalid prediction document identifier.",
        )

        require(
            document_id in test_ids,
            f"Non-test prediction: {document_id}",
        )

        require(
            record.get("dataset_split") == "test",
            f"Incorrect prediction split: {document_id}",
        )

        require(
            record.get("method") == method,
            f"Incorrect prediction method: {document_id}",
        )

        require(
            isinstance(record.get("fields"), list),
            f"Invalid prediction fields: {document_id}",
        )

        document_ids.append(document_id)

    require(
        len(set(document_ids)) == len(document_ids),
        f"Duplicate prediction identifiers: {method}",
    )

    require(
        set(document_ids) == set(test_ids),
        f"Prediction partition mismatch: {method}",
    )

    field_count = sum(
        len(record["fields"])
        for record in records
    )

    require(
        field_count == EXPECTED_FIELD_COUNTS[method],
        f"Finalized field count mismatch: {method}",
    )


class HeldOutEvaluationGuard:
    """Authorize evaluation without reading ground truth."""

    def __init__(self):

        self.root = PROJECT_ROOT

        self.guard = HeldOutGuard(self.root)

        self.test_ids = self.guard.test_ids

    def verify(self):

        freeze_path = resolve_project_file(
            self.root,
            FINAL_FREEZE_PATH,
        )

        require(
            sha256_file(freeze_path)
            == EXPECTED_FREEZE_SHA256,
            "Final pipeline freeze fingerprint mismatch.",
        )

        freeze = self.guard.authorize_complete_test_batch(
            sorted(self.test_ids)
        )

        manifest_path = resolve_project_file(
            self.root,
            INFERENCE_ROOT / "inference_manifest.json",
        )

        require(
            sha256_file(manifest_path)
            == EXPECTED_MANIFEST_SHA256,
            "Inference manifest fingerprint mismatch.",
        )

        manifest = read_json(manifest_path)

        validate_manifest(
            manifest,
            self.test_ids,
        )

        validator = PredictionValidator()

        predictions = {}

        fingerprints = {
            str(FINAL_FREEZE_PATH): EXPECTED_FREEZE_SHA256,
            str(
                INFERENCE_ROOT / "inference_manifest.json"
            ): EXPECTED_MANIFEST_SHA256,
        }

        for method in METHODS:

            relative_path = (
                INFERENCE_ROOT
                / method
                / "predictions.json"
            )

            path = resolve_project_file(
                self.root,
                relative_path,
            )

            expected_hash = EXPECTED_PREDICTION_HASHES[method]

            require(
                sha256_file(path) == expected_hash,
                f"Finalized prediction fingerprint mismatch: {method}",
            )

            records = load_prediction_records(path)

            validate_prediction_coverage(
                records,
                method,
                self.test_ids,
            )

            errors = validator.validate_batch(
                records,
                expected_split="test",
                expected_method=method,
                require_complete=True,
            )

            require(
                not errors,
                f"Prediction schema validation failed: "
                f"{method}: {errors}",
            )

            predictions[method] = records

            fingerprints[str(relative_path)] = expected_hash

        # Detect changes during authorization.
        for relative_path, expected_hash in fingerprints.items():

            path = resolve_project_file(
                self.root,
                relative_path,
            )

            require(
                sha256_file(path) == expected_hash,
                f"Input changed during authorization: {relative_path}",
            )

        self.guard.verify_final_freeze()

        return {
            "version": VERSION,
            "inference_run_id": INFERENCE_RUN_ID,
            "dataset_split": "test",
            "document_ids": sorted(self.test_ids),
            "document_count": len(self.test_ids),
            "prediction_record_count": sum(
                len(records)
                for records in predictions.values()
            ),
            "predictions": predictions,
            "fingerprints": fingerprints,
            "freeze": freeze,
            "manifest": manifest,
            "authorization_passed": True,
            "ground_truth_access_authorized": True,
            "ground_truth_accessed": False,
        }


def main():

    print("HELD-OUT EVALUATION AUTHORIZATION")
    print("=" * 65)

    try:

        authorization = HeldOutEvaluationGuard().verify()

    except (HeldOutAccessError, OSError, ValueError) as exc:

        print(f"AUTHORIZATION FAILED: {exc}")

        return 2

    print("PASS: Final pipeline freeze")
    print("PASS: Inference manifest")
    print("PASS: Baseline prediction fingerprint")
    print("PASS: Improved prediction fingerprint")
    print("PASS: Complete held-out coverage")
    print("PASS: Prediction schema validation")
    print("PASS: Frozen input integrity")

    print(
        "Held-out documents:",
        authorization["document_count"],
    )

    print(
        "Finalized prediction records:",
        authorization["prediction_record_count"],
    )

    for method in METHODS:

        records = authorization["predictions"][method]

        print(
            f"{method}: {len(records)} documents, "
            f"{sum(len(r['fields']) for r in records)} fields"
        )

    print("Ground-truth access authorized: True")
    print("Ground-truth accessed: False")

    print("\nEVALUATION AUTHORIZATION: PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
