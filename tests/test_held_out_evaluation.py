
"""Safeguard tests for final held-out evaluation.

No real held-out annotations are accessed by these tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys

from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))


import held_out_evaluation_guard as auth
import held_out_ground_truth as gt
import evaluate_held_out as runner

from held_out_guard import HeldOutAccessError

from load_ground_truth import (
    parse_annotation,
    EXPECTED_FIELDS,
)


# ============================================================
# Synthetic fixtures
# ============================================================


@pytest.fixture
def test_ids():

    return {
        f"synthetic_{index:03d}"
        for index in range(150)
    }


@pytest.fixture
def manifest(test_ids):

    return {
        "run_id": auth.INFERENCE_RUN_ID,
        "dataset_split": "test",
        "document_count": 150,
        "prediction_record_count": 300,
        "selected_ocr_mode": "field_policy",
        "methods": list(auth.METHODS),
        "document_ids": sorted(test_ids),
        "final_freeze_sha256": (
            auth.EXPECTED_FREEZE_SHA256
        ),
        "baseline_prediction_sha256": (
            auth.EXPECTED_PREDICTION_HASHES["baseline"]
        ),
        "improved_prediction_sha256": (
            auth.EXPECTED_PREDICTION_HASHES["improved"]
        ),
        **auth.REQUIRED_MANIFEST_FLAGS,
    }


def make_prediction(document_id, method, fields=None):

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "test",
        "method": method,
        "status": "success",
        "processing_time_seconds": 0.1,
        "pages_processed": [1],
        "fields": fields or [],
        "errors": [],
    }


def make_field(text="INV-001"):

    return {
        "field_name": "invoice_number",
        "raw_text": text,
        "normalized_text": text,
        "page_number": 1,
        "bbox": {
            "xmin": 100,
            "ymin": 100,
            "xmax": 220,
            "ymax": 130,
        },
        "confidence": 0.95,
    }


@pytest.fixture
def prediction_records(test_ids):

    records = [
        make_prediction(document_id, "baseline")
        for document_id in sorted(test_ids)
    ]

    # Coverage tests use the finalized baseline field count.
    # These are synthetic records, not real invoice predictions.
    for index in range(336):

        records[index % 150]["fields"].append(
            make_field(f"INV-{index:04d}")
        )

    return records


@pytest.fixture
def synthetic_document():

    annotation = {
        "image_dims": "[1200, 1000, 1]",
        "Fields": [
            {
                "value": {
                    "label": "Invoice_number",
                    "tag": "INV-001",
                    "bbox": {
                        "xmin": 100,
                        "ymin": 100,
                        "xmax": 220,
                        "ymax": 130,
                    },
                }
            }
        ],
    }

    page = {
        "page_number": 1,
        "image_width": 1000,
        "image_height": 1200,
    }

    return parse_annotation(
        "synthetic_000",
        annotation,
        page,
        EXPECTED_FIELDS,
    )


# ============================================================
# Manifest validation
# ============================================================


def test_valid_manifest(manifest, test_ids):

    auth.validate_manifest(manifest, test_ids)


@pytest.mark.parametrize(
    "key,value",
    [
        ("run_id", "wrong_run"),
        ("dataset_split", "development"),
        ("document_count", 149),
        ("prediction_record_count", 299),
        ("selected_ocr_mode", "control"),
        ("methods", ["baseline"]),
        ("predictions_finalized", False),
        ("complete_coverage_verified", False),
        ("batch_validation_passed", False),
        ("development_cache_unchanged", False),
        ("frozen_inputs_unchanged", False),
        ("held_out_test_accessed", False),
        ("ground_truth_used", True),
        ("test_annotations_accessed", True),
        ("final_freeze_sha256", "invalid"),
        ("baseline_prediction_sha256", "invalid"),
        ("improved_prediction_sha256", "invalid"),
    ],
)
def test_invalid_manifest_rejected(
    manifest,
    test_ids,
    key,
    value,
):

    manifest[key] = value

    with pytest.raises(HeldOutAccessError):

        auth.validate_manifest(manifest, test_ids)


def test_manifest_duplicate_ids(manifest, test_ids):

    manifest["document_ids"][-1] = (
        manifest["document_ids"][0]
    )

    with pytest.raises(HeldOutAccessError):

        auth.validate_manifest(manifest, test_ids)


def test_manifest_unknown_document(manifest, test_ids):

    manifest["document_ids"][-1] = "unknown_document"

    with pytest.raises(HeldOutAccessError):

        auth.validate_manifest(manifest, test_ids)


# ============================================================
# Prediction coverage
# ============================================================


def test_valid_prediction_coverage(
    prediction_records,
    test_ids,
):

    auth.validate_prediction_coverage(
        prediction_records,
        "baseline",
        test_ids,
    )


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "unknown",
        "wrong_split",
        "wrong_method",
        "wrong_field_count",
        "invalid_fields",
    ],
)
def test_invalid_prediction_coverage(
    prediction_records,
    test_ids,
    change,
):

    records = prediction_records

    if change == "missing":

        records.pop()

    elif change == "duplicate":

        records[-1]["document_id"] = (
            records[0]["document_id"]
        )

    elif change == "unknown":

        records[0]["document_id"] = "unknown_document"

    elif change == "wrong_split":

        records[0]["dataset_split"] = "development"

    elif change == "wrong_method":

        records[0]["method"] = "improved"

    elif change == "wrong_field_count":

        records[0]["fields"].pop()

    elif change == "invalid_fields":

        records[0]["fields"] = None

    with pytest.raises(HeldOutAccessError):

        auth.validate_prediction_coverage(
            records,
            "baseline",
            test_ids,
        )


@pytest.mark.parametrize(
    "payload",
    [
        "{invalid json",
        '{"predictions": []}',
        "[1, 2, 3]",
        "null",
    ],
)
def test_invalid_prediction_json(tmp_path, payload):

    path = tmp_path / "predictions.json"

    path.write_text(payload, encoding="utf-8")

    with pytest.raises(HeldOutAccessError):

        auth.load_prediction_records(path)


def test_prediction_json_list(tmp_path):

    path = tmp_path / "predictions.json"

    path.write_text(
        '[{"document_id": "synthetic_000"}]',
        encoding="utf-8",
    )

    records = auth.load_prediction_records(path)

    assert len(records) == 1

    assert records[0]["document_id"] == "synthetic_000"


# ============================================================
# Authorization fingerprint protection
# ============================================================


@pytest.mark.parametrize(
    "target",
    [
        "freeze",
        "manifest",
        "baseline",
        "improved",
    ],
)
def test_authorization_rejects_modified_input(
    monkeypatch,
    tmp_path,
    test_ids,
    manifest,
    target,
):

    paths = {
        "freeze": tmp_path / "freeze.json",
        "manifest": tmp_path / "manifest.json",
        "baseline": tmp_path / "baseline.json",
        "improved": tmp_path / "improved.json",
    }

    for path in paths.values():

        path.write_text("{}", encoding="utf-8")

    paths["manifest"].write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    hashes = {
        paths["freeze"]: auth.EXPECTED_FREEZE_SHA256,
        paths["manifest"]: auth.EXPECTED_MANIFEST_SHA256,
        paths["baseline"]: (
            auth.EXPECTED_PREDICTION_HASHES["baseline"]
        ),
        paths["improved"]: (
            auth.EXPECTED_PREDICTION_HASHES["improved"]
        ),
    }

    hashes[paths[target]] = "modified"

    fake_guard = Mock()

    fake_guard.test_ids = test_ids

    monkeypatch.setattr(
        auth,
        "HeldOutGuard",
        lambda *args: fake_guard,
    )

    def resolve(root, relative):

        relative = str(relative).replace("\\", "/")

        if relative.endswith("final_pipeline_v1.json"):

            return paths["freeze"]

        if relative.endswith("inference_manifest.json"):

            return paths["manifest"]

        if "/baseline/" in relative:

            return paths["baseline"]

        return paths["improved"]

    monkeypatch.setattr(
        auth,
        "resolve_project_file",
        resolve,
    )

    monkeypatch.setattr(
        auth,
        "sha256_file",
        lambda path: hashes[path],
    )

    fake_validator = Mock()

    fake_validator.validate_batch.return_value = []

    monkeypatch.setattr(
        auth,
        "PredictionValidator",
        lambda: fake_validator,
    )

    monkeypatch.setattr(
        auth,
        "load_prediction_records",
        lambda path: [],
    )

    monkeypatch.setattr(
        auth,
        "validate_prediction_coverage",
        lambda *args: None,
    )

    with pytest.raises(
        HeldOutAccessError,
        match="fingerprint mismatch",
    ):

        auth.HeldOutEvaluationGuard().verify()


# ============================================================
# Ground-truth loader protection
# ============================================================


def test_loader_blocks_development(monkeypatch):

    fake_guard = Mock()

    monkeypatch.setattr(
        gt,
        "HeldOutEvaluationGuard",
        lambda: fake_guard,
    )

    loader = gt.HeldOutGroundTruthLoader()

    with pytest.raises(HeldOutAccessError):

        loader.load("development")

    fake_guard.verify.assert_not_called()


def test_loader_blocks_unauthorized_annotation_access(
    monkeypatch,
):

    fake_guard = Mock()

    fake_guard.verify.side_effect = HeldOutAccessError(
        "Authorization rejected"
    )

    monkeypatch.setattr(
        gt,
        "HeldOutEvaluationGuard",
        lambda: fake_guard,
    )

    annotation_reader = Mock()

    context_loader = Mock()

    monkeypatch.setattr(
        gt,
        "read_annotation",
        annotation_reader,
    )

    monkeypatch.setattr(
        gt,
        "load_frozen_context",
        context_loader,
    )

    with pytest.raises(HeldOutAccessError):

        gt.HeldOutGroundTruthLoader().load()

    annotation_reader.assert_not_called()

    context_loader.assert_not_called()


def test_annotation_exact_byte_fingerprint(tmp_path):

    path = tmp_path / "synthetic.json"

    payload = b'{"Fields": []}'

    path.write_bytes(payload)

    annotation, fingerprint = gt.read_annotation(path)

    assert annotation == {"Fields": []}

    assert fingerprint == hashlib.sha256(
        payload
    ).hexdigest()


@pytest.mark.parametrize(
    "payload",
    [
        "{invalid",
        "[]",
        "null",
        "123",
    ],
)
def test_invalid_annotation_rejected(tmp_path, payload):

    path = tmp_path / "synthetic.json"

    path.write_text(payload, encoding="utf-8")

    with pytest.raises(HeldOutAccessError):

        gt.read_annotation(path)


def test_missing_annotation_rejected(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        gt,
        "ANNOTATION_DIR",
        tmp_path,
    )

    with pytest.raises(HeldOutAccessError):

        gt.resolve_annotation_path("missing_document")


def test_annotation_path_escape_rejected(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        gt,
        "ANNOTATION_DIR",
        tmp_path,
    )

    with pytest.raises(HeldOutAccessError):

        gt.resolve_annotation_path("../outside")


def test_annotation_tampering_rejected(
    monkeypatch,
    tmp_path,
):

    monkeypatch.setattr(
        gt,
        "ANNOTATION_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        gt,
        "EXPECTED_DOCUMENT_COUNT",
        1,
    )

    path = tmp_path / "synthetic.json"

    path.write_text(
        '{"Fields": []}',
        encoding="utf-8",
    )

    _, fingerprint = gt.read_annotation(path)

    path.write_text(
        '{"Fields": [], "modified": true}',
        encoding="utf-8",
    )

    with pytest.raises(HeldOutAccessError):

        gt.verify_annotation_fingerprints(
            {"synthetic": fingerprint}
        )


# ============================================================
# Real evaluation engine with synthetic ground truth
# ============================================================


@pytest.mark.parametrize(
    "case,expected",
    [
        (
            "correct",
            {
                "text": (1, 0, 0),
                "localization": (1, 0, 0),
                "joint": (1, 0, 0),
            },
        ),
        (
            "wrong_text",
            {
                "text": (0, 1, 1),
                "localization": (1, 0, 0),
                "joint": (0, 1, 1),
            },
        ),
        (
            "missing",
            {
                "text": (0, 0, 1),
                "localization": (0, 0, 1),
                "joint": (0, 0, 1),
            },
        ),
        (
            "duplicate",
            {
                "text": (1, 1, 0),
                "localization": (1, 1, 0),
                "joint": (1, 1, 0),
            },
        ),
    ],
)
def test_real_metric_accounting(
    synthetic_document,
    case,
    expected,
):

    field = make_field()

    if case == "correct":

        fields = [field]

    elif case == "wrong_text":

        fields = [make_field("WRONG-999")]

    elif case == "missing":

        fields = []

    else:

        fields = [field, copy.deepcopy(field)]

    predictions = [
        make_prediction(
            "synthetic_000",
            "baseline",
            fields,
        )
    ]

    ground_truth = {
        "documents": {
            "synthetic_000": synthetic_document
        }
    }

    result = runner.evaluate_dataset(
        predictions,
        ground_truth,
        EXPECTED_FIELDS,
        0.5,
    )

    runner.verify_metric_accounting(
        result["metrics"],
        runner.count_prediction_fields(predictions),
        synthetic_document["field_counts"],
        EXPECTED_FIELDS,
    )

    for metric, counts in expected.items():

        values = result["metrics"][metric][
            "micro_average"
        ]

        assert (
            values["tp"],
            values["fp"],
            values["fn"],
        ) == counts


# ============================================================
# Evaluation runner integration fixtures
# ============================================================


@pytest.fixture
def runner_environment(
    monkeypatch,
    tmp_path,
    synthetic_document,
):

    # A single synthetic document exercises the real evaluator
    # and output-writing code without opening actual annotations.
    monkeypatch.setattr(
        runner,
        "EXPECTED_DOCUMENT_COUNT",
        1,
    )

    output_root = tmp_path / "evaluation"

    monkeypatch.setattr(
        runner,
        "OUTPUT_ROOT",
        output_root,
    )

    config_path = tmp_path / "evaluation_config.json"

    config_path.write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        runner,
        "EVALUATION_CONFIG_PATH",
        config_path,
    )

    monkeypatch.setattr(
        runner,
        "validate_evaluation_config",
        lambda config: None,
    )

    monkeypatch.setattr(
        runner,
        "source_fingerprints",
        lambda: {"original.py": "original_hash"},
    )

    monkeypatch.setattr(
        runner,
        "implementation_fingerprints",
        lambda: {"new.py": "new_hash"},
    )

    fingerprints = {
        "freeze": "freeze_hash",
        "manifest": "manifest_hash",
        "baseline": "baseline_hash",
        "improved": "improved_hash",
    }

    authorization = {
        "document_ids": ["synthetic_000"],
        "document_count": 1,
        "prediction_record_count": 2,
        "fingerprints": fingerprints,
        "predictions": {
            "baseline": [
                make_prediction(
                    "synthetic_000",
                    "baseline",
                )
            ],
            "improved": [
                make_prediction(
                    "synthetic_000",
                    "improved",
                    [make_field()],
                )
            ],
        },
    }

    fake_guard = Mock()

    fake_guard.verify.return_value = authorization

    monkeypatch.setattr(
        runner,
        "HeldOutEvaluationGuard",
        lambda: fake_guard,
    )

    ground_truth = {
        "dataset_split": "test",
        "documents": {
            "synthetic_000": synthetic_document,
        },
        "documents_loaded": 1,
        "annotation_sha256": {
            "synthetic_000": "annotation_hash"
        },
        "selected_fields": list(EXPECTED_FIELDS),
        "total_occurrences": 1,
        "field_counts": (
            synthetic_document["field_counts"]
        ),
        "invalid_bbox_counts": (
            synthetic_document["invalid_bbox_counts"]
        ),
        "dimension_mismatch_documents": 0,
        "excluded_document_field_groups": 0,
        "split_sha256": "split_hash",
        "field_config_sha256": "field_hash",
        "test_annotations_accessed": True,
        "authorization_passed": True,
        "evaluation_input_sha256": fingerprints,
    }

    fake_loader = Mock()

    fake_loader.load.return_value = ground_truth

    monkeypatch.setattr(
        runner,
        "HeldOutGroundTruthLoader",
        lambda: fake_loader,
    )

    monkeypatch.setattr(
        runner,
        "verify_annotation_fingerprints",
        Mock(),
    )

    monkeypatch.setattr(
        runner,
        "verify_authorized_inputs",
        Mock(),
    )

    return {
        "root": output_root,
        "guard": fake_guard,
        "loader": fake_loader,
        "ground_truth": ground_truth,
        "authorization": authorization,
    }


# ============================================================
# Evaluation runner safeguards
# ============================================================


def test_preflight_does_not_load_annotations(
    runner_environment,
):

    result = runner.run_evaluation(
        "synthetic_preflight",
        apply=False,
    )

    assert result is None

    runner_environment[
        "loader"
    ].load.assert_not_called()

    assert not runner_environment["root"].exists()


def test_existing_run_rejected(runner_environment):

    path = (
        runner_environment["root"]
        / "existing_run"
    )

    path.mkdir(parents=True)

    marker = path / "marker.txt"

    marker.write_text(
        "preserve",
        encoding="utf-8",
    )

    with pytest.raises(HeldOutAccessError):

        runner.run_evaluation(
            "existing_run",
            apply=True,
        )

    assert marker.read_text(
        encoding="utf-8"
    ) == "preserve"

    runner_environment[
        "loader"
    ].load.assert_not_called()


def test_runner_authorization_failure(
    runner_environment,
):

    runner_environment[
        "guard"
    ].verify.side_effect = HeldOutAccessError(
        "Authorization failed"
    )

    with pytest.raises(HeldOutAccessError):

        runner.run_evaluation(
            "unauthorized",
            apply=True,
        )

    runner_environment[
        "loader"
    ].load.assert_not_called()

    assert not runner_environment["root"].exists()


def test_incomplete_ground_truth_rejected(
    runner_environment,
):

    runner_environment[
        "ground_truth"
    ]["documents_loaded"] = 0

    with pytest.raises(HeldOutAccessError):

        runner.run_evaluation(
            "incomplete_ground_truth",
            apply=True,
        )

    assert not runner_environment["root"].exists()


def test_synthetic_complete_evaluation(
    runner_environment,
):

    manifest = runner.run_evaluation(
        "synthetic_complete",
        apply=True,
    )

    output = (
        runner_environment["root"]
        / "synthetic_complete"
    )

    assert output.is_dir()

    assert len(list(output.glob("*.json"))) == 5

    assert manifest["evaluation_completed"] is True

    assert manifest["metric_accounting_passed"] is True

    assert manifest["prediction_record_count"] == 2

    for filename, expected_hash in (
        manifest["output_sha256"].items()
    ):

        actual_hash = hashlib.sha256(
            (output / filename).read_bytes()
        ).hexdigest()

        assert actual_hash == expected_hash

    baseline = json.loads(
        (output / "baseline_summary.json").read_text(
            encoding="utf-8"
        )
    )

    improved = json.loads(
        (output / "improved_summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert baseline["metrics"]["joint"][
        "micro_average"
    ]["f1"] == 0.0

    assert improved["metrics"]["joint"][
        "micro_average"
    ]["f1"] == 1.0

    assert baseline["ground_truth_count"] == 1

    assert improved["ground_truth_count"] == 1


def test_output_write_failure_rolls_back(
    monkeypatch,
    runner_environment,
):

    original_save = runner.save_json

    def failing_save(path, payload):

        if path.name == "improved_summary.json":

            raise OSError("Synthetic write failure")

        return original_save(path, payload)

    monkeypatch.setattr(
        runner,
        "save_json",
        failing_save,
    )

    with pytest.raises(
        OSError,
        match="Synthetic write failure",
    ):

        runner.run_evaluation(
            "failed_write",
            apply=True,
        )

    output_root = runner_environment["root"]

    assert not (
        output_root / "failed_write"
    ).exists()

    assert not list(output_root.iterdir())


def test_final_integrity_failure_rolls_back(
    monkeypatch,
    runner_environment,
):

    checker = Mock(
        side_effect=[
            None,
            HeldOutAccessError(
                "Finalized prediction changed"
            ),
        ]
    )

    monkeypatch.setattr(
        runner,
        "verify_authorized_inputs",
        checker,
    )

    with pytest.raises(HeldOutAccessError):

        runner.run_evaluation(
            "integrity_failure",
            apply=True,
        )

    output_root = runner_environment["root"]

    assert not (
        output_root / "integrity_failure"
    ).exists()

    assert not list(output_root.iterdir())


def test_comparison_rejects_different_ground_truth(
    runner_environment,
):

    runner.run_evaluation(
        "comparison_test",
        apply=True,
    )

    output = (
        runner_environment["root"]
        / "comparison_test"
    )

    summaries = {
        method: json.loads(
            (output / f"{method}_summary.json")
            .read_text(encoding="utf-8")
        )
        for method in runner.METHODS
    }

    summaries["improved"]["ground_truth_count"] = 2

    with pytest.raises(HeldOutAccessError):

        runner.verify_comparable_results(summaries)
