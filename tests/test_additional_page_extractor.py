
"""Tests for the post-evaluation page coverage extension."""

import copy
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

import additional_page_extractor as extension


@pytest.fixture
def page():

    return {
        "document_id": "synthetic_invoice",
        "dataset_split": "development",
        "page_number": 3,
        "image_width": 1600,
        "image_height": 2100,
        "image_sha256": "a" * 64,
    }


@pytest.fixture
def field():

    return {
        "field_name": "invoice_number",
        "raw_text": "INV-123",
        "normalized_text": "INV-123",
        "page_number": 1,
        "bbox": {
            "xmin": 100,
            "ymin": 200,
            "xmax": 300,
            "ymax": 250,
        },
        "confidence": 0.85,
    }


@pytest.fixture
def record(page, field):

    return {
        "schema_version": "1.0",
        "document_id": page["document_id"],
        "dataset_split": "development",
        "method": "baseline",
        "page_number": page["page_number"],
        "image_width": page["image_width"],
        "image_height": page["image_height"],
        "image_sha256": page["image_sha256"],
        "status": "success",
        "fields": extension.restore_page_fields(
            [field],
            page,
        ),
        "errors": [],
        "post_evaluation_extension": True,
        "scored": False,
    }


@pytest.mark.parametrize(
    "run_id",
    [
        "additional_dev_v1",
        "additional-test-v1",
        "run1",
        "A",
    ],
)
def test_valid_run_ids(run_id):

    extension.validate_run_id(run_id)


@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "../outside",
        "folder/run",
        "folder\\run",
        "run with spaces",
        ".hidden",
        "a" * 81,
        None,
    ],
)
def test_invalid_run_ids(run_id):

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_run_id(run_id)


def test_restore_actual_page_number(page, field):

    result = extension.restore_page_fields(
        [field],
        page,
    )

    assert result[0]["page_number"] == 3


def test_restore_does_not_mutate_input(page, field):

    original = copy.deepcopy(field)

    extension.restore_page_fields(
        [field],
        page,
    )

    assert field == original


def test_bbox_preserved(page, field):

    result = extension.restore_page_fields(
        [field],
        page,
    )

    assert result[0]["bbox"] == field["bbox"]


def test_values_preserved(page, field):

    result = extension.restore_page_fields(
        [field],
        page,
    )[0]

    assert result["raw_text"] == field["raw_text"]

    assert (
        result["normalized_text"]
        == field["normalized_text"]
    )

    assert (
        result["confidence"]
        == field["confidence"]
    )


def test_empty_fields_allowed(page):

    assert (
        extension.restore_page_fields([], page)
        == []
    )


def test_multiple_occurrences_preserved(page, field):

    second = copy.deepcopy(field)

    second["raw_text"] = "INV-456"
    second["normalized_text"] = "INV-456"

    second["bbox"] = {
        "xmin": 400,
        "ymin": 500,
        "xmax": 600,
        "ymax": 550,
    }

    result = extension.restore_page_fields(
        [field, second],
        page,
    )

    assert len(result) == 2

    assert all(
        item["page_number"] == 3
        for item in result
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("field_name", "unknown_field"),
        ("page_number", 2),
        ("raw_text", ""),
        ("raw_text", "   "),
        ("raw_text", None),
        ("normalized_text", 123),
        ("confidence", -0.1),
        ("confidence", 1.1),
        ("confidence", float("nan")),
        ("confidence", float("inf")),
        ("confidence", True),
    ],
)
def test_invalid_field_rejected(
    page,
    field,
    name,
    value,
):

    field[name] = value

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.restore_page_fields(
            [field],
            page,
        )


@pytest.mark.parametrize(
    "bbox",
    [
        {
            "xmin": -1,
            "ymin": 200,
            "xmax": 300,
            "ymax": 250,
        },
        {
            "xmin": 100,
            "ymin": -1,
            "xmax": 300,
            "ymax": 250,
        },
        {
            "xmin": 300,
            "ymin": 200,
            "xmax": 100,
            "ymax": 250,
        },
        {
            "xmin": 100,
            "ymin": 250,
            "xmax": 300,
            "ymax": 250,
        },
        {
            "xmin": 100,
            "ymin": 200,
            "xmax": 1601,
            "ymax": 250,
        },
        {
            "xmin": 100,
            "ymin": 200,
            "xmax": 300,
            "ymax": 2101,
        },
        {
            "xmin": float("nan"),
            "ymin": 200,
            "xmax": 300,
            "ymax": 250,
        },
        {
            "xmin": True,
            "ymin": 200,
            "xmax": 300,
            "ymax": 250,
        },
    ],
)
def test_invalid_bbox_rejected(page, field, bbox):

    field["bbox"] = bbox

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.restore_page_fields(
            [field],
            page,
        )


def test_boundary_bbox_allowed(page, field):

    field["bbox"] = {
        "xmin": 0,
        "ymin": 0,
        "xmax": 1600,
        "ymax": 2100,
    }

    result = extension.restore_page_fields(
        [field],
        page,
    )

    assert result[0]["bbox"] == field["bbox"]


def test_null_confidence_allowed(page, field):

    field["confidence"] = None

    result = extension.restore_page_fields(
        [field],
        page,
    )

    assert result[0]["confidence"] is None


def test_null_normalization_allowed(page, field):

    field["normalized_text"] = None

    result = extension.restore_page_fields(
        [field],
        page,
    )

    assert result[0]["normalized_text"] is None


def test_complete_batch_accepted(page, record):

    extension.validate_batch(
        [record],
        [page],
        "baseline",
    )


def test_missing_page_rejected(page):

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [],
            [page],
            "baseline",
        )


def test_duplicate_page_rejected(page, record):

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record, copy.deepcopy(record)],
            [page],
            "baseline",
        )


def test_wrong_document_rejected(page, record):

    record["document_id"] = "another_invoice"

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_wrong_page_rejected(page, record):

    record["page_number"] = 4

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_wrong_method_rejected(page, record):

    record["method"] = "improved"

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_scored_extension_rejected(page, record):

    record["scored"] = True

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_invalid_status_rejected(page, record):

    record["status"] = "unknown"

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_success_with_errors_rejected(page, record):

    record["errors"] = [
        {"message": "Synthetic error"}
    ]

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_failed_record_retained(page, record):

    record["status"] = "failed"
    record["fields"] = []
    record["errors"] = [
        {"message": "Synthetic OCR failure"}
    ]

    extension.validate_batch(
        [record],
        [page],
        "baseline",
    )


def test_failed_record_without_errors_rejected(
    page,
    record,
):

    record["status"] = "failed"
    record["fields"] = []

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_failed_record_with_fields_rejected(
    page,
    record,
):

    record["status"] = "failed"
    record["errors"] = [
        {"message": "Synthetic failure"}
    ]

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_wrong_field_page_rejected(page, record):

    record["fields"][0]["page_number"] = 1

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):
        extension.validate_batch(
            [record],
            [page],
            "baseline",
        )


def test_json_writer_prevents_overwrite(tmp_path):

    path = tmp_path / "output.json"

    extension.write_json(
        path,
        {"original": True},
    )

    with pytest.raises(FileExistsError):

        extension.write_json(
            path,
            {"original": False},
        )

    assert extension.read_json(path) == {
        "original": True
    }


def test_hash_detects_content_change(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text(
        "original",
        encoding="utf-8",
    )

    original = extension.sha256_file(path)

    path.write_text(
        "modified",
        encoding="utf-8",
    )

    assert (
        extension.sha256_file(path)
        != original
    )


def test_missing_extension_freeze_blocks_test(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        extension,
        "EXTENSION_FREEZE",
        tmp_path / "missing_freeze.json",
    )

    with pytest.raises(
        extension.ExtensionIntegrityError,
        match="Extension freeze required",
    ):

        extension.verify_extension_freeze(None)


def test_project_path_escape_rejected():

    with pytest.raises(
        extension.ExtensionIntegrityError
    ):

        extension.project_file("../outside.txt")


@pytest.mark.parametrize("key,value", [
    ("dataset_split", "test"), ("image_width", 999),
    ("image_height", 999), ("image_sha256", "b" * 64),
    ("post_evaluation_extension", False),
])
def test_page_metadata_mismatch_rejected(page, record, key, value):
    record[key] = value
    with pytest.raises(extension.ExtensionIntegrityError):
        extension.validate_batch([record], [page], "baseline")


def test_partial_without_errors_rejected(page, record):
    record["status"] = "partial"
    with pytest.raises(extension.ExtensionIntegrityError):
        extension.validate_batch([record], [page], "baseline")


def test_partial_with_errors_accepted(page, record):
    record["status"] = "partial"
    record["errors"] = [{"message": "Synthetic sparse OCR failure"}]
    extension.validate_batch([record], [page], "baseline")


def test_batch_invalid_bbox_rejected(page, record):
    record["fields"][0]["bbox"]["xmin"] = -100
    with pytest.raises(extension.ExtensionIntegrityError):
        extension.validate_batch([record], [page], "baseline")


def test_batch_invalid_confidence_rejected(page, record):
    record["fields"][0]["confidence"] = 2.0
    with pytest.raises(extension.ExtensionIntegrityError):
        extension.validate_batch([record], [page], "baseline")


def test_test_inventory_blocked_before_access(monkeypatch):
    calls = []
    monkeypatch.setattr(extension, "AdditionalPageExtractor", lambda: object())
    def deny_freeze(extractor):
        calls.append("freeze")
        raise extension.ExtensionIntegrityError("Extension freeze required")
    def load_inventory(dataset_split):
        calls.append("inventory")
        pytest.fail("Test inventory must not be loaded")
    monkeypatch.setattr(extension, "verify_extension_freeze", deny_freeze)
    monkeypatch.setattr(extension, "load_page_inventory", load_inventory)
    with pytest.raises(extension.ExtensionIntegrityError, match="Extension freeze required"):
        extension.run_extension("test", "synthetic_run", apply=True)
    assert calls == ["freeze"]


def test_direct_test_page_authorization_blocked(monkeypatch, page):
    extractor = object.__new__(extension.AdditionalPageExtractor)
    page["dataset_split"] = "test"
    def deny_freeze(extractor):
        raise extension.ExtensionIntegrityError("Extension freeze required")
    monkeypatch.setattr(extension, "verify_extension_freeze", deny_freeze)
    with pytest.raises(extension.ExtensionIntegrityError, match="Extension freeze required"):
        extractor.authorize_page(page)
