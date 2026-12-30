
"""Tests for submission export and document-level aggregation.

Synthetic fixtures exercise export behavior without running OCR,
reading annotations, or modifying the original experiment.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys

from pathlib import Path

import pytest

from jsonschema import (
    Draft202012Validator,
    ValidationError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)

import export_submission as exporter

from prepare_submission_metadata import (
    EXPECTED_FIELDS,
    build_extraction_schema,
    build_grounded_proposal_schema,
)


@pytest.fixture
def proposal_validator():

    return Draft202012Validator(
        build_grounded_proposal_schema()
    )


@pytest.fixture
def extraction_validator():

    return Draft202012Validator(
        build_extraction_schema()
    )


def make_proposal(**overrides):

    proposal = {
        "proposal_id": "proposal-001",
        "document_id": "abcd0001",
        "dataset_split": "development",
        "method": "baseline",
        "field": "invoice_number",
        "value": "INV-001",
        "raw_text": "INV-001",
        "normalized_text": "INV-001",
        "page_number": 1,
        "bbox": [10, 20, 100, 40],
        "image_width": 1000,
        "image_height": 1500,
        "confidence": 0.8,
        "model_version": "Tesseract-test",
        "rule_version": "test-rule",
        "source_prediction_path": (
            "artifacts/synthetic_predictions.json"
        ),
        "source_record_index": 0,
        "source_field_index": 0,
        "post_evaluation_extension": False,
        "original_evaluation_scope": True,
    }

    proposal.update(overrides)

    return proposal


def make_field(**overrides):

    field = {
        "field_name": "invoice_number",
        "raw_text": "INV-001",
        "normalized_text": "INV-001",
        "page_number": 1,
        "bbox": {
            "xmin": 10,
            "ymin": 20,
            "xmax": 100,
            "ymax": 40,
        },
        "confidence": 0.8,
    }

    field.update(overrides)

    return field


def make_page(page_number=1):

    return {
        "page_number": page_number,
        "image_width": 1000,
        "image_height": 1500,
    }


def make_extraction(**overrides):

    record = {
        "id": "abcd0001",
        "filename": "abcd0001.pdf",
        "fileurl": (
            "https://ucsf-idl-dataset.s3.amazonaws.com/"
            "a/b/c/d/abcd0001/abcd0001.pdf"
        ),
        "fields": {
            name: None
            for name in EXPECTED_FIELDS
        },
    }

    record.update(overrides)

    return record


def build_test_proposal(
    validator,
    field=None,
    page=None,
    additional=False,
):

    return exporter.build_proposal(
        field=(
            make_field()
            if field is None
            else field
        ),
        document_id="abcd0001",
        dataset_split="development",
        method="baseline",
        page=(
            make_page()
            if page is None
            else page
        ),
        source_path="artifacts/synthetic.json",
        record_index=0,
        field_index=0,
        additional=additional,
        validator=validator,
    )


# ---------------------------------------------------------
# 1. String and numeric validation
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("INV-001", True),
        ("  value  ", True),
        ("", False),
        ("   ", False),
        ("\n\t", False),
        (None, False),
        (123, False),
        (True, False),
    ],
)
def test_nonempty_string(value, expected):

    assert exporter.nonempty_string(value) is expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, True),
        (0.5, True),
        (0, True),
        (-1, True),
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
        (True, False),
        ("1", False),
        (None, False),
    ],
)
def test_finite_number(value, expected):

    assert exporter.finite_number(value) is expected


# ---------------------------------------------------------
# 2. Normalized value and raw fallback
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "normalized,raw,expected",
    [
        ("123.45", "$123.45", "123.45"),
        ("2026-01-01", "01/01/2026", "2026-01-01"),
        (None, "ABC-001", "ABC-001"),
        ("", "ABC-001", "ABC-001"),
        ("   ", "ABC-001", "ABC-001"),
        ("0", "$0.00", "0"),
        (None, "  RAW  ", "  RAW  "),
    ],
)
def test_proposal_value(
    normalized,
    raw,
    expected,
):

    field = {
        "normalized_text": normalized,
        "raw_text": raw,
    }

    assert exporter.proposal_value(field) == expected


@pytest.mark.parametrize(
    "field",
    [
        {
            "normalized_text": 123,
            "raw_text": "123",
        },
        {
            "normalized_text": None,
            "raw_text": "",
        },
        {
            "normalized_text": None,
            "raw_text": "   ",
        },
        {
            "normalized_text": None,
            "raw_text": None,
        },
    ],
)
def test_invalid_proposal_value(field):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.proposal_value(field)


# ---------------------------------------------------------
# 3. Deterministic proposal identifiers
# ---------------------------------------------------------


def proposal_id(**overrides):

    arguments = {
        "dataset_split": "development",
        "method": "baseline",
        "document_id": "abcd0001",
        "page_number": 1,
        "source_path": "artifacts/example.json",
        "record_index": 0,
        "field_index": 0,
    }

    arguments.update(overrides)

    return exporter.make_proposal_id(
        **arguments
    )


def test_proposal_id_is_deterministic():

    assert proposal_id() == proposal_id()


@pytest.mark.parametrize(
    "override",
    [
        {"dataset_split": "test"},
        {"method": "improved"},
        {"document_id": "abcd0002"},
        {"page_number": 2},
        {"source_path": "artifacts/other.json"},
        {"record_index": 1},
        {"field_index": 1},
    ],
)
def test_proposal_id_identity_changes(override):

    assert proposal_id(**override) != proposal_id()


def test_repeated_occurrences_have_distinct_ids():

    identifiers = {
        proposal_id(field_index=index)
        for index in range(100)
    }

    assert len(identifiers) == 100


# ---------------------------------------------------------
# 4. Bounding-box validation
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "bbox",
    [
        [0, 0, 1000, 1500],
        [10, 20, 100, 40],
        [0.5, 1.5, 20.5, 30.5],
        [999, 1499, 1000, 1500],
    ],
)
def test_valid_bbox(bbox):

    exporter.validate_bbox(
        bbox,
        1000,
        1500,
    )


@pytest.mark.parametrize(
    "bbox",
    [
        [-1, 0, 100, 100],
        [0, -1, 100, 100],
        [100, 0, 10, 100],
        [0, 100, 100, 10],
        [10, 20, 10, 40],
        [10, 20, 100, 20],
        [0, 0, 1001, 100],
        [0, 0, 100, 1501],
        [0, 0, 100],
        [0, 0, 100, 100, 200],
        [0, 0, float("nan"), 100],
        [0, 0, float("inf"), 100],
        [False, 0, 100, 100],
        ["0", 0, 100, 100],
        None,
    ],
)
def test_invalid_bbox(bbox):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.validate_bbox(
            bbox,
            1000,
            1500,
        )


@pytest.mark.parametrize(
    "width,height",
    [
        (0, 1500),
        (1000, 0),
        (-1000, 1500),
        (1000, -1500),
        (1000.0, 1500),
        (True, 1500),
    ],
)
def test_invalid_image_dimensions(
    width,
    height,
):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.validate_bbox(
            [0, 0, 10, 10],
            width,
            height,
        )


# ---------------------------------------------------------
# 5. Document-level selection policy
# ---------------------------------------------------------


def selected_id(proposals):

    _, identifiers = (
        exporter.select_document_fields(
            proposals
        )
    )

    return identifiers["invoice_number"]


def test_missing_fields_are_null():

    fields, identifiers = (
        exporter.select_document_fields([])
    )

    assert set(fields) == set(EXPECTED_FIELDS)

    assert all(
        value is None
        for value in fields.values()
    )

    assert all(
        value is None
        for value in identifiers.values()
    )


def test_normalized_value_has_priority():

    raw_only = make_proposal(
        proposal_id="raw",
        normalized_text=None,
        confidence=0.99,
    )

    normalized = make_proposal(
        proposal_id="normalized",
        confidence=0.1,
    )

    assert selected_id(
        [raw_only, normalized]
    ) == "normalized"


def test_normalized_additional_page_beats_raw_first_page():

    first = make_proposal(
        proposal_id="first",
        normalized_text=None,
        confidence=0.99,
    )

    second = make_proposal(
        proposal_id="second",
        page_number=2,
        confidence=0.1,
        post_evaluation_extension=True,
        original_evaluation_scope=False,
    )

    assert selected_id(
        [first, second]
    ) == "second"


def test_first_page_priority():

    first = make_proposal(
        proposal_id="first",
        confidence=0.1,
    )

    second = make_proposal(
        proposal_id="second",
        page_number=2,
        confidence=0.99,
        post_evaluation_extension=True,
        original_evaluation_scope=False,
    )

    assert selected_id(
        [second, first]
    ) == "first"


def test_higher_confidence_priority():

    low = make_proposal(
        proposal_id="low",
        confidence=0.2,
    )

    high = make_proposal(
        proposal_id="high",
        confidence=0.9,
    )

    assert selected_id(
        [low, high]
    ) == "high"


def test_missing_confidence_ranks_below_zero():

    missing = make_proposal(
        proposal_id="missing",
        confidence=None,
    )

    zero = make_proposal(
        proposal_id="zero",
        confidence=0.0,
    )

    assert selected_id(
        [missing, zero]
    ) == "zero"


def test_earlier_additional_page_priority():

    page_two = make_proposal(
        proposal_id="page-two",
        page_number=2,
        post_evaluation_extension=True,
        original_evaluation_scope=False,
    )

    page_three = make_proposal(
        proposal_id="page-three",
        page_number=3,
        post_evaluation_extension=True,
        original_evaluation_scope=False,
    )

    assert selected_id(
        [page_three, page_two]
    ) == "page-two"


def test_top_to_bottom_priority():

    top = make_proposal(
        proposal_id="top",
        bbox=[100, 10, 200, 30],
    )

    bottom = make_proposal(
        proposal_id="bottom",
        bbox=[10, 100, 100, 130],
    )

    assert selected_id(
        [bottom, top]
    ) == "top"


def test_left_to_right_priority():

    left = make_proposal(
        proposal_id="left",
        bbox=[10, 20, 100, 40],
    )

    right = make_proposal(
        proposal_id="right",
        bbox=[200, 20, 300, 40],
    )

    assert selected_id(
        [right, left]
    ) == "left"


def test_lexicographic_tie_breaking():

    first = make_proposal(
        proposal_id="a",
    )

    second = make_proposal(
        proposal_id="b",
    )

    assert selected_id(
        [second, first]
    ) == "a"


def test_selection_is_order_independent():

    proposals = [
        make_proposal(
            proposal_id=f"proposal-{index}",
            confidence=index / 10,
        )
        for index in range(10)
    ]

    assert (
        exporter.select_document_fields(proposals)
        ==
        exporter.select_document_fields(
            list(reversed(proposals))
        )
    )


def test_total_and_due_remain_separate():

    total = make_proposal(
        proposal_id="total",
        field="total_amount",
        value="100.00",
    )

    fields, identifiers = (
        exporter.select_document_fields([total])
    )

    assert fields["total_amount"] == "100.00"

    assert fields["amount_due"] is None

    assert identifiers["amount_due"] is None


def test_selection_does_not_modify_proposals():

    proposals = [
        make_proposal(),
        make_proposal(
            proposal_id="proposal-002",
            confidence=0.9,
        ),
    ]

    original = copy.deepcopy(proposals)

    exporter.select_document_fields(proposals)

    assert proposals == original


def test_unknown_field_rejected():

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.select_document_fields([
            make_proposal(field="unknown")
        ])


# ---------------------------------------------------------
# 6. Grounded proposal construction
# ---------------------------------------------------------


def test_build_original_proposal(
    proposal_validator,
):

    proposal = build_test_proposal(
        proposal_validator
    )

    assert proposal["page_number"] == 1

    assert proposal["bbox"] == [
        10, 20, 100, 40
    ]

    assert proposal["value"] == "INV-001"

    assert (
        proposal["original_evaluation_scope"]
        is True
    )

    assert (
        proposal["post_evaluation_extension"]
        is False
    )

    proposal_validator.validate(proposal)


def test_build_additional_proposal(
    proposal_validator,
):

    proposal = build_test_proposal(
        proposal_validator,
        field=make_field(page_number=2),
        page=make_page(2),
        additional=True,
    )

    assert proposal["page_number"] == 2

    assert (
        proposal["post_evaluation_extension"]
        is True
    )

    assert (
        proposal["original_evaluation_scope"]
        is False
    )

    assert proposal["rule_version"].startswith(
        exporter.ADDITIONAL_RULE_VERSION
    )


def test_build_preserves_original_field(
    proposal_validator,
):

    field = make_field()

    before = copy.deepcopy(field)

    build_test_proposal(
        proposal_validator,
        field=field,
    )

    assert field == before


def test_build_rejects_page_mismatch(
    proposal_validator,
):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        build_test_proposal(
            proposal_validator,
            field=make_field(page_number=2),
        )


def test_build_rejects_invalid_provenance(
    proposal_validator,
):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        build_test_proposal(
            proposal_validator,
            additional=True,
        )


@pytest.mark.parametrize(
    "confidence",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        "0.8",
    ],
)
def test_build_rejects_invalid_confidence(
    proposal_validator,
    confidence,
):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        build_test_proposal(
            proposal_validator,
            field=make_field(
                confidence=confidence
            ),
        )


def test_build_accepts_null_confidence(
    proposal_validator,
):

    proposal = build_test_proposal(
        proposal_validator,
        field=make_field(confidence=None),
    )

    assert proposal["confidence"] is None


# ---------------------------------------------------------
# 7. JSON Schema validation
# ---------------------------------------------------------


def test_valid_extraction_schema(
    extraction_validator,
):

    extraction_validator.validate(
        make_extraction()
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"fields": {}},
        {"filename": "invalid.txt"},
        {"fileurl": "C:/local/file.pdf"},
        {"unexpected": True},
    ],
)
def test_invalid_extraction_schema(
    extraction_validator,
    overrides,
):

    with pytest.raises(ValidationError):

        extraction_validator.validate(
            make_extraction(**overrides)
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"page_number": 0},
        {"field": "unknown"},
        {"confidence": 1.5},
        {"bbox": [1, 2, 3]},
        {"post_evaluation_extension": True},
        {"original_evaluation_scope": False},
        {"method": "unknown"},
        {"value": ""},
        {"image_width": 0},
    ],
)
def test_invalid_proposal_schema(
    proposal_validator,
    overrides,
):

    with pytest.raises(ValidationError):

        proposal_validator.validate(
            make_proposal(**overrides)
        )


# ---------------------------------------------------------
# 8. Selection provenance
# ---------------------------------------------------------


def linked_records():

    proposal = make_proposal()

    fields, identifiers = (
        exporter.select_document_fields(
            [proposal]
        )
    )

    extraction = make_extraction(
        fields=fields
    )

    selection = {
        "document_id": "abcd0001",
        "selected_proposal_ids": identifiers,
    }

    return (
        [extraction],
        [proposal],
        [selection],
    )


def test_valid_selection_links():

    exporter.verify_selection_links(
        *linked_records()
    )


def test_modified_extraction_value_rejected():

    extractions, proposals, selections = (
        linked_records()
    )

    extractions[0]["fields"][
        "invoice_number"
    ] = "modified"

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_selection_links(
            extractions,
            proposals,
            selections,
        )


def test_missing_selected_proposal_rejected():

    extractions, proposals, selections = (
        linked_records()
    )

    selections[0]["selected_proposal_ids"][
        "invoice_number"
    ] = "missing"

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_selection_links(
            extractions,
            proposals,
            selections,
        )


def test_duplicate_proposal_ids_rejected():

    extractions, proposals, selections = (
        linked_records()
    )

    proposals.append(
        copy.deepcopy(proposals[0])
    )

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_selection_links(
            extractions,
            proposals,
            selections,
        )


def test_missing_selection_record_rejected():

    extractions, proposals, _ = (
        linked_records()
    )

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_selection_links(
            extractions,
            proposals,
            [],
        )


# ---------------------------------------------------------
# 9. Serialization and file integrity
# ---------------------------------------------------------


def test_jsonl_unicode_roundtrip(tmp_path):

    records = [
        {
            "value": "Invoice ₹1,250",
            "field": None,
        },
        {
            "value": "Facture numéro 123",
        },
        {
            "value": "Line one\nLine two",
        },
    ]

    path = tmp_path / "records.jsonl"

    exporter.write_jsonl(path, records)

    assert exporter.read_jsonl(path) == records

    assert len(
        path.read_text(
            encoding="utf-8"
        ).splitlines()
    ) == 3


def test_empty_jsonl_roundtrip(tmp_path):

    path = tmp_path / "empty.jsonl"

    exporter.write_jsonl(path, [])

    assert exporter.read_jsonl(path) == []


def test_jsonl_overwrite_rejected(tmp_path):

    path = tmp_path / "records.jsonl"

    exporter.write_jsonl(
        path,
        [{"value": "original"}],
    )

    before = exporter.sha256_file(path)

    with pytest.raises(FileExistsError):

        exporter.write_jsonl(
            path,
            [{"value": "replacement"}],
        )

    assert exporter.sha256_file(path) == before


def test_json_overwrite_rejected(tmp_path):

    path = tmp_path / "manifest.json"

    exporter.write_json(
        path,
        {"value": "original"},
    )

    before = exporter.sha256_file(path)

    with pytest.raises(FileExistsError):

        exporter.write_json(
            path,
            {"value": "replacement"},
        )

    assert exporter.sha256_file(path) == before


def test_blank_jsonl_line_rejected(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        '{"value": 1}\n\n',
        encoding="utf-8",
    )

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.read_jsonl(path)


def test_non_object_jsonl_rejected(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        '[1, 2, 3]\n',
        encoding="utf-8",
    )

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.read_jsonl(path)


def test_malformed_jsonl_rejected(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        '{"value":\n',
        encoding="utf-8",
    )

    with pytest.raises(
        json.JSONDecodeError
    ):

        exporter.read_jsonl(path)


def test_nonfinite_json_rejected():

    with pytest.raises(ValueError):

        exporter.canonical_json({
            "value": float("nan")
        })


def test_canonical_json_key_order():

    assert (
        exporter.canonical_json({
            "b": 2,
            "a": 1,
        })
        ==
        exporter.canonical_json({
            "a": 1,
            "b": 2,
        })
    )


def test_fingerprint_verification(tmp_path):

    path = tmp_path / "input.json"

    path.write_bytes(b"original")

    fingerprints = {
        "input.json": hashlib.sha256(
            b"original"
        ).hexdigest()
    }

    exporter.verify_hashes(
        fingerprints,
        root=tmp_path,
    )


def test_modified_fingerprint_rejected(tmp_path):

    path = tmp_path / "input.json"

    path.write_bytes(b"modified")

    fingerprints = {
        "input.json": hashlib.sha256(
            b"original"
        ).hexdigest()
    }

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_hashes(
            fingerprints,
            root=tmp_path,
        )


def test_missing_protected_file_rejected(tmp_path):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.verify_hashes(
            {"missing.json": "0" * 64},
            root=tmp_path,
        )


def test_path_traversal_rejected(tmp_path):

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.project_file(
            "../outside.json",
            root=tmp_path,
        )


def test_conflicting_fingerprint_rejected():

    fingerprints = {
        "file.json": "a" * 64
    }

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.register_hash(
            fingerprints,
            "file.json",
            "b" * 64,
        )


# ---------------------------------------------------------
# 10. Synthetic export integration
# ---------------------------------------------------------


@pytest.fixture
def synthetic_export(
    tmp_path,
    monkeypatch,
):

    output_root = (
        tmp_path / "submission"
    )

    monkeypatch.setattr(
        exporter,
        "OUTPUT_ROOT",
        output_root,
    )

    # Keep the real expected aggregate counts, while
    # replacing dataset access with synthetic records.

    def fake_context():

        return {
            "fingerprints": {}
        }

    monkeypatch.setattr(
        exporter,
        "load_context",
        fake_context,
    )

    def fake_load_method_records(
        context,
        dataset_split,
        method,
    ):

        expected = exporter.EXPECTED_COUNTS[
            (dataset_split, method)
        ]

        document_count = expected["documents"]

        proposal_count = expected["proposals"]

        original_count = expected["original_fields"]

        document_ids = [
            f"synthetic{index:04d}"
            for index in range(document_count)
        ]

        proposals = []

        grouped = {
            document_id: []
            for document_id in document_ids
        }

        for index in range(proposal_count):

            document_id = document_ids[
                index % document_count
            ]

            additional = index >= original_count

            proposal = make_proposal(
                proposal_id=(
                    f"{dataset_split}-{method}-{index}"
                ),
                document_id=document_id,
                dataset_split=dataset_split,
                method=method,
                page_number=2 if additional else 1,
                post_evaluation_extension=additional,
                original_evaluation_scope=not additional,
            )

            proposals.append(proposal)

            grouped[document_id].append(
                proposal
            )

        extractions = []

        selections = []

        for document_id in document_ids:

            fields, identifiers = (
                exporter.select_document_fields(
                    grouped[document_id]
                )
            )

            extractions.append(
                make_extraction(
                    id=document_id,
                    filename=f"{document_id}.pdf",
                    fields=fields,
                )
            )

            selections.append({
                "document_id": document_id,
                "selected_proposal_ids": identifiers,
            })

        page_logs = [
            {
                "status": "success",
                "page_number": (
                    1 if index < document_count else 2
                ),
            }
            for index in range(expected["pages"])
        ]

        return (
            extractions,
            proposals,
            {
                "page_logs": page_logs,
                "selection_records": selections,
            },
        )

    monkeypatch.setattr(
        exporter,
        "load_method_records",
        fake_load_method_records,
    )

    return output_root


def test_export_preflight_writes_nothing(
    synthetic_export,
):

    result = exporter.run_export(
        apply=False
    )

    assert result["outputs_written"] == 0

    assert result["extraction_record_count"] == 700

    assert result["grounded_proposal_count"] == 2367

    assert not synthetic_export.exists()


def test_export_apply_writes_expected_files(
    synthetic_export,
):

    result = exporter.run_export(
        apply=True
    )

    assert result["outputs_written"] == 17

    assert len(result["output_sha256"]) == 16

    assert len(
        list(synthetic_export.rglob("*.jsonl"))
    ) == 16

    manifest_path = (
        synthetic_export
        / "export_manifest_v1.json"
    )

    assert manifest_path.is_file()

    manifest = exporter.read_json(
        manifest_path
    )

    assert manifest["outputs_written"] == 17

    for relative_path, digest in (
        manifest["output_sha256"].items()
    ):

        assert exporter.sha256_file(
            synthetic_export / relative_path
        ) == digest


def test_export_overwrite_protection(
    synthetic_export,
):

    exporter.run_export(apply=True)

    before = {
        path: exporter.sha256_file(path)
        for path in synthetic_export.rglob("*")
        if path.is_file()
    }

    with pytest.raises(
        exporter.SubmissionExportError
    ):

        exporter.run_export(apply=True)

    after = {
        path: exporter.sha256_file(path)
        for path in synthetic_export.rglob("*")
        if path.is_file()
    }

    assert before == after


def test_export_rollback_on_write_failure(
    synthetic_export,
    monkeypatch,
):

    original_copy = (
        exporter.shutil.copyfileobj
    )

    calls = 0

    def failing_copy(source, destination):

        nonlocal calls

        calls += 1

        if calls == 3:

            raise OSError(
                "Synthetic write failure"
            )

        return original_copy(
            source,
            destination,
        )

    monkeypatch.setattr(
        exporter.shutil,
        "copyfileobj",
        failing_copy,
    )

    with pytest.raises(
        OSError,
        match="Synthetic write failure",
    ):

        exporter.run_export(apply=True)

    assert not [
        path
        for path in synthetic_export.rglob("*")
        if path.is_file()
    ]


def test_export_preserves_existing_source_mapping(
    synthetic_export,
):

    synthetic_export.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_mapping = (
        synthetic_export / "source_urls.json"
    )

    source_mapping.write_bytes(
        b'{"original": true}'
    )

    before = exporter.sha256_file(
        source_mapping
    )

    exporter.run_export(apply=True)

    assert exporter.sha256_file(
        source_mapping
    ) == before
