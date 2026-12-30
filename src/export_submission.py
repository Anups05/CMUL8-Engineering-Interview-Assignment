
"""Export assignment-required invoice extraction JSONL artifacts.

This utility packages existing predictions without running OCR,
accessing annotations, tuning predictions, or changing evaluation.

Original first-page predictions and post-evaluation additional-page
predictions retain separate provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from prepare_submission_metadata import (
    EXPECTED_FIELDS,
    SELECTION_POLICY,
    build_source_url,
    verify_protected_inputs,
)

from held_out_evaluation_guard import HeldOutEvaluationGuard

from verify_complete_page_coverage import run_verification


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

OUTPUT_ROOT = (
    PROJECT_ROOT / "artifacts/submission"
)

COVERAGE_REPORT = (
    "reports/page_coverage_extension/"
    "complete_page_coverage_v1.json"
)

MODEL_VERSION = "Tesseract 5.5.6.20261219"

EXPECTED_COUNTS = {
    ("development", "baseline"): {
        "documents": 200,
        "pages": 310,
        "original_fields": 436,
        "additional_fields": 141,
        "proposals": 577,
    },
    ("development", "improved"): {
        "documents": 200,
        "pages": 310,
        "original_fields": 578,
        "additional_fields": 172,
        "proposals": 750,
    },
    ("test", "baseline"): {
        "documents": 150,
        "pages": 231,
        "original_fields": 336,
        "additional_fields": 92,
        "proposals": 428,
    },
    ("test", "improved"): {
        "documents": 150,
        "pages": 231,
        "original_fields": 470,
        "additional_fields": 142,
        "proposals": 612,
    },
}

METADATA_HASHES = {
    "artifacts/chosen_fields.json": (
        "ef8fd1fa818434cfd583c0ff44a48ff71"
        "e17ec2e16f875acad3d6e5bb333bcd8"
    ),
    "artifacts/submission/source_urls.json": (
        "1fd64ca253e95dbfbbafa17a0b9ae672c"
        "8630eae9cf155da4c73cbea9c87a3ca"
    ),
    "schemas/extraction.schema.json": (
        "6cfbe31492654e143574933a711187a5"
        "c057df87d7bacc56e30d6becee0b6ae5"
    ),
    "schemas/grounded_proposal.schema.json": (
        "2f5923a4c3f3cef81020aef59ccc5f8"
        "fa37101af13c887c9af0976a2fa0ce750"
    ),
}

RULE_VERSIONS = {
    ("development", "baseline"): (
        "baseline_dev_v1@f9c9090"
    ),
    ("development", "improved"): (
        "field_policy_integrated_dev_v1@2c1510e"
    ),
    ("test", "baseline"): (
        "held_out_inference_v1/baseline@50c5bb5"
    ),
    ("test", "improved"): (
        "held_out_inference_v1/improved@50c5bb5"
    ),
}

ADDITIONAL_RULE_VERSION = (
    "additional_page_extension_v1@aa81bff"
)

EXPECTED_STATUSES = {
    "success",
    "partial",
    "failed",
}


class SubmissionExportError(RuntimeError):
    """Raised when submission export validation fails."""


def require(condition: bool, message: str) -> None:

    if not condition:
        raise SubmissionExportError(message)


def timestamp() -> str:

    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def canonical_json(value: Any) -> str:

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def read_json(path: Path) -> Any:

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def project_file(
    relative_path: str,
    root: Path = PROJECT_ROOT,
) -> Path:

    root = root.resolve()

    path = (root / relative_path).resolve()

    require(
        path.is_relative_to(root),
        f"Path escapes project root: {relative_path}",
    )

    require(
        path.is_file(),
        f"Required file missing: {relative_path}",
    )

    return path


def verify_hashes(
    fingerprints: dict[str, str],
    root: Path = PROJECT_ROOT,
) -> None:

    for relative_path, expected in (
        fingerprints.items()
    ):

        actual = sha256_file(
            project_file(relative_path, root)
        )

        require(
            actual == expected,
            f"Fingerprint mismatch: {relative_path}",
        )


def register_hash(
    fingerprints: dict[str, str],
    relative_path: str,
    digest: str,
) -> None:

    if relative_path in fingerprints:

        require(
            fingerprints[relative_path] == digest,
            f"Conflicting fingerprint: {relative_path}",
        )

    fingerprints[relative_path] = digest


def nonempty_string(value: Any) -> bool:

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def finite_number(value: Any) -> bool:

    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def proposal_value(field: dict) -> str:

    normalized = field.get("normalized_text")

    raw = field.get("raw_text")

    require(
        normalized is None
        or isinstance(normalized, str),
        "Invalid normalized value type",
    )

    require(
        nonempty_string(raw),
        "Missing raw proposal value",
    )

    if nonempty_string(normalized):
        return normalized

    return raw


def make_proposal_id(
    dataset_split: str,
    method: str,
    document_id: str,
    page_number: int,
    source_path: str,
    record_index: int,
    field_index: int,
) -> str:

    identity = {
        "dataset_split": dataset_split,
        "method": method,
        "document_id": document_id,
        "page_number": page_number,
        "source_prediction_path": source_path,
        "source_record_index": record_index,
        "source_field_index": field_index,
    }

    digest = hashlib.sha256(
        canonical_json(identity).encode("utf-8")
    ).hexdigest()

    return (
        f"{dataset_split}-{method}-"
        f"{document_id}-p{page_number:03d}-"
        f"{digest}"
    )


def validate_bbox(
    bbox: list,
    image_width: int,
    image_height: int,
) -> None:

    require(
        type(image_width) is int
        and image_width > 0
        and type(image_height) is int
        and image_height > 0,
        "Invalid image dimensions",
    )

    require(
        isinstance(bbox, list)
        and len(bbox) == 4,
        "Bounding box must contain four coordinates",
    )

    require(
        all(finite_number(v) for v in bbox),
        "Nonfinite or invalid bounding-box coordinate",
    )

    x1, y1, x2, y2 = bbox

    require(
        0 <= x1 < x2 <= image_width,
        f"Invalid horizontal bounding box: {bbox}",
    )

    require(
        0 <= y1 < y2 <= image_height,
        f"Invalid vertical bounding box: {bbox}",
    )


def proposal_rank(proposal: dict) -> tuple:

    """Lower tuple values have higher selection priority."""

    confidence = proposal["confidence"]

    confidence_rank = (
        -1.0
        if confidence is None
        else float(confidence)
    )

    x1, y1, _, _ = proposal["bbox"]

    return (
        0 if nonempty_string(
            proposal["normalized_text"]
        ) else 1,

        0 if proposal["page_number"] == 1 else 1,

        -confidence_rank,

        proposal["page_number"],

        y1,

        x1,

        proposal["proposal_id"],
    )


def select_document_fields(
    proposals: list[dict],
) -> tuple[dict, dict]:

    fields = {
        name: None
        for name in EXPECTED_FIELDS
    }

    selected_proposal_ids = {
        name: None
        for name in EXPECTED_FIELDS
    }

    grouped = defaultdict(list)

    for proposal in proposals:

        name = proposal["field"]

        require(
            name in EXPECTED_FIELDS,
            f"Unknown proposal field: {name}",
        )

        grouped[name].append(proposal)

    for name in EXPECTED_FIELDS:

        candidates = grouped[name]

        if not candidates:
            continue

        selected = min(
            candidates,
            key=proposal_rank,
        )

        fields[name] = selected["value"]

        selected_proposal_ids[name] = (
            selected["proposal_id"]
        )

    return fields, selected_proposal_ids


def load_context() -> dict:

    protected = verify_protected_inputs(
        PROJECT_ROOT
    )

    verify_hashes(METADATA_HASHES)

    guard_result = (
        HeldOutEvaluationGuard().verify()
    )

    require(
        guard_result["authorization_passed"] is True,
        "Held-out evaluation guard failed",
    )

    require(
        guard_result["ground_truth_accessed"] is False,
        "Unexpected ground-truth access",
    )

    current_coverage = run_verification(
        write_report=False
    )

    require(
        current_coverage["verification_passed"] is True,
        "Complete-page coverage verification failed",
    )

    coverage = read_json(
        project_file(COVERAGE_REPORT)
    )

    require(
        coverage["verification_passed"] is True
        and coverage["complete_page_coverage"] is True
        and coverage["all_page_records_successful"] is True,
        "Stored coverage report is not valid",
    )

    require(
        coverage["document_count"] == 350
        and coverage["unique_page_count"] == 541
        and coverage["total_method_page_records"] == 1082,
        "Unexpected complete-page coverage totals",
    )

    require(
        coverage["additional_pages_scored"] is False,
        "Additional pages must remain unscored",
    )

    require(
        current_coverage["split_results"]
        == coverage["split_results"],
        "Current and stored coverage results differ",
    )

    require(
        current_coverage["input_sha256"]
        == coverage["input_sha256"],
        "Current and stored coverage fingerprints differ",
    )

    require(
        len(coverage["input_sha256"]) == 203,
        "Unexpected coverage fingerprint count",
    )

    fingerprints = {}

    for group in (
        protected,
        METADATA_HASHES,
        coverage["input_sha256"],
        guard_result["fingerprints"],
    ):

        for path, digest in group.items():

            register_hash(
                fingerprints,
                path,
                digest,
            )

    for path in (
        "artifacts/source_ids.txt",
        "src/export_submission.py",
        "src/prepare_submission_metadata.py",
        "src/verify_complete_page_coverage.py",
    ):

        register_hash(
            fingerprints,
            path,
            sha256_file(project_file(path)),
        )

    verify_hashes(fingerprints)

    chosen = read_json(
        project_file("artifacts/chosen_fields.json")
    )

    require(
        tuple(chosen["selected_fields"])
        == EXPECTED_FIELDS,
        "Selected fields mismatch",
    )

    require(
        chosen["document_level_selection_policy"]
        == SELECTION_POLICY,
        "Document selection policy changed",
    )

    mapping = read_json(
        project_file(
            "artifacts/submission/source_urls.json"
        )
    )

    metadata_records = read_json(
        project_file(
            "artifacts/image_metadata.json"
        )
    )

    metadata = {
        item["document_id"]: item
        for item in metadata_records
    }

    require(
        len(metadata_records) == len(metadata) == 350,
        "Invalid document metadata coverage",
    )

    sources = mapping["documents"]

    require(
        set(sources) == set(metadata),
        "Source mapping coverage mismatch",
    )

    require(
        mapping["local_source_id_sha256"]
        == fingerprints["artifacts/source_ids.txt"],
        "Source ID fingerprint mismatch",
    )

    for document_id, item in metadata.items():

        source = sources[document_id]

        require(
            source["id"] == document_id
            and source["filename"] == item["filename"]
            and source["page_count"] == item["page_count"]
            and source["pdf_sha256"] == item["sha256"],
            f"Source metadata mismatch: {document_id}",
        )

        require(
            source["fileurl"] == build_source_url(
                document_id,
                item["filename"],
            ),
            f"Source URL mismatch: {document_id}",
        )

    test_ids = set(
        guard_result["document_ids"]
    )

    development_ids = set(metadata) - test_ids

    require(
        len(test_ids) == 150
        and len(development_ids) == 200
        and not (test_ids & development_ids),
        "Invalid frozen split coverage",
    )

    extraction_schema = read_json(
        project_file(
            "schemas/extraction.schema.json"
        )
    )

    proposal_schema = read_json(
        project_file(
            "schemas/grounded_proposal.schema.json"
        )
    )

    Draft202012Validator.check_schema(
        extraction_schema
    )

    Draft202012Validator.check_schema(
        proposal_schema
    )

    return {
        "coverage": coverage,
        "metadata": metadata,
        "sources": sources,
        "split_ids": {
            "development": development_ids,
            "test": test_ids,
        },
        "fingerprints": fingerprints,
        "extraction_validator": (
            Draft202012Validator(extraction_schema)
        ),
        "proposal_validator": (
            Draft202012Validator(proposal_schema)
        ),
    }


def build_proposal(
    field: dict,
    document_id: str,
    dataset_split: str,
    method: str,
    page: dict,
    source_path: str,
    record_index: int,
    field_index: int,
    additional: bool,
    validator: Draft202012Validator,
) -> dict:

    page_number = page["page_number"]

    require(
        field["page_number"] == page_number,
        f"Field page mismatch: {document_id}",
    )

    require(
        field["field_name"] in EXPECTED_FIELDS,
        f"Unknown field: {field['field_name']}",
    )

    require(
        additional == (page_number > 1),
        "Additional-page provenance mismatch",
    )

    bbox_dict = field["bbox"]

    bbox = [
        bbox_dict["xmin"],
        bbox_dict["ymin"],
        bbox_dict["xmax"],
        bbox_dict["ymax"],
    ]

    width = page["image_width"]

    height = page["image_height"]

    validate_bbox(
        bbox,
        width,
        height,
    )

    confidence = field["confidence"]

    require(
        confidence is None
        or (
            finite_number(confidence)
            and 0 <= confidence <= 1
        ),
        "Invalid proposal confidence",
    )

    rule_version = RULE_VERSIONS[
        (dataset_split, method)
    ]

    if additional:

        rule_version = (
            ADDITIONAL_RULE_VERSION
            + "/"
            + method
        )

    proposal = {
        "proposal_id": make_proposal_id(
            dataset_split,
            method,
            document_id,
            page_number,
            source_path,
            record_index,
            field_index,
        ),
        "document_id": document_id,
        "dataset_split": dataset_split,
        "method": method,
        "field": field["field_name"],
        "value": proposal_value(field),
        "raw_text": field["raw_text"],
        "normalized_text": field["normalized_text"],
        "page_number": page_number,
        "bbox": bbox,
        "image_width": width,
        "image_height": height,
        "confidence": confidence,
        "model_version": MODEL_VERSION,
        "rule_version": rule_version,
        "source_prediction_path": source_path,
        "source_record_index": record_index,
        "source_field_index": field_index,
        "post_evaluation_extension": additional,
        "original_evaluation_scope": not additional,
    }

    validator.validate(proposal)

    return proposal


def load_method_records(
    context: dict,
    dataset_split: str,
    method: str,
) -> tuple[list, list, list]:

    expected = EXPECTED_COUNTS[
        (dataset_split, method)
    ]

    coverage = context["coverage"][
        "split_results"
    ][dataset_split][method]

    document_ids = context["split_ids"][
        dataset_split
    ]

    metadata = context["metadata"]

    original_path = coverage[
        "original_prediction_path"
    ]

    additional_path = coverage[
        "additional_prediction_path"
    ]

    original = read_json(
        project_file(original_path)
    )

    additional = read_json(
        project_file(additional_path)
    )

    require(
        isinstance(original, list)
        and isinstance(additional, list),
        "Prediction inputs must contain lists",
    )

    require(
        len(original) == expected["documents"],
        "Unexpected original record count",
    )

    require(
        len(original) + len(additional)
        == expected["pages"],
        "Unexpected method-page record count",
    )

    expected_pages = {
        (document_id, page["page_number"])
        for document_id in document_ids
        for page in metadata[document_id]["pages"]
    }

    seen_pages = set()

    proposals = []

    page_logs = []

    proposal_ids = set()

    field_counts = Counter()

    for is_additional, source_path, records in (
        (False, original_path, original),
        (True, additional_path, additional),
    ):

        for record_index, record in enumerate(records):

            document_id = record["document_id"]

            require(
                document_id in document_ids,
                f"Document outside split: {document_id}",
            )

            require(
                record["dataset_split"] == dataset_split
                and record["method"] == method,
                f"Prediction identity mismatch: {document_id}",
            )

            page_number = (
                record["page_number"]
                if is_additional
                else 1
            )

            require(
                type(page_number) is int
                and page_number >= 1,
                "Invalid record page number",
            )

            require(
                is_additional == (page_number > 1),
                "Record page provenance mismatch",
            )

            page_key = (
                document_id,
                page_number,
            )

            require(
                page_key in expected_pages,
                f"Unexpected page: {page_key}",
            )

            require(
                page_key not in seen_pages,
                f"Duplicate page record: {page_key}",
            )

            seen_pages.add(page_key)

            page = next(
                item
                for item in metadata[
                    document_id
                ]["pages"]
                if item["page_number"] == page_number
            )

            status = record["status"]

            errors = record["errors"]

            fields = record["fields"]

            require(
                status in EXPECTED_STATUSES,
                f"Unknown status: {status}",
            )

            require(
                isinstance(errors, list)
                and isinstance(fields, list),
                "Invalid record fields or errors",
            )

            if status == "success":

                require(
                    not errors,
                    "Successful record contains errors",
                )

            else:

                require(
                    bool(errors),
                    "Non-success record lacks errors",
                )

            if status == "failed":

                require(
                    not fields,
                    "Failed record contains predictions",
                )

            if is_additional:

                require(
                    record["post_evaluation_extension"]
                    is True
                    and record["scored"] is False,
                    "Additional-page scoring flag mismatch",
                )

                require(
                    record["image_width"]
                    == page["image_width"]
                    and record["image_height"]
                    == page["image_height"],
                    "Additional-page dimensions mismatch",
                )

            elif status == "success":

                require(
                    record["pages_processed"] == [1],
                    "Unexpected original page coverage",
                )

            page_logs.append({
                "document_id": document_id,
                "dataset_split": dataset_split,
                "method": method,
                "page_number": page_number,
                "status": status,
                "errors": errors,
                "proposal_count": len(fields),
                "source_prediction_path": source_path,
                "source_record_index": record_index,
                "post_evaluation_extension": (
                    is_additional
                ),
                "processing_time_seconds": record.get(
                    "processing_time_seconds"
                ),
            })

            for field_index, field in enumerate(fields):

                proposal = build_proposal(
                    field=field,
                    document_id=document_id,
                    dataset_split=dataset_split,
                    method=method,
                    page=page,
                    source_path=source_path,
                    record_index=record_index,
                    field_index=field_index,
                    additional=is_additional,
                    validator=context[
                        "proposal_validator"
                    ],
                )

                proposal_id = proposal["proposal_id"]

                require(
                    proposal_id not in proposal_ids,
                    "Duplicate proposal ID",
                )

                proposal_ids.add(proposal_id)

                proposals.append(proposal)

                field_counts[
                    "additional"
                    if is_additional
                    else "original"
                ] += 1

    require(
        seen_pages == expected_pages,
        "Incomplete method-page coverage",
    )

    require(
        field_counts["original"]
        == expected["original_fields"],
        "Original proposal count mismatch",
    )

    require(
        field_counts["additional"]
        == expected["additional_fields"],
        "Additional proposal count mismatch",
    )

    require(
        len(proposals) == expected["proposals"],
        "Total proposal count mismatch",
    )

    require(
        dict(Counter(
            item["field"]
            for item in proposals
        )) == coverage["field_counts"],
        "Per-field proposal counts differ",
    )

    proposals.sort(
        key=lambda item: (
            item["document_id"],
            item["page_number"],
            item["bbox"][1],
            item["bbox"][0],
            item["field"],
            item["proposal_id"],
        )
    )

    page_logs.sort(
        key=lambda item: (
            item["document_id"],
            item["page_number"],
        )
    )

    grouped = defaultdict(list)

    for proposal in proposals:

        grouped[
            proposal["document_id"]
        ].append(proposal)

    extraction_records = []

    selection_records = []

    for document_id in sorted(document_ids):

        fields, selected_ids = (
            select_document_fields(
                grouped[document_id]
            )
        )

        source = context["sources"][
            document_id
        ]

        extraction = {
            "id": document_id,
            "filename": source["filename"],
            "fileurl": source["fileurl"],
            "fields": fields,
        }

        context["extraction_validator"].validate(
            extraction
        )

        extraction_records.append(extraction)

        selection_records.append({
            "document_id": document_id,
            "dataset_split": dataset_split,
            "method": method,
            "selected_proposal_ids": selected_ids,
            "candidate_proposal_count": len(
                grouped[document_id]
            ),
            "selection_policy_version": "1.0",
        })

    require(
        len(extraction_records)
        == expected["documents"],
        "Extraction document count mismatch",
    )

    return (
        extraction_records,
        proposals,
        {
            "page_logs": page_logs,
            "selection_records": selection_records,
        },
    )


def build_method_summary(
    extractions: list[dict],
    proposals: list[dict],
    logs: dict,
) -> dict:

    page_logs = logs["page_logs"]

    status_counts = Counter(
        item["status"]
        for item in page_logs
    )

    selected_counts = {
        field: sum(
            record["fields"][field] is not None
            for record in extractions
        )
        for field in EXPECTED_FIELDS
    }

    null_counts = {
        field: len(extractions) - count
        for field, count in selected_counts.items()
    }

    return {
        "document_count": len(extractions),
        "page_record_count": len(page_logs),
        "proposal_count": len(proposals),
        "original_proposal_count": sum(
            not item["post_evaluation_extension"]
            for item in proposals
        ),
        "additional_proposal_count": sum(
            item["post_evaluation_extension"]
            for item in proposals
        ),
        "page_status_counts": dict(status_counts),
        "proposal_field_counts": dict(
            Counter(
                item["field"]
                for item in proposals
            )
        ),
        "selected_field_counts": selected_counts,
        "null_field_counts": null_counts,
        "documents_without_selected_fields": sum(
            all(
                value is None
                for value in item["fields"].values()
            )
            for item in extractions
        ),
        "selected_additional_page_fields": sum(
            proposal["post_evaluation_extension"]
            for proposal in proposals
            if proposal["proposal_id"] in {
                proposal_id
                for record in logs["selection_records"]
                for proposal_id in record[
                    "selected_proposal_ids"
                ].values()
                if proposal_id is not None
            }
        ),
    }


def write_jsonl(
    path: Path,
    records: list[dict],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        for record in records:

            handle.write(
                canonical_json(record) + "\n"
            )


def write_json(
    path: Path,
    payload: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
        newline="\n",
    ) as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def read_jsonl(path: Path) -> list[dict]:

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1,
        ):

            require(
                bool(line.strip()),
                f"Blank JSONL line: {path}:{line_number}",
            )

            record = json.loads(line)

            require(
                isinstance(record, dict),
                f"Invalid JSONL record: {path}:{line_number}",
            )

            records.append(record)

    return records


def verify_selection_links(
    extractions: list[dict],
    proposals: list[dict],
    selections: list[dict],
) -> None:

    proposal_map = {
        item["proposal_id"]: item
        for item in proposals
    }

    require(
        len(proposal_map) == len(proposals),
        "Duplicate proposal IDs",
    )

    selection_map = {
        item["document_id"]: item
        for item in selections
    }

    require(
        len(selection_map)
        == len(selections)
        == len(extractions),
        "Invalid selection record coverage",
    )

    require(
        set(selection_map)
        == {
            item["id"]
            for item in extractions
        },
        "Selection document IDs mismatch",
    )

    grouped = defaultdict(list)

    for proposal in proposals:

        grouped[
            proposal["document_id"]
        ].append(proposal)

    for extraction in extractions:

        document_id = extraction["id"]

        selection = selection_map[
            document_id
        ]

        expected_fields, expected_ids = (
            select_document_fields(
                grouped[document_id]
            )
        )

        require(
            extraction["fields"] == expected_fields,
            "Document field selection mismatch",
        )

        require(
            selection["selected_proposal_ids"]
            == expected_ids,
            "Selected proposal identity mismatch",
        )

        for field, value in (
            extraction["fields"].items()
        ):

            proposal_id = selection[
                "selected_proposal_ids"
            ][field]

            if value is None:

                require(
                    proposal_id is None,
                    "Null field references a proposal",
                )

                continue

            require(
                proposal_id in proposal_map,
                "Selected proposal is missing",
            )

            proposal = proposal_map[
                proposal_id
            ]

            require(
                proposal["document_id"]
                == document_id
                and proposal["field"] == field
                and proposal["value"] == value,
                "Selected proposal does not match field",
            )


def run_export(
    apply: bool = False,
) -> dict:

    context = load_context()

    datasets = {}

    summaries = {}

    all_proposal_ids = set()

    total_extractions = 0

    total_proposals = 0

    total_page_records = 0

    for dataset_split, method in EXPECTED_COUNTS:

        key = f"{dataset_split}_{method}"

        extractions, proposals, logs = (
            load_method_records(
                context,
                dataset_split,
                method,
            )
        )

        verify_selection_links(
            extractions,
            proposals,
            logs["selection_records"],
        )

        for proposal in proposals:

            proposal_id = proposal["proposal_id"]

            require(
                proposal_id not in all_proposal_ids,
                "Cross-export duplicate proposal ID",
            )

            all_proposal_ids.add(proposal_id)

        datasets[key] = {
            "extractions": extractions,
            "proposals": proposals,
            "logs": logs,
        }

        summaries[key] = build_method_summary(
            extractions,
            proposals,
            logs,
        )

        total_extractions += len(extractions)

        total_proposals += len(proposals)

        total_page_records += len(
            logs["page_logs"]
        )

    require(
        total_extractions == 700,
        "Unexpected total extraction count",
    )

    require(
        total_proposals == 2367,
        "Unexpected total proposal count",
    )

    require(
        total_page_records == 1082,
        "Unexpected total page record count",
    )

    verify_hashes(
        context["fingerprints"]
    )

    output_files = {}

    for key, dataset in datasets.items():

        output_files[
            f"extractions/{key}.jsonl"
        ] = dataset["extractions"]

        output_files[
            f"grounded_proposals/{key}.jsonl"
        ] = dataset["proposals"]

        output_files[
            f"processing_logs/{key}.jsonl"
        ] = dataset["logs"]["page_logs"]

        output_files[
            f"selection_provenance/{key}.jsonl"
        ] = dataset["logs"]["selection_records"]

    manifest_name = "export_manifest_v1.json"

    destinations = [
        OUTPUT_ROOT / relative_path
        for relative_path in (
            *output_files,
            manifest_name,
        )
    ]

    for path in destinations:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    summary = {
        "export_version": VERSION,
        "created_at_utc": timestamp(),
        "mode": "apply" if apply else "preflight",
        "document_count": 350,
        "unique_page_count": 541,
        "extraction_record_count": total_extractions,
        "grounded_proposal_count": total_proposals,
        "method_page_record_count": total_page_records,
        "original_proposal_count": 1820,
        "additional_proposal_count": 547,
        "required_jsonl_file_count": 8,
        "supporting_jsonl_file_count": 8,
        "unique_proposal_ids_verified": True,
        "selection_provenance_verified": True,
        "schema_validation_passed": True,
        "complete_page_coverage": True,
        "original_experiment_unchanged": True,
        "original_scoring_scope": "first_page_only",
        "additional_pages_scored": False,
        "document_aggregation_scored": False,
        "post_evaluation_packaging": True,
        "ocr_performed": False,
        "ground_truth_accessed": False,
        "prediction_tuning_performed": False,
        "selection_policy": SELECTION_POLICY,
        "methods": summaries,
        "input_sha256": context["fingerprints"],
        "output_sha256": {},
        "outputs_written": 0,
        "limitations": [
            "Document aggregation is a post-evaluation "
            "packaging policy, not a validated accuracy "
            "improvement.",

            "Additional-page predictions are unscored.",

            "Original evaluation metrics apply only to "
            "the original first-page prediction scope.",

            "The all-page extension was implemented "
            "after original held-out evaluation.",

            "Source URLs reproduce the original download "
            "rule; live availability was not checked.",

            "Proposal counts are not correctness counts.",

            "Null fields indicate no selected prediction, "
            "not verified absence from the invoice.",
        ],
    }

    if not apply:

        return summary

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=".submission_export_",
            dir=OUTPUT_ROOT,
        )
    )

    created = []

    try:

        for relative_path, records in (
            output_files.items()
        ):

            temporary_path = (
                temporary / relative_path
            )

            write_jsonl(
                temporary_path,
                records,
            )

            restored = read_jsonl(
                temporary_path
            )

            require(
                restored == records,
                f"JSONL round-trip mismatch: {relative_path}",
            )

            summary["output_sha256"][
                relative_path
            ] = sha256_file(
                temporary_path
            )

        summary["outputs_written"] = (
            len(output_files) + 1
        )

        write_json(
            temporary / manifest_name,
            summary,
        )

        verify_hashes(
            context["fingerprints"]
        )

        for relative_path in (
            *output_files,
            manifest_name,
        ):

            source = temporary / relative_path

            destination = (
                OUTPUT_ROOT / relative_path
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Exclusive creation prevents overwriting
            # files created by another process.

            with destination.open("xb") as handle:

                created.append(destination)

                with source.open("rb") as original:

                    shutil.copyfileobj(
                        original,
                        handle,
                    )

        for relative_path, expected_hash in (
            summary["output_sha256"].items()
        ):

            require(
                sha256_file(
                    OUTPUT_ROOT / relative_path
                ) == expected_hash,
                f"Output fingerprint mismatch: {relative_path}",
            )

        verify_hashes(
            context["fingerprints"]
        )

    except BaseException:

        for path in reversed(created):

            path.unlink(missing_ok=True)

        raise

    finally:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

    return summary


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Export existing invoice predictions "
            "to assignment-required JSONL formats."
        )
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write validated submission artifacts.",
    )

    args = parser.parse_args()

    try:

        summary = run_export(
            apply=args.apply
        )

        printable = {
            key: value
            for key, value in summary.items()
            if key not in {
                "input_sha256",
                "output_sha256",
                "selection_policy",
            }
        }

        printable["input_fingerprints_verified"] = len(
            summary["input_sha256"]
        )

        printable["output_fingerprints"] = len(
            summary["output_sha256"]
        )

        print("SUBMISSION EXPORT")
        print("=" * 65)

        print(
            json.dumps(
                printable,
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nSUBMISSION EXPORT: PASSED")

        return 0

    except Exception as exc:

        print(
            f"SUBMISSION EXPORT: FAILED\n{exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
