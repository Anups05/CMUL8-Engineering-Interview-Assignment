
"""Independently validate finalized submission JSONL artifacts.

This validator does not import the submission exporter, run OCR,
read ground-truth annotations, or modify existing predictions.

It checks source occurrence preservation, document aggregation,
page coverage, schema compliance, and artifact fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator

from held_out_evaluation_guard import (
    HeldOutEvaluationGuard,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUBMISSION_ROOT = (
    PROJECT_ROOT / "artifacts/submission"
)

MANIFEST_PATH = (
    SUBMISSION_ROOT / "export_manifest_v1.json"
)

REPORT_PATH = (
    SUBMISSION_ROOT / "validation_report_v1.json"
)

COVERAGE_PATH = (
    PROJECT_ROOT
    / "reports/page_coverage_extension"
    / "complete_page_coverage_v1.json"
)

EXPECTED_COVERAGE_HASH = (
    "f14ec774711f03a0b7b06bfa261452a09"
    "1ee641e2a2f4882ffe43e5801565089"
)

EXPECTED_FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

EXPECTED_COUNTS = {
    "development_baseline": (200, 577, 310),
    "development_improved": (200, 750, 310),
    "test_baseline": (150, 428, 231),
    "test_improved": (150, 612, 231),
}

EXPECTED_SELECTED_COUNTS = {
    "development_baseline": 459,
    "development_improved": 493,
    "test_baseline": 347,
    "test_improved": 387,
}

EXPECTED_ADDITIONAL_SELECTIONS = {
    "development_baseline": 23,
    "development_improved": 22,
    "test_baseline": 11,
    "test_improved": 8,
}


class ExportValidationError(RuntimeError):
    """Raised when independent validation fails."""


def require(condition, message):

    if not condition:
        raise ExportValidationError(message)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_jsonl(path):

    records = []

    with path.open(
        encoding="utf-8"
    ) as handle:

        for number, line in enumerate(
            handle,
            start=1,
        ):

            require(
                bool(line.strip()),
                f"Blank JSONL line: {path}:{number}",
            )

            record = json.loads(line)

            require(
                isinstance(record, dict),
                f"Invalid record: {path}:{number}",
            )

            records.append(record)

    return records


def resolve_file(root, relative_path):

    root = root.resolve()

    path = (root / relative_path).resolve()

    require(
        path.is_relative_to(root),
        f"Unsafe path: {relative_path}",
    )

    require(
        path.is_file(),
        f"Missing file: {relative_path}",
    )

    return path


def verify_hashes(root, fingerprints):

    for relative_path, expected in (
        fingerprints.items()
    ):

        path = resolve_file(
            root,
            relative_path,
        )

        require(
            sha256_file(path) == expected,
            f"Fingerprint mismatch: {relative_path}",
        )

    return len(fingerprints)


def unique_index(records, key):

    indexed = {}

    for record in records:

        identity = key(record)

        require(
            identity not in indexed,
            f"Duplicate identity: {identity}",
        )

        indexed[identity] = record

    return indexed


def nonempty(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def expected_value(field):

    normalized = field["normalized_text"]

    if nonempty(normalized):
        return normalized

    require(
        nonempty(field["raw_text"]),
        "Source raw value is empty",
    )

    return field["raw_text"]


def expected_proposal_id(
    split,
    method,
    document_id,
    page_number,
    source_path,
    record_index,
    field_index,
):

    identity = {
        "dataset_split": split,
        "method": method,
        "document_id": document_id,
        "page_number": page_number,
        "source_prediction_path": source_path,
        "source_record_index": record_index,
        "source_field_index": field_index,
    }

    serialized = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    digest = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    return (
        f"{split}-{method}-{document_id}"
        f"-p{page_number:03d}-{digest}"
    )


def validate_bbox(proposal, page):

    bbox = proposal["bbox"]

    require(
        isinstance(bbox, list)
        and len(bbox) == 4,
        "Invalid bounding-box structure",
    )

    require(
        all(
            type(value) in (int, float)
            and math.isfinite(value)
            for value in bbox
        ),
        "Invalid bounding-box coordinates",
    )

    width = page["image_width"]

    height = page["image_height"]

    require(
        proposal["image_width"] == width
        and proposal["image_height"] == height,
        "Proposal image dimensions mismatch",
    )

    x1, y1, x2, y2 = bbox

    require(
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height,
        "Bounding box outside page boundaries",
    )


def independently_select(candidates):

    """Apply the documented selection priorities.

    Sequential filtering is used instead of importing
    or reproducing the exporter's tuple-ranking helper.
    """

    if not candidates:
        return None

    remaining = list(candidates)

    normalized = [
        item
        for item in remaining
        if nonempty(item["normalized_text"])
    ]

    if normalized:
        remaining = normalized

    first_page = [
        item
        for item in remaining
        if item["page_number"] == 1
    ]

    if first_page:
        remaining = first_page

    known_confidence = [
        item
        for item in remaining
        if item["confidence"] is not None
    ]

    if known_confidence:

        maximum = max(
            item["confidence"]
            for item in known_confidence
        )

        remaining = [
            item
            for item in known_confidence
            if item["confidence"] == maximum
        ]

    earliest_page = min(
        item["page_number"]
        for item in remaining
    )

    remaining = [
        item
        for item in remaining
        if item["page_number"] == earliest_page
    ]

    highest_position = min(
        item["bbox"][1]
        for item in remaining
    )

    remaining = [
        item
        for item in remaining
        if item["bbox"][1] == highest_position
    ]

    leftmost_position = min(
        item["bbox"][0]
        for item in remaining
    )

    remaining = [
        item
        for item in remaining
        if item["bbox"][0] == leftmost_position
    ]

    return min(
        remaining,
        key=lambda item: item["proposal_id"],
    )


def load_source_occurrences(
    coverage,
    expected_ids,
    metadata,
    split,
    method,
):

    occurrences = {}

    page_records = {}

    for additional, path_key in (
        (False, "original_prediction_path"),
        (True, "additional_prediction_path"),
    ):

        relative_path = coverage[path_key]

        records = read_json(
            resolve_file(
                PROJECT_ROOT,
                relative_path,
            )
        )

        require(
            isinstance(records, list),
            "Source predictions must be a list",
        )

        for record_index, record in enumerate(
            records
        ):

            document_id = record["document_id"]

            require(
                document_id in expected_ids,
                "Source document outside frozen split",
            )

            require(
                record["dataset_split"] == split
                and record["method"] == method,
                "Source prediction identity mismatch",
            )

            page_number = (
                record["page_number"]
                if additional
                else 1
            )

            require(
                additional == (page_number > 1),
                "Invalid source page provenance",
            )

            page_key = (
                document_id,
                page_number,
            )

            require(
                page_key in metadata,
                f"Unknown source page: {page_key}",
            )

            require(
                page_key not in page_records,
                f"Duplicate source page: {page_key}",
            )

            require(
                record["status"] == "success"
                and not record["errors"],
                f"Unexpected source status: {page_key}",
            )

            if additional:

                require(
                    record["post_evaluation_extension"]
                    is True
                    and record["scored"] is False,
                    "Additional source provenance mismatch",
                )

                page = metadata[page_key]

                require(
                    record["image_width"]
                    == page["image_width"]
                    and record["image_height"]
                    == page["image_height"],
                    "Additional source dimensions mismatch",
                )

            else:

                require(
                    record["pages_processed"] == [1],
                    "Unexpected original page coverage",
                )

            page_records[page_key] = {
                "record": record,
                "path": relative_path,
                "record_index": record_index,
                "additional": additional,
            }

            for field_index, field in enumerate(
                record["fields"]
            ):

                require(
                    field["page_number"] == page_number,
                    "Source field page mismatch",
                )

                reference = (
                    relative_path,
                    record_index,
                    field_index,
                )

                require(
                    reference not in occurrences,
                    "Duplicate source occurrence",
                )

                occurrences[reference] = {
                    "document_id": document_id,
                    "page_number": page_number,
                    "field": field,
                    "additional": additional,
                }

    expected_pages = {
        key
        for key in metadata
        if key[0] in expected_ids
    }

    require(
        set(page_records) == expected_pages,
        "Incomplete source page coverage",
    )

    return occurrences, page_records


def validate_method(
    key,
    context,
    global_proposal_ids,
):

    split, method = key.split("_", 1)

    expected_documents, expected_proposals, expected_pages = (
        EXPECTED_COUNTS[key]
    )

    expected_ids = context["split_ids"][split]

    extractions = read_jsonl(
        SUBMISSION_ROOT
        / "extractions"
        / f"{key}.jsonl"
    )

    proposals = read_jsonl(
        SUBMISSION_ROOT
        / "grounded_proposals"
        / f"{key}.jsonl"
    )

    page_logs = read_jsonl(
        SUBMISSION_ROOT
        / "processing_logs"
        / f"{key}.jsonl"
    )

    selections = read_jsonl(
        SUBMISSION_ROOT
        / "selection_provenance"
        / f"{key}.jsonl"
    )

    require(
        len(extractions) == expected_documents,
        f"Extraction count mismatch: {key}",
    )

    require(
        len(proposals) == expected_proposals,
        f"Proposal count mismatch: {key}",
    )

    require(
        len(page_logs) == expected_pages,
        f"Page log count mismatch: {key}",
    )

    require(
        len(selections) == expected_documents,
        f"Selection count mismatch: {key}",
    )

    extraction_map = unique_index(
        extractions,
        lambda item: item["id"],
    )

    selection_map = unique_index(
        selections,
        lambda item: item["document_id"],
    )

    log_map = unique_index(
        page_logs,
        lambda item: (
            item["document_id"],
            item["page_number"],
        ),
    )

    require(
        set(extraction_map) == expected_ids
        and set(selection_map) == expected_ids,
        f"Document coverage mismatch: {key}",
    )

    coverage = context["coverage"][
        "split_results"
    ][split][method]

    occurrences, source_pages = (
        load_source_occurrences(
            coverage=coverage,
            expected_ids=expected_ids,
            metadata=context["pages"],
            split=split,
            method=method,
        )
    )

    require(
        len(occurrences) == expected_proposals,
        f"Source occurrence count mismatch: {key}",
    )

    require(
        set(log_map) == set(source_pages),
        f"Page log coverage mismatch: {key}",
    )

    seen_references = set()

    grouped = defaultdict(list)

    proposal_counts_by_page = Counter()

    field_counts = Counter()

    original_count = 0

    additional_count = 0

    for proposal in proposals:

        context["proposal_validator"].validate(
            proposal
        )

        require(
            proposal["dataset_split"] == split
            and proposal["method"] == method,
            "Exported proposal identity mismatch",
        )

        document_id = proposal["document_id"]

        page_number = proposal["page_number"]

        require(
            document_id in expected_ids,
            "Proposal outside frozen split",
        )

        proposal_id = proposal["proposal_id"]

        require(
            proposal_id not in global_proposal_ids,
            f"Duplicate proposal ID: {proposal_id}",
        )

        global_proposal_ids.add(proposal_id)

        reference = (
            proposal["source_prediction_path"],
            proposal["source_record_index"],
            proposal["source_field_index"],
        )

        require(
            reference in occurrences,
            f"Invalid source reference: {reference}",
        )

        require(
            reference not in seen_references,
            f"Repeated source reference: {reference}",
        )

        seen_references.add(reference)

        source = occurrences[reference]

        field = source["field"]

        additional = source["additional"]

        require(
            document_id == source["document_id"]
            and page_number == source["page_number"],
            "Proposal source document/page mismatch",
        )

        require(
            proposal["field"] == field["field_name"]
            and proposal["raw_text"] == field["raw_text"]
            and proposal["normalized_text"]
            == field["normalized_text"]
            and proposal["confidence"]
            == field["confidence"],
            "Proposal content differs from source",
        )

        require(
            proposal["value"] == expected_value(field),
            "Exported proposal value mismatch",
        )

        bbox = field["bbox"]

        require(
            proposal["bbox"] == [
                bbox["xmin"],
                bbox["ymin"],
                bbox["xmax"],
                bbox["ymax"],
            ],
            "Exported bounding box differs from source",
        )

        require(
            proposal["post_evaluation_extension"]
            is additional
            and proposal["original_evaluation_scope"]
            is (not additional),
            "Proposal provenance mismatch",
        )

        expected_id = expected_proposal_id(
            split,
            method,
            document_id,
            page_number,
            reference[0],
            reference[1],
            reference[2],
        )

        require(
            proposal_id == expected_id,
            "Deterministic proposal ID mismatch",
        )

        require(
            proposal["model_version"]
            == "Tesseract 5.5.6.20261219",
            "Unexpected OCR model version",
        )

        if additional:

            expected_rule = (
                "additional_page_extension_v1"
                f"@aa81bff/{method}"
            )

        elif split == "test":

            expected_rule = (
                f"held_out_inference_v1/{method}"
                "@50c5bb5"
            )

        elif method == "baseline":

            expected_rule = (
                "baseline_dev_v1@f9c9090"
            )

        else:

            expected_rule = (
                "field_policy_integrated_dev_v1"
                "@2c1510e"
            )

        require(
            proposal["rule_version"] == expected_rule,
            "Rule version mismatch",
        )

        page_key = (
            document_id,
            page_number,
        )

        validate_bbox(
            proposal,
            context["pages"][page_key],
        )

        grouped[document_id].append(proposal)

        proposal_counts_by_page[page_key] += 1

        field_counts[proposal["field"]] += 1

        if additional:
            additional_count += 1
        else:
            original_count += 1

    require(
        seen_references == set(occurrences),
        "Source occurrences missing from export",
    )

    require(
        original_count
        == coverage["original_field_count"]
        and additional_count
        == coverage["additional_field_count"],
        "Original/additional occurrence totals differ",
    )

    require(
        dict(field_counts) == coverage["field_counts"],
        "Per-field occurrence totals differ",
    )

    for page_key, log in log_map.items():

        source = source_pages[page_key]

        record = source["record"]

        require(
            log["dataset_split"] == split
            and log["method"] == method,
            "Processing log identity mismatch",
        )

        require(
            log["status"] == record["status"]
            and log["errors"] == record["errors"],
            "Processing log status mismatch",
        )

        require(
            log["source_prediction_path"]
            == source["path"]
            and log["source_record_index"]
            == source["record_index"],
            "Processing log source mismatch",
        )

        require(
            log["post_evaluation_extension"]
            is source["additional"],
            "Processing log provenance mismatch",
        )

        require(
            log["proposal_count"]
            == len(record["fields"])
            == proposal_counts_by_page[page_key],
            "Processing log proposal count mismatch",
        )

        require(
            log["processing_time_seconds"]
            == record.get("processing_time_seconds"),
            "Processing log timing mismatch",
        )

    selected_count = 0

    null_count = 0

    additional_selected = 0

    documents_without_values = 0

    for document_id, extraction in (
        extraction_map.items()
    ):

        context["extraction_validator"].validate(
            extraction
        )

        source = context["sources"][document_id]

        require(
            extraction["filename"] == source["filename"]
            and extraction["fileurl"] == source["fileurl"],
            "Extraction source URL or filename mismatch",
        )

        selection = selection_map[document_id]

        require(
            selection["dataset_split"] == split
            and selection["method"] == method,
            "Selection record identity mismatch",
        )

        require(
            selection["selection_policy_version"] == "1.0",
            "Selection policy version mismatch",
        )

        require(
            selection["candidate_proposal_count"]
            == len(grouped[document_id]),
            "Selection candidate count mismatch",
        )

        require(
            set(extraction["fields"])
            == set(EXPECTED_FIELDS),
            "Unexpected extraction fields",
        )

        require(
            set(selection["selected_proposal_ids"])
            == set(EXPECTED_FIELDS),
            "Unexpected selection fields",
        )

        document_selected = 0

        for field_name in EXPECTED_FIELDS:

            candidates = [
                proposal
                for proposal in grouped[document_id]
                if proposal["field"] == field_name
            ]

            expected = independently_select(
                candidates
            )

            actual_value = extraction[
                "fields"
            ][field_name]

            actual_id = selection[
                "selected_proposal_ids"
            ][field_name]

            if expected is None:

                require(
                    actual_value is None
                    and actual_id is None,
                    "Missing field must contain null",
                )

                null_count += 1

            else:

                require(
                    actual_value == expected["value"]
                    and actual_id
                    == expected["proposal_id"],
                    "Document aggregation policy mismatch",
                )

                selected_count += 1

                document_selected += 1

                if expected[
                    "post_evaluation_extension"
                ]:

                    additional_selected += 1

        if document_selected == 0:

            documents_without_values += 1

    require(
        selected_count + null_count
        == expected_documents * len(EXPECTED_FIELDS),
        "Document field-slot accounting mismatch",
    )

    require(
        selected_count == EXPECTED_SELECTED_COUNTS[key],
        "Selected value count mismatch",
    )

    require(
        additional_selected
        == EXPECTED_ADDITIONAL_SELECTIONS[key],
        "Additional-page selection count mismatch",
    )

    result = {
        "documents": len(extractions),
        "grounded_proposals": len(proposals),
        "page_logs": len(page_logs),
        "selection_records": len(selections),
        "original_proposals": original_count,
        "additional_proposals": additional_count,
        "source_occurrences_verified": len(
            seen_references
        ),
        "selected_values": selected_count,
        "null_values": null_count,
        "additional_page_selected_values": (
            additional_selected
        ),
        "documents_without_selected_values": (
            documents_without_values
        ),
        "validation_passed": True,
    }

    print(
        f"PASS: {key} | "
        f"{len(extractions)} documents | "
        f"{len(proposals)} proposals | "
        f"{len(page_logs)} pages"
    )

    return result


def run_validation(write_report=False):

    if write_report:

        require(
            not REPORT_PATH.exists(),
            f"Validation report already exists: {REPORT_PATH}",
        )

    manifest_hash = sha256_file(
        MANIFEST_PATH
    )

    manifest = read_json(
        MANIFEST_PATH
    )

    require(
        manifest["mode"] == "apply"
        and manifest["outputs_written"] == 17,
        "Submission export is not finalized",
    )

    require(
        manifest["schema_validation_passed"] is True
        and manifest["original_experiment_unchanged"]
        is True,
        "Invalid export manifest status",
    )

    require(
        manifest["additional_pages_scored"] is False
        and manifest["document_aggregation_scored"]
        is False,
        "Invalid scoring scope",
    )

    input_hashes = manifest["input_sha256"]

    output_hashes = manifest["output_sha256"]

    require(
        len(input_hashes) == 219,
        "Unexpected input fingerprint count",
    )

    expected_output_paths = {
        f"{folder}/{key}.jsonl"
        for folder in (
            "extractions",
            "grounded_proposals",
            "processing_logs",
            "selection_provenance",
        )
        for key in EXPECTED_COUNTS
    }

    require(
        set(output_hashes) == expected_output_paths,
        "Unexpected output fingerprint paths",
    )

    actual_jsonl_paths = {
        path.relative_to(
            SUBMISSION_ROOT
        ).as_posix()
        for path in SUBMISSION_ROOT.rglob("*.jsonl")
    }

    require(
        actual_jsonl_paths == expected_output_paths,
        "Unexpected submission JSONL files",
    )

    input_count = verify_hashes(
        PROJECT_ROOT,
        input_hashes,
    )

    output_count = verify_hashes(
        SUBMISSION_ROOT,
        output_hashes,
    )

    require(
        sha256_file(COVERAGE_PATH)
        == EXPECTED_COVERAGE_HASH,
        "Complete-page coverage report changed",
    )

    coverage = read_json(
        COVERAGE_PATH
    )

    require(
        coverage["verification_passed"] is True
        and coverage["complete_page_coverage"] is True,
        "Invalid page coverage report",
    )

    guard = HeldOutEvaluationGuard()

    authorization = guard.verify()

    require(
        authorization["authorization_passed"] is True
        and authorization["ground_truth_accessed"]
        is False,
        "Held-out guard verification failed",
    )

    metadata = read_json(
        PROJECT_ROOT / "artifacts/image_metadata.json"
    )

    metadata_map = unique_index(
        metadata,
        lambda item: item["document_id"],
    )

    require(
        len(metadata_map) == 350,
        "Unexpected document metadata count",
    )

    pages = {}

    for document_id, document in (
        metadata_map.items()
    ):

        require(
            len(document["pages"])
            == document["page_count"],
            "Document page count mismatch",
        )

        require(
            [
                page["page_number"]
                for page in document["pages"]
            ]
            == list(
                range(1, document["page_count"] + 1)
            ),
            "Document page sequence mismatch",
        )

        for page in document["pages"]:

            page_key = (
                document_id,
                page["page_number"],
            )

            require(
                page_key not in pages,
                "Duplicate metadata page",
            )

            pages[page_key] = page

    require(
        len(pages) == 541,
        "Unexpected metadata page count",
    )

    source_mapping = read_json(
        SUBMISSION_ROOT / "source_urls.json"
    )

    sources = source_mapping["documents"]

    require(
        set(sources) == set(metadata_map),
        "Source mapping document coverage mismatch",
    )

    urls = set()

    for document_id, source in sources.items():

        document = metadata_map[document_id]

        filename = document["filename"]

        prefix = "/".join(document_id[:4])

        expected_url = (
            "https://ucsf-idl-dataset.s3.amazonaws.com/"
            f"{prefix}/{document_id}/{filename}"
        )

        require(
            source["id"] == document_id
            and source["filename"] == filename
            and source["fileurl"] == expected_url
            and source["page_count"]
            == document["page_count"]
            and source["pdf_sha256"]
            == document["sha256"],
            f"Source mapping mismatch: {document_id}",
        )

        require(
            source["fileurl"] not in urls,
            "Duplicate source URL",
        )

        urls.add(source["fileurl"])

    chosen = read_json(
        PROJECT_ROOT / "artifacts/chosen_fields.json"
    )

    require(
        tuple(chosen["selected_fields"])
        == EXPECTED_FIELDS,
        "Chosen field configuration mismatch",
    )

    require(
        chosen["document_level_selection_policy"]
        == manifest["selection_policy"],
        "Document selection policy mismatch",
    )

    test_ids = set(
        authorization["document_ids"]
    )

    require(
        test_ids <= set(metadata_map),
        "Unknown held-out document ID",
    )

    development_ids = set(metadata_map) - test_ids

    require(
        len(development_ids) == 200
        and len(test_ids) == 150,
        "Unexpected frozen split counts",
    )

    extraction_schema = read_json(
        PROJECT_ROOT / "schemas/extraction.schema.json"
    )

    proposal_schema = read_json(
        PROJECT_ROOT
        / "schemas/grounded_proposal.schema.json"
    )

    Draft202012Validator.check_schema(
        extraction_schema
    )

    Draft202012Validator.check_schema(
        proposal_schema
    )

    context = {
        "coverage": coverage,
        "sources": sources,
        "pages": pages,
        "split_ids": {
            "development": development_ids,
            "test": test_ids,
        },
        "extraction_validator": (
            Draft202012Validator(extraction_schema)
        ),
        "proposal_validator": (
            Draft202012Validator(proposal_schema)
        ),
    }

    global_proposal_ids = set()

    results = {}

    print("INDEPENDENT SUBMISSION VALIDATION")
    print("=" * 65)

    for key in EXPECTED_COUNTS:

        results[key] = validate_method(
            key,
            context,
            global_proposal_ids,
        )

    totals = {}

    for name in (
        "documents",
        "grounded_proposals",
        "page_logs",
        "selection_records",
        "original_proposals",
        "additional_proposals",
        "source_occurrences_verified",
        "selected_values",
        "null_values",
        "additional_page_selected_values",
        "documents_without_selected_values",
    ):

        totals[name] = sum(
            item[name]
            for item in results.values()
        )

    expected_totals = {
        "documents": 700,
        "grounded_proposals": 2367,
        "page_logs": 1082,
        "selection_records": 700,
        "original_proposals": 1820,
        "additional_proposals": 547,
        "source_occurrences_verified": 2367,
        "selected_values": 1686,
        "null_values": 1814,
        "additional_page_selected_values": 64,
        "documents_without_selected_values": 31,
    }

    require(
        totals == expected_totals,
        f"Aggregate validation mismatch: {totals}",
    )

    require(
        len(global_proposal_ids) == 2367,
        "Global proposal uniqueness check failed",
    )

    verify_hashes(
        PROJECT_ROOT,
        input_hashes,
    )

    verify_hashes(
        SUBMISSION_ROOT,
        output_hashes,
    )

    require(
        sha256_file(MANIFEST_PATH) == manifest_hash,
        "Export manifest changed during validation",
    )

    final_authorization = guard.verify()

    require(
        final_authorization["authorization_passed"]
        is True
        and final_authorization["ground_truth_accessed"]
        is False,
        "Final held-out guard verification failed",
    )

    report = {
        "validation_id": "submission_validation_v1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "validation_passed": True,
        "unique_documents": 350,
        "unique_pages": 541,
        "source_urls_verified": len(urls),
        "input_fingerprints_verified": input_count,
        "output_fingerprints_verified": output_count,
        "unique_proposal_ids_verified": len(
            global_proposal_ids
        ),
        "document_field_slots_verified": (
            totals["selected_values"]
            + totals["null_values"]
        ),
        "schema_validation_passed": True,
        "source_occurrence_preservation_verified": True,
        "bounding_box_correspondence_verified": True,
        "document_selection_policy_verified": True,
        "page_processing_logs_verified": True,
        "complete_page_coverage_verified": True,
        "held_out_guard_passed": True,
        "original_experiment_unchanged": True,
        "ground_truth_accessed": False,
        "ocr_performed": False,
        "prediction_tuning_performed": False,
        "original_scoring_scope": "first_page_only",
        "additional_pages_scored": False,
        "document_aggregation_scored": False,
        "live_url_availability_checked": False,
        "export_manifest_sha256": manifest_hash,
        "validator_sha256": sha256_file(
            Path(__file__)
        ),
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "methods": results,
        "totals": totals,
        "report_written": write_report,
        "limitations": [
            "Semantic validation verifies correspondence "
            "to existing predictions, not correctness "
            "against invoice ground truth.",

            "The all-page extension was implemented "
            "after the original held-out evaluation.",

            "Additional-page predictions and document "
            "aggregation remain unscored.",

            "Source URLs are verified against the original "
            "download rule, not live network availability.",

            "Null means no selected prediction, "
            "not verified field absence.",
        ],
    }

    if write_report:

        created = False

        try:

            with REPORT_PATH.open(
                "x",
                encoding="utf-8",
                newline="\n",
            ) as handle:

                created = True

                json.dump(
                    report,
                    handle,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                handle.write("\n")

            require(
                read_json(REPORT_PATH) == report,
                "Validation report round-trip mismatch",
            )

            verify_hashes(
                PROJECT_ROOT,
                input_hashes,
            )

            verify_hashes(
                SUBMISSION_ROOT,
                output_hashes,
            )

            require(
                sha256_file(MANIFEST_PATH)
                == manifest_hash,
                "Manifest changed after report writing",
            )

        except BaseException:

            if created:

                REPORT_PATH.unlink(
                    missing_ok=True
                )

            raise

    printable = {
        key: value
        for key, value in report.items()
        if key not in {
            "input_sha256",
            "output_sha256",
            "methods",
        }
    }

    print()

    print(
        json.dumps(
            printable,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nINDEPENDENT SUBMISSION VALIDATION: PASSED"
    )

    return report


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Independently validate finalized "
            "invoice submission artifacts."
        )
    )

    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Write the independent validation report.",
    )

    args = parser.parse_args()

    try:

        run_validation(
            write_report=args.write_report
        )

        return 0

    except Exception as exc:

        print(
            "INDEPENDENT SUBMISSION VALIDATION: "
            f"FAILED\n{exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
