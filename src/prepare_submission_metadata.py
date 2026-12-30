
"""Prepare assignment-required submission metadata and JSON schemas.

This is a post-evaluation packaging utility. It does not run OCR,
perform extraction, access annotations, or modify frozen predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

BASE_URL = "https://ucsf-idl-dataset.s3.amazonaws.com"

DATASET_REPOSITORY = "https://github.com/salesforce/inv-cdip"

DATASET_COMMIT = (
    "80a7c2cfb6838f4a02d04257444b528837d6fda9"
)

ORIGINAL_SOURCE_IDS_SHA256 = (
    "27147809332e010f30702e81383df940e"
    "5821bab18b0d4b2365e9a4c1c4e157f"
)

ORIGINAL_DOWNLOADER_SHA256 = (
    "2e48f1fdf736971924307681a01290095"
    "f0dc730506aded3d998568505ff58c3"
)

EXPECTED_DOCUMENT_COUNT = 350

EXPECTED_FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

FIELD_REASONS = {
    "invoice_date": (
        "Identifies the invoice issue date and supports "
        "accounting and chronological analysis."
    ),
    "invoice_number": (
        "Provides the primary invoice identifier for "
        "record matching and reconciliation."
    ),
    "total_amount": (
        "Captures the explicitly stated invoice total."
    ),
    "amount_due": (
        "Captures the explicitly stated payable amount "
        "without assuming it equals the invoice total."
    ),
    "purchase_order": (
        "Links invoices to purchasing and order records."
    ),
}

EXPECTED_COVERAGE = {
    "invoice_date": 196,
    "invoice_number": 190,
    "total_amount": 116,
    "amount_due": 94,
    "purchase_order": 44,
}

PROTECTED_HASHES = {
    "artifacts/dataset_split.json": (
        "3cfb4042ec3fd46377c82493ef660a91b"
        "143ef08fd5f610a8b0fa296021c8879"
    ),
    "schemas/field_config.json": (
        "3df82ae63c0a85697bd962898953b0475"
        "b33a5e38f2df24489e82afded972a37"
    ),
    "artifacts/image_metadata.json": (
        "658b30a92b6ddc3cf2da84442a49f412"
        "bfd383ab2173f4f6272b2a14e13f32e9"
    ),
    "artifacts/freezes/final_pipeline_v1.json": (
        "5bc262be0cfc425a14906782800a5f699"
        "e43d4ee84d8bf1306b97278c027d88f"
    ),
    "artifacts/page_coverage_extension/extension_freeze_v1.json": (
        "93aca95ff45ea7a7a14077de63a2b894"
        "566a69c4efe96eab38e01e838019812a"
    ),
    "reports/page_coverage_extension/complete_page_coverage_v1.json": (
        "f14ec774711f03a0b7b06bfa261452a09"
        "1ee641e2a2f4882ffe43e5801565089"
    ),
}

OUTPUT_PATHS = (
    "artifacts/chosen_fields.json",
    "artifacts/submission/source_urls.json",
    "schemas/extraction.schema.json",
    "schemas/grounded_proposal.schema.json",
)

SELECTION_POLICY = {
    "policy_version": "1.0",
    "purpose": "document_level_submission_packaging",
    "post_evaluation_policy": True,
    "accuracy_validated": False,
    "ranking_priority": [
        "nonempty_normalized_value",
        "original_first_page",
        "higher_available_confidence",
        "earlier_page_number",
        "top_to_bottom_left_to_right",
        "lexicographic_proposal_id",
    ],
    "missing_confidence_rank": -1,
    "missing_value": None,
    "raw_text_fallback": True,
    "preserve_all_grounded_occurrences": True,
    "derive_missing_values": False,
    "merge_total_and_amount_due": False,
    "original_evaluation_unchanged": True,
}


class SubmissionMetadataError(RuntimeError):
    """Raised when submission metadata validation fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SubmissionMetadataError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_source_ids(path: Path) -> list[str]:
    ids = [
        line.strip()
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    require(
        len(ids) == EXPECTED_DOCUMENT_COUNT,
        f"Unexpected source ID count: {len(ids)}",
    )

    require(
        len(set(ids)) == len(ids),
        "Duplicate source IDs detected",
    )

    for document_id in ids:
        require(
            re.fullmatch(
                r"[A-Za-z0-9]{4,}",
                document_id,
            ) is not None,
            f"Invalid source ID: {document_id}",
        )

    return ids


def verify_protected_inputs(
    root: Path,
) -> dict[str, str]:

    actual_hashes = {}

    for relative_path, expected_hash in (
        PROTECTED_HASHES.items()
    ):
        path = root / relative_path

        require(
            path.is_file(),
            f"Missing protected input: {relative_path}",
        )

        actual_hash = sha256_file(path)

        require(
            actual_hash == expected_hash,
            f"Protected input changed: {relative_path}",
        )

        actual_hashes[relative_path] = actual_hash

    return actual_hashes


def build_source_url(
    document_id: str,
    filename: str,
) -> str:

    require(
        re.fullmatch(
            r"[A-Za-z0-9]{4,}",
            document_id,
        ) is not None,
        f"Invalid document ID: {document_id}",
    )

    require(
        filename == f"{document_id}.pdf",
        f"Filename mismatch for {document_id}",
    )

    prefix = "/".join(document_id[:4])

    return (
        f"{BASE_URL}/{prefix}/"
        f"{document_id}/{filename}"
    )


def build_source_mapping(
    root: Path,
) -> dict[str, Any]:

    source_path = root / "artifacts/source_ids.txt"

    metadata_path = (
        root / "artifacts/image_metadata.json"
    )

    source_ids = read_source_ids(source_path)

    metadata = read_json(metadata_path)

    require(
        isinstance(metadata, list),
        "Image metadata must be a list",
    )

    require(
        len(metadata) == EXPECTED_DOCUMENT_COUNT,
        "Unexpected metadata document count",
    )

    metadata_ids = [
        item["document_id"]
        for item in metadata
    ]

    require(
        len(set(metadata_ids)) == len(metadata_ids),
        "Duplicate metadata document IDs",
    )

    require(
        set(source_ids) == set(metadata_ids),
        "Source IDs and metadata IDs differ",
    )

    documents = {}

    for item in sorted(
        metadata,
        key=lambda record: record["document_id"],
    ):
        document_id = item["document_id"]
        filename = item["filename"]

        page_count = item["page_count"]

        require(
            type(page_count) is int and page_count >= 1,
            f"Invalid page count: {document_id}",
        )

        require(
            re.fullmatch(
                r"[a-f0-9]{64}",
                item["sha256"],
            ) is not None,
            f"Invalid PDF fingerprint: {document_id}",
        )

        documents[document_id] = {
            "id": document_id,
            "filename": filename,
            "fileurl": build_source_url(
                document_id,
                filename,
            ),
            "page_count": page_count,
            "pdf_sha256": item["sha256"],
        }

    urls = [
        item["fileurl"]
        for item in documents.values()
    ]

    require(
        len(set(urls)) == EXPECTED_DOCUMENT_COUNT,
        "Duplicate source URLs detected",
    )

    require(
        sum(
            item["page_count"]
            for item in documents.values()
        ) == 541,
        "Unexpected total page count",
    )

    return {
        "schema_version": VERSION,
        "dataset": "INV-CDIP",
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_repository_commit": DATASET_COMMIT,
        "dataset_license": "CC BY-NC 4.0",
        "upstream_id_file": "test_set.txt",
        "upstream_id_file_sha256": (
            ORIGINAL_SOURCE_IDS_SHA256
        ),
        "original_downloader": "download_windows.py",
        "original_downloader_sha256": (
            ORIGINAL_DOWNLOADER_SHA256
        ),
        "local_source_id_file": (
            "artifacts/source_ids.txt"
        ),
        "local_source_id_sha256": (
            sha256_file(source_path)
        ),
        "metadata_sha256": sha256_file(metadata_path),
        "url_template": (
            BASE_URL
            + "/{id[0]}/{id[1]}/{id[2]}/{id[3]}"
            + "/{id}/{id}.pdf"
        ),
        "url_provenance": (
            "Reconstructed from the original downloader "
            "used for the successful dataset download."
        ),
        "upstream_id_coverage_previously_verified": True,
        "live_url_availability_checked": False,
        "document_count": len(documents),
        "total_pages": 541,
        "documents": documents,
    }


def build_chosen_fields(
    root: Path,
) -> dict[str, Any]:

    config_path = root / "schemas/field_config.json"

    config = read_json(config_path)

    require(
        config["selection_status"] == "finalized",
        "Field selection is not finalized",
    )

    require(
        config["selection_dataset"] == "development",
        "Unexpected field selection dataset",
    )

    require(
        config["development_document_count"] == 200,
        "Unexpected development document count",
    )

    require(
        tuple(config["selected_fields"])
        == EXPECTED_FIELDS,
        "Frozen selected fields do not match",
    )

    require(
        config["test_annotations_accessed"] is False,
        "Unexpected test access flag in field selection",
    )

    fields = {}

    for name in EXPECTED_FIELDS:

        original = config["fields"][name]

        count = original["development_documents"]

        require(
            type(count) is int,
            f"Invalid development document count for {name}",
        )

        require(
            count == EXPECTED_COVERAGE[name],
            f"Coverage mismatch for {name}",
        )

        # Use a tolerance to avoid rejecting mathematically
        # equivalent floating-point percentages.
        #
        # Example:
        # 116 / 200 * 100 = 57.99999999999999
        # instead of exactly 58.0.

        actual_percentage = original[
            "development_coverage_percentage"
        ]

        expected_percentage = count / 200 * 100

        require(
            type(actual_percentage) in (int, float)
            and math.isfinite(actual_percentage)
            and math.isclose(
                actual_percentage,
                expected_percentage,
                rel_tol=0.0,
                abs_tol=1e-9,
            ),
            (
                f"Coverage percentage mismatch for {name}: "
                f"expected {expected_percentage}, "
                f"received {actual_percentage}"
            ),
        )

        fields[name] = {
            "description": original["description"],
            "data_type": original["data_type"],
            "development_documents": count,
            "development_coverage_percentage": (
                actual_percentage
            ),
            "selection_reason": FIELD_REASONS[name],
            "key_aliases": original["key_aliases"],
        }

    return {
        "schema_version": VERSION,
        "selection_status": "finalized",
        "selection_dataset": "development",
        "development_document_count": 200,
        "selected_field_count": len(EXPECTED_FIELDS),
        "selected_fields": list(EXPECTED_FIELDS),
        "excluded_fields": config["excluded_fields"],
        "fields": fields,
        "selection_rationale": (
            config["selection_rationale"]
        ),
        "coverage_statistics_source": (
            config["coverage_statistics_source"]
        ),
        "coverage_statistics_semantically_corrected": (
            config[
                "coverage_statistics_semantically_corrected"
            ]
        ),
        "field_config_path": (
            "schemas/field_config.json"
        ),
        "field_config_sha256": (
            sha256_file(config_path)
        ),
        "original_extraction_policy": (
            config["extraction_policy"]
        ),
        "document_level_selection_policy": (
            SELECTION_POLICY
        ),
        "test_annotations_used_for_selection": False,
        "artifact_created_post_evaluation": True,
        "original_field_selection_unchanged": True,
    }


def build_extraction_schema() -> dict[str, Any]:

    return {
        "$schema": (
            "https://json-schema.org/draft/2020-12/schema"
        ),
        "title": "Document-level invoice extraction",
        "description": (
            "One JSONL record per PDF. All selected fields "
            "are required and contain a string or null."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": [
            "id",
            "filename",
            "fileurl",
            "fields",
        ],
        "properties": {
            "id": {
                "type": "string",
                "pattern": "^[A-Za-z0-9]{4,}$",
            },
            "filename": {
                "type": "string",
                "pattern": (
                    "^[A-Za-z0-9]{4,}\\.pdf$"
                ),
            },
            "fileurl": {
                "type": "string",
                "pattern": (
                    "^https://ucsf-idl-dataset"
                    "\\.s3\\.amazonaws\\.com/"
                ),
            },
            "fields": {
                "type": "object",
                "additionalProperties": False,
                "required": list(EXPECTED_FIELDS),
                "properties": {
                    name: {
                        "type": ["string", "null"],
                        "minLength": 1,
                    }
                    for name in EXPECTED_FIELDS
                },
            },
        },
    }


def build_grounded_proposal_schema() -> dict[str, Any]:

    properties = {
        "proposal_id": {
            "type": "string",
            "minLength": 1,
        },
        "document_id": {
            "type": "string",
            "pattern": "^[A-Za-z0-9]{4,}$",
        },
        "dataset_split": {
            "enum": ["development", "test"],
        },
        "method": {
            "enum": ["baseline", "improved"],
        },
        "field": {
            "enum": list(EXPECTED_FIELDS),
        },
        "value": {
            "type": "string",
            "minLength": 1,
        },
        "raw_text": {
            "type": "string",
            "minLength": 1,
        },
        "normalized_text": {
            "type": ["string", "null"],
        },
        "page_number": {
            "type": "integer",
            "minimum": 1,
        },
        "bbox": {
            "type": "array",
            "minItems": 4,
            "maxItems": 4,
            "items": {
                "type": "number",
                "minimum": 0,
            },
        },
        "image_width": {
            "type": "integer",
            "minimum": 1,
        },
        "image_height": {
            "type": "integer",
            "minimum": 1,
        },
        "confidence": {
            "type": ["number", "null"],
            "minimum": 0,
            "maximum": 1,
        },
        "model_version": {
            "type": "string",
            "minLength": 1,
        },
        "rule_version": {
            "type": "string",
            "minLength": 1,
        },
        "source_prediction_path": {
            "type": "string",
            "minLength": 1,
        },
        "source_record_index": {
            "type": "integer",
            "minimum": 0,
        },
        "source_field_index": {
            "type": "integer",
            "minimum": 0,
        },
        "post_evaluation_extension": {
            "type": "boolean",
        },
        "original_evaluation_scope": {
            "type": "boolean",
        },
    }

    return {
        "$schema": (
            "https://json-schema.org/draft/2020-12/schema"
        ),
        "title": "Grounded invoice field proposal",
        "description": (
            "One retained field occurrence with original "
            "page-image pixel coordinates in xyxy order."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
        "allOf": [
            {
                "if": {
                    "properties": {
                        "post_evaluation_extension": {
                            "const": True,
                        },
                    },
                },
                "then": {
                    "properties": {
                        "page_number": {
                            "minimum": 2,
                        },
                        "original_evaluation_scope": {
                            "const": False,
                        },
                    },
                },
                "else": {
                    "properties": {
                        "page_number": {
                            "const": 1,
                        },
                        "original_evaluation_scope": {
                            "const": True,
                        },
                    },
                },
            },
        ],
    }


def write_outputs(
    root: Path,
    outputs: dict[str, Any],
) -> None:

    created = []

    try:
        for relative_path, payload in outputs.items():

            path = root / relative_path

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            serialized = (
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

            with path.open(
                "x",
                encoding="utf-8",
                newline="\n",
            ) as handle:

                created.append(path)

                handle.write(serialized)

        verify_protected_inputs(root)

    except BaseException:

        for path in reversed(created):
            path.unlink(missing_ok=True)

        raise


def prepare_metadata(
    root: Path = PROJECT_ROOT,
    apply: bool = False,
) -> dict[str, Any]:

    before = verify_protected_inputs(root)

    for relative_path in OUTPUT_PATHS:
        require(
            not (root / relative_path).exists(),
            f"Output already exists: {relative_path}",
        )

    chosen_fields = build_chosen_fields(root)

    source_mapping = build_source_mapping(root)

    extraction_schema = build_extraction_schema()

    proposal_schema = build_grounded_proposal_schema()

    Draft202012Validator.check_schema(
        extraction_schema
    )

    Draft202012Validator.check_schema(
        proposal_schema
    )

    outputs = {
        "artifacts/chosen_fields.json": (
            chosen_fields
        ),
        "artifacts/submission/source_urls.json": (
            source_mapping
        ),
        "schemas/extraction.schema.json": (
            extraction_schema
        ),
        "schemas/grounded_proposal.schema.json": (
            proposal_schema
        ),
    }

    require(
        before == verify_protected_inputs(root),
        "Protected inputs changed during preparation",
    )

    if apply:
        write_outputs(root, outputs)

    return {
        "version": VERSION,
        "mode": "apply" if apply else "preflight",
        "selected_field_count": len(EXPECTED_FIELDS),
        "source_url_count": (
            source_mapping["document_count"]
        ),
        "total_pages": source_mapping["total_pages"],
        "schemas_validated": 2,
        "protected_inputs_verified": len(before),
        "outputs_written": len(outputs) if apply else 0,
        "output_paths": list(outputs),
        "original_experiment_unchanged": True,
        "ocr_performed": False,
        "ground_truth_accessed": False,
        "prediction_tuning_performed": False,
    }


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Prepare assignment submission metadata "
            "and JSON schemas."
        )
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write outputs after validation.",
    )

    args = parser.parse_args()

    try:
        summary = prepare_metadata(
            apply=args.apply
        )

        print("SUBMISSION METADATA PREPARATION")
        print("=" * 65)

        print(
            json.dumps(
                summary,
                indent=2,
            )
        )

        print(
            "\nSUBMISSION METADATA: PASSED"
        )

        return 0

    except Exception as exc:

        print(
            f"SUBMISSION METADATA: FAILED\n{exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
