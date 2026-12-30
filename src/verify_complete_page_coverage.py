
"""Verify complete document and page coverage without rerunning extraction.

The original first-page experiment remains frozen and scored separately.
Additional-page predictions are post-evaluation, unscored extensions.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from additional_page_extractor import (
    AdditionalPageExtractor,
    implementation_hash,
    load_page_inventory,
    read_json,
    sha256_file,
    validate_batch,
    verify_extension_freeze,
    verify_original_experiment,
)

ROOT = Path(__file__).resolve().parents[1]

EXTENSION_ROOT = ROOT / "artifacts/page_coverage_extension"

METADATA_PATH = ROOT / "artifacts/image_metadata.json"

FREEZE_PATH = EXTENSION_ROOT / "extension_freeze_v1.json"

OUTPUT_PATH = (
    ROOT
    / "reports/page_coverage_extension"
    / "complete_page_coverage_v1.json"
)

EXPECTED_FREEZE_SHA256 = (
    "93aca95ff45ea7a7a14077de63a2b8945"
    "66a69c4efe96eab38e01e838019812a"
)

EXPECTED = {
    "development": {
        "documents": 200,
        "pages": 310,
        "additional_pages": 110,
        "multipage_documents": 41,
        "run_id": "additional_dev_v1",
    },
    "test": {
        "documents": 150,
        "pages": 231,
        "additional_pages": 81,
        "multipage_documents": 33,
        "run_id": "additional_test_v1",
    },
}

METHODS = ("baseline", "improved")

ORIGINAL_PREDICTIONS = {
    "development": {
        "baseline": (
            "artifacts/predictions/baseline/development/"
            "baseline_dev_v1/predictions.json"
        ),
        "improved": (
            "artifacts/predictions/improved/development/"
            "field_policy_integrated_dev_v1/predictions.json"
        ),
    },
    "test": {
        "baseline": (
            "artifacts/predictions/held_out/"
            "held_out_inference_v1/baseline/predictions.json"
        ),
        "improved": (
            "artifacts/predictions/held_out/"
            "held_out_inference_v1/improved/predictions.json"
        ),
    },
}

EXPECTED_FIELD_COUNTS = {
    "development": {
        "baseline": (436, 141),
        "improved": (578, 172),
    },
    "test": {
        "baseline": (336, 92),
        "improved": (470, 142),
    },
}


def require(condition: bool, message: str) -> None:
    """Fail explicitly when a verification condition is violated."""
    if not condition:
        raise RuntimeError(message)


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def register_fingerprint(
    path: Path,
    fingerprints: dict[str, str],
) -> None:
    require(path.is_file(), f"Missing input: {path}")

    key = relative_path(path)
    digest = sha256_file(path)

    if key in fingerprints:
        require(
            fingerprints[key] == digest,
            f"Input changed during verification: {key}",
        )

    fingerprints[key] = digest


def verify_fingerprints(
    fingerprints: dict[str, str],
) -> None:
    for filename, expected_hash in fingerprints.items():
        path = ROOT / filename

        require(
            path.is_file(),
            f"Protected input missing: {filename}",
        )

        require(
            sha256_file(path) == expected_hash,
            f"Protected input changed: {filename}",
        )


def load_metadata() -> dict[str, dict]:
    records = read_json(METADATA_PATH)

    require(
        isinstance(records, list),
        "Image metadata must be a list",
    )

    metadata = {
        record["document_id"]: record
        for record in records
    }

    require(
        len(records) == len(metadata) == 350,
        "Expected 350 unique metadata records",
    )

    for document_id, record in metadata.items():
        pages = record["pages"]

        require(
            len(pages) == record["page_count"],
            f"Metadata page count mismatch: {document_id}",
        )

        numbers = [
            page["page_number"]
            for page in pages
        ]

        require(
            numbers == list(
                range(1, record["page_count"] + 1)
            ),
            f"Invalid page numbering: {document_id}",
        )

    return metadata


def verify_extension_outputs(
    split: str,
    inventory: list[dict],
    fingerprints: dict[str, str],
) -> tuple[Path, dict]:
    config = EXPECTED[split]

    directory = (
        EXTENSION_ROOT
        / split
        / config["run_id"]
    )

    summary_path = directory / "summary.json"

    register_fingerprint(
        summary_path,
        fingerprints,
    )

    summary = read_json(summary_path)

    require(
        summary["dataset_split"] == split,
        f"Incorrect summary split: {split}",
    )

    require(
        summary["run_id"] == config["run_id"],
        f"Incorrect run ID: {split}",
    )

    require(
        summary["inventory"] == inventory,
        f"Inventory mismatch: {split}",
    )

    require(
        summary["implementation_sha256"]
        == implementation_hash(),
        f"Implementation mismatch: {split}",
    )

    expected_flags = {
        "complete_page_record_coverage": True,
        "original_experiment_unchanged": True,
        "original_annotations_accessed": False,
        "prediction_tuning_performed": False,
        "post_evaluation_extension": True,
        "scored": False,
    }

    for key, expected_value in expected_flags.items():
        require(
            summary.get(key) is expected_value,
            f"Invalid summary flag: {split}/{key}",
        )

    output_hashes = summary["output_sha256"]

    require(
        len(output_hashes)
        == config["additional_pages"] + 2,
        f"Unexpected output count: {split}",
    )

    actual_files = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*.json")
        if path != summary_path
    }

    require(
        actual_files == set(output_hashes),
        f"Output inventory mismatch: {split}",
    )

    for filename, expected_hash in output_hashes.items():
        path = directory / filename

        require(
            path.resolve().is_relative_to(
                directory.resolve()
            ),
            f"Invalid output path: {filename}",
        )

        register_fingerprint(
            path,
            fingerprints,
        )

        require(
            sha256_file(path) == expected_hash,
            f"Output fingerprint mismatch: {filename}",
        )

    diagnostics = list(
        (directory / "diagnostics").rglob("*.json")
    )

    require(
        len(diagnostics)
        == config["additional_pages"],
        f"Diagnostic count mismatch: {split}",
    )

    return directory, summary


def verify_method(
    split: str,
    method: str,
    document_ids: set[str],
    metadata: dict[str, dict],
    inventory: list[dict],
    directory: Path,
    extension_summary: dict,
    fingerprints: dict[str, str],
) -> dict:

    original_path = (
        ROOT
        / ORIGINAL_PREDICTIONS[split][method]
    )

    register_fingerprint(
        original_path,
        fingerprints,
    )

    original = read_json(original_path)

    require(
        isinstance(original, list),
        f"Invalid original predictions: {split}/{method}",
    )

    original_ids = [
        record["document_id"]
        for record in original
    ]

    require(
        len(original_ids) == len(document_ids)
        and set(original_ids) == document_ids,
        f"Original document coverage mismatch: {split}/{method}",
    )

    expected_pages = {
        (document_id, page["page_number"])
        for document_id in document_ids
        for page in metadata[document_id]["pages"]
    }

    original_pages = set()
    original_fields = []
    page_statuses = Counter()
    pages_with_fields = set()

    for record in original:
        document_id = record["document_id"]

        require(
            record["dataset_split"] == split,
            f"Original split mismatch: {document_id}",
        )

        require(
            record["method"] == method,
            f"Original method mismatch: {document_id}",
        )

        require(
            record["status"] == "success",
            f"Unexpected original status: {document_id}",
        )

        require(
            record["pages_processed"] == [1],
            f"Unexpected original page coverage: {document_id}",
        )

        identity = (document_id, 1)

        original_pages.add(identity)
        page_statuses[record["status"]] += 1

        if record["fields"]:
            pages_with_fields.add(identity)

        for field in record["fields"]:
            require(
                field["page_number"] == 1,
                f"Original field page mismatch: {document_id}",
            )

            original_fields.append(field)

    additional_path = (
        directory / f"{method}_pages.json"
    )

    register_fingerprint(
        additional_path,
        fingerprints,
    )

    additional = read_json(additional_path)

    validate_batch(
        additional,
        inventory,
        method,
    )

    additional_pages = set()
    additional_fields = []

    for record in additional:
        identity = (
            record["document_id"],
            record["page_number"],
        )

        require(
            record["document_id"] in document_ids,
            f"Additional document outside split: {identity}",
        )

        require(
            identity not in additional_pages,
            f"Duplicate additional page: {identity}",
        )

        require(
            record["status"] == "success",
            f"Unexpected additional status: {identity}",
        )

        require(
            record["scored"] is False
            and record["post_evaluation_extension"] is True,
            f"Invalid extension provenance: {identity}",
        )

        additional_pages.add(identity)
        page_statuses[record["status"]] += 1

        if record["fields"]:
            pages_with_fields.add(identity)

        additional_fields.extend(
            record["fields"]
        )

    require(
        original_pages.isdisjoint(additional_pages),
        f"Original and extension pages overlap: {split}/{method}",
    )

    covered_pages = (
        original_pages | additional_pages
    )

    require(
        covered_pages == expected_pages,
        f"Complete page coverage mismatch: {split}/{method}",
    )

    expected_original, expected_additional = (
        EXPECTED_FIELD_COUNTS[split][method]
    )

    require(
        len(original_fields) == expected_original,
        f"Original field count mismatch: {split}/{method}",
    )

    require(
        len(additional_fields) == expected_additional,
        f"Additional field count mismatch: {split}/{method}",
    )

    require(
        extension_summary["methods"][method]["field_count"]
        == len(additional_fields),
        f"Extension summary field mismatch: {split}/{method}",
    )

    fields = original_fields + additional_fields

    result = {
        "documents": len(document_ids),
        "expected_pages": len(expected_pages),
        "covered_pages": len(covered_pages),
        "original_pages": len(original_pages),
        "additional_pages": len(additional_pages),
        "page_coverage_percent": 100.0,
        "status_counts": dict(page_statuses),
        "pages_with_fields": len(pages_with_fields),
        "pages_without_fields": (
            len(covered_pages) - len(pages_with_fields)
        ),
        "original_field_count": len(original_fields),
        "additional_field_count": len(additional_fields),
        "total_field_count": len(fields),
        "field_counts": dict(
            Counter(
                field["field_name"]
                for field in fields
            )
        ),
        "original_prediction_path": relative_path(
            original_path
        ),
        "additional_prediction_path": relative_path(
            additional_path
        ),
    }

    print(f"\n{split.upper()} / {method.upper()}")
    print("Documents:", result["documents"])
    print("Original pages:", result["original_pages"])
    print("Additional pages:", result["additional_pages"])
    print("Covered pages:", result["covered_pages"])
    print("Successful:", page_statuses["success"])
    print("Partial:", page_statuses["partial"])
    print("Failed:", page_statuses["failed"])
    print("Original fields:", len(original_fields))
    print("Additional fields:", len(additional_fields))
    print("Total fields:", len(fields))
    print("Field distribution:", result["field_counts"])
    print("Page coverage: 100%")

    return result


def run_verification(write_report: bool = False) -> dict:
    print("COMPLETE DATASET PAGE COVERAGE VERIFICATION")
    print("=" * 65)

    require(
        not write_report or not OUTPUT_PATH.exists(),
        f"Report already exists: {OUTPUT_PATH}",
    )

    fingerprints = {}

    register_fingerprint(
        FREEZE_PATH,
        fingerprints,
    )

    require(
        sha256_file(FREEZE_PATH)
        == EXPECTED_FREEZE_SHA256,
        "Extension freeze fingerprint mismatch",
    )

    register_fingerprint(
        METADATA_PATH,
        fingerprints,
    )

    verify_original_experiment()

    extractor = AdditionalPageExtractor()

    verify_extension_freeze(extractor)

    metadata = load_metadata()

    split_ids = {
        "development": set(
            extractor.guard.development_ids
        ),
        "test": set(
            extractor.guard.test_ids
        ),
    }

    require(
        split_ids["development"].isdisjoint(
            split_ids["test"]
        ),
        "Development and test document overlap",
    )

    require(
        split_ids["development"] | split_ids["test"]
        == set(metadata),
        "Metadata and frozen split coverage mismatch",
    )

    split_results = {}

    for split, config in EXPECTED.items():
        document_ids = split_ids[split]

        require(
            len(document_ids) == config["documents"],
            f"Incorrect document count: {split}",
        )

        total_pages = sum(
            metadata[document_id]["page_count"]
            for document_id in document_ids
        )

        require(
            total_pages == config["pages"],
            f"Incorrect total page count: {split}",
        )

        inventory = load_page_inventory(split)

        require(
            len(inventory)
            == config["additional_pages"],
            f"Incorrect additional page count: {split}",
        )

        expected_additional = {
            (document_id, page["page_number"])
            for document_id in document_ids
            for page in metadata[document_id]["pages"]
            if page["page_number"] >= 2
        }

        actual_additional = {
            (page["document_id"], page["page_number"])
            for page in inventory
        }

        require(
            actual_additional == expected_additional,
            f"Additional page identity mismatch: {split}",
        )

        require(
            len({
                page["document_id"]
                for page in inventory
            }) == config["multipage_documents"],
            f"Multipage document count mismatch: {split}",
        )

        directory, summary = verify_extension_outputs(
            split,
            inventory,
            fingerprints,
        )

        split_results[split] = {
            method: verify_method(
                split,
                method,
                document_ids,
                metadata,
                inventory,
                directory,
                summary,
                fingerprints,
            )
            for method in METHODS
        }

    combined = {}

    for method in METHODS:
        development = split_results["development"][method]
        test = split_results["test"][method]

        combined[method] = {
            key: development[key] + test[key]
            for key in (
                "documents",
                "expected_pages",
                "covered_pages",
                "original_pages",
                "additional_pages",
                "pages_with_fields",
                "pages_without_fields",
                "original_field_count",
                "additional_field_count",
                "total_field_count",
            )
        }

        combined[method]["status_counts"] = dict(
            Counter(development["status_counts"])
            + Counter(test["status_counts"])
        )

        combined[method]["field_counts"] = dict(
            Counter(development["field_counts"])
            + Counter(test["field_counts"])
        )

        combined[method]["page_coverage_percent"] = 100.0

        require(
            combined[method]["documents"] == 350,
            f"Combined document count mismatch: {method}",
        )

        require(
            combined[method]["covered_pages"] == 541,
            f"Combined page count mismatch: {method}",
        )

    require(
        combined["baseline"]["total_field_count"] == 1005,
        "Unexpected combined baseline field count",
    )

    require(
        combined["improved"]["total_field_count"] == 1362,
        "Unexpected combined improved field count",
    )

    verify_fingerprints(fingerprints)

    verify_extension_freeze(extractor)

    verify_original_experiment()

    report = {
        "report_id": "complete_page_coverage_v1",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "verification_passed": True,
        "document_count": 350,
        "unique_page_count": 541,
        "original_first_page_count": 350,
        "additional_page_count": 191,
        "development_page_count": 310,
        "test_page_count": 231,
        "total_method_page_records": 1082,
        "complete_page_coverage": True,
        "all_page_records_successful": True,
        "split_results": split_results,
        "combined_results": combined,
        "original_experiment_unchanged": True,
        "original_scoring_scope": "first_page_only",
        "additional_pages_scored": False,
        "post_evaluation_extension": True,
        "original_annotations_accessed": False,
        "ocr_executed": False,
        "prediction_tuning_performed": False,
        "extension_freeze_sha256": EXPECTED_FREEZE_SHA256,
        "input_sha256": fingerprints,
        "limitations": [
            "Original accuracy metrics cover first pages only.",
            "Additional pages were processed after original evaluation.",
            "Additional-page predictions remain unscored.",
            "Field proposal counts are not accuracy measurements.",
            "Complete coverage does not establish extraction correctness.",
            "The extension cannot retroactively satisfy the original "
            "all-page freeze-before-test requirement.",
        ],
    }

    if write_report:
        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_PATH.open(
            "x",
            encoding="utf-8",
        ) as handle:
            json.dump(
                report,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")

    print("\nFINAL COMBINED RESULTS")
    print("=" * 65)
    print("Documents: 350")
    print("Unique pages: 541")
    print("Development pages: 310")
    print("Test pages: 231")
    print("Original first pages: 350")
    print("Additional pages: 191")
    print("Baseline page records: 541")
    print("Improved page records: 541")
    print("Total method-page records: 1082")
    print("Baseline field proposals: 1005")
    print("Improved field proposals: 1362")
    print("Successful method-page records: 1082")
    print("Verified input fingerprints:", len(fingerprints))
    print("Original experiment unchanged: True")
    print("Additional pages scored: False")
    print("OCR executed: False")
    print("Ground-truth annotations accessed: False")
    print("Prediction tuning performed: False")

    if write_report:
        print("Report:", OUTPUT_PATH)
        print("Report SHA256:", sha256_file(OUTPUT_PATH))
    else:
        print("Report written: False")

    print("\nCOMPLETE PAGE COVERAGE VERIFICATION: PASSED")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--write-report",
        action="store_true",
        help="Save the verified coverage report without overwriting.",
    )

    args = parser.parse_args()

    run_verification(
        write_report=args.write_report
    )


if __name__ == "__main__":
    main()
