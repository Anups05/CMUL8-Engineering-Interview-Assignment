
"""
Post-evaluation additional-page extraction extension.

Reuses frozen OCR and extraction algorithms without modifying
the original first-page experiment.

Additional-page results are not part of the original held-out
evaluation and must not be reported as scored predictions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from baseline_extractor import BaselineExtractor

from improved_extractor import (
    ImprovedConfig,
    ImprovedExtractor,
)

from ocr_engine import OCREngine

from held_out_ocr import (
    configuration_for_source,
    prepare_ocr_input,
)

from held_out_guard import HeldOutGuard


ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

OUTPUT_ROOT = (
    ROOT / "artifacts" / "page_coverage_extension"
)

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"

METADATA_PATH = ROOT / "artifacts" / "image_metadata.json"

EXTENSION_FREEZE = OUTPUT_ROOT / "extension_freeze_v1.json"

EXPECTED_COUNTS = {
    "development": {
        "documents": 200,
        "pages": 310,
        "additional_pages": 110,
    },
    "test": {
        "documents": 150,
        "pages": 231,
        "additional_pages": 81,
    },
}

FIELDS = {
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
}

SOURCES = (
    "control",
    "sparse_text",
)

PROTECTED_HASHES = {
    "artifacts/freezes/final_pipeline_v1.json":
        "5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f",

    "artifacts/dataset_split.json":
        "3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879",

    "artifacts/image_metadata.json":
        "658b30a92b6ddc3cf2da84442a49f412bfd383ab2173f4f6272b2a14e13f32e9",

    "artifacts/predictions/held_out/held_out_inference_v1/baseline/predictions.json":
        "15f35752ef9a84576c12d59ef0b70e69385be934331238bfdcfd568f9892ba1f",

    "artifacts/predictions/held_out/held_out_inference_v1/improved/predictions.json":
        "5f2b42c1c62a11930defee808b809f361108a5ba2d6223ca77b75700fff3f019",

    "reports/evaluation/test/held_out_evaluation_v1/evaluation_manifest.json":
        "50308115cf7968a46b08071ee2edb201ac5d00532a6c6eade1196ecf3dddcdca",

    "pyproject.toml":
        "cf8452fa6be3ce763d31c60a25f70e0794fffee22ab355527e90ba661d1a7468",

    "uv.lock":
        "a64f8d9ddd7d695a738e5f4a9adb0404b2a88555a455f9d31bd80d26e73734bb",
}


class ExtensionIntegrityError(RuntimeError):
    """Raised when an integrity requirement fails."""


def require(condition, message):

    if not condition:
        raise ExtensionIntegrityError(message)


def timestamp():

    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8",
    ) as stream:

        json.dump(
            payload,
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        stream.write("\n")


def relative_path(path):

    return (
        Path(path)
        .resolve()
        .relative_to(ROOT)
        .as_posix()
    )


def project_file(filename):

    path = (ROOT / filename).resolve()

    require(
        path.is_relative_to(ROOT),
        f"Path escapes project root: {filename}",
    )

    require(
        path.is_file(),
        f"Required file missing: {filename}",
    )

    return path


def verify_hashes(fingerprints):

    for filename, expected in fingerprints.items():

        actual = sha256_file(
            project_file(filename)
        )

        require(
            actual == expected,
            f"Fingerprint mismatch: {filename}",
        )


def verify_original_experiment():

    verify_hashes(PROTECTED_HASHES)

    guard = HeldOutGuard()

    freeze = guard.verify_final_freeze()

    return guard, freeze


def validate_run_id(run_id):

    require(
        isinstance(run_id, str)
        and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        "Invalid run identifier.",
    )


def load_page_inventory(dataset_split):

    require(
        dataset_split in EXPECTED_COUNTS,
        "Unsupported dataset split.",
    )

    split = read_json(SPLIT_PATH)

    development = split["development"]
    test = split["test"]

    require(
        len(development) == len(set(development)) == 200,
        "Invalid development partition.",
    )

    require(
        len(test) == len(set(test)) == 150,
        "Invalid test partition.",
    )

    require(
        not set(development).intersection(test),
        "Dataset partitions overlap.",
    )

    metadata = read_json(METADATA_PATH)

    require(
        isinstance(metadata, list)
        and len(metadata) == 350,
        "Invalid image metadata inventory.",
    )

    documents = {
        item["document_id"]: item
        for item in metadata
    }

    require(
        len(documents) == 350,
        "Duplicate metadata document IDs.",
    )

    require(
        set(documents) == set(development) | set(test),
        "Metadata coverage mismatch.",
    )

    selected_ids = sorted(split[dataset_split])

    expected = EXPECTED_COUNTS[dataset_split]

    require(
        len(selected_ids) == expected["documents"],
        "Unexpected document count.",
    )

    inventory = []
    total_pages = 0

    for document_id in selected_ids:

        document = documents[document_id]

        pdf = project_file(document["pdf_path"])

        require(
            sha256_file(pdf) == document["sha256"],
            f"PDF fingerprint mismatch: {document_id}",
        )

        pages = document["pages"]

        page_count = document["page_count"]

        require(
            type(page_count) is int
            and page_count >= 1,
            f"Invalid page count: {document_id}",
        )

        require(
            len(pages) == page_count,
            f"Page metadata count mismatch: {document_id}",
        )

        require(
            sorted(
                page["page_number"]
                for page in pages
            ) == list(range(1, page_count + 1)),
            f"Page numbering mismatch: {document_id}",
        )

        total_pages += page_count

        for page in pages:

            page_number = page["page_number"]

            if page_number == 1:
                continue

            expected_image = (
                f"data/images/{document_id}/"
                f"page_{page_number:03d}.png"
            )

            image_path = project_file(
                page["image_path"]
            )

            require(
                relative_path(image_path) == expected_image,
                "Unexpected page image path.",
            )

            width = page["image_width"]
            height = page["image_height"]

            with Image.open(image_path) as image:

                require(
                    image.size == (width, height),
                    f"Image dimensions mismatch: {image_path}",
                )

            inventory.append({
                "document_id": document_id,
                "dataset_split": dataset_split,
                "page_number": page_number,
                "image_path": expected_image,
                "image_width": width,
                "image_height": height,
                "image_sha256": sha256_file(image_path),
                "pdf_sha256": document["sha256"],
            })

    require(
        total_pages == expected["pages"],
        "Total page count mismatch.",
    )

    require(
        len(inventory) == expected["additional_pages"],
        "Additional page count mismatch.",
    )

    identities = {
        (
            page["document_id"],
            page["page_number"],
        )
        for page in inventory
    }

    require(
        len(identities) == len(inventory),
        "Duplicate additional-page identities.",
    )

    return sorted(
        inventory,
        key=lambda page: (
            page["document_id"],
            page["page_number"],
        ),
    )


def restore_page_fields(fields, page):

    """Restore actual PDF page numbers and validate boxes."""

    restored = copy.deepcopy(fields)

    width = page["image_width"]
    height = page["image_height"]

    for field in restored:

        require(
            field["field_name"] in FIELDS,
            "Unexpected extracted field.",
        )

        require(
            field["page_number"] == 1,
            "Expected a page-local field.",
        )

        require(
            isinstance(field["raw_text"], str)
            and bool(field["raw_text"].strip()),
            "Invalid extracted raw text.",
        )

        normalized = field["normalized_text"]

        require(
            normalized is None
            or isinstance(normalized, str),
            "Invalid normalized value.",
        )

        box = field["bbox"]

        coordinates = [
            box["xmin"],
            box["ymin"],
            box["xmax"],
            box["ymax"],
        ]

        require(
            all(
                type(value) in (int, float)
                and math.isfinite(value)
                for value in coordinates
            ),
            "Non-finite bounding box.",
        )

        x1, y1, x2, y2 = coordinates

        require(
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height,
            "Bounding box outside actual page.",
        )

        confidence = field["confidence"]

        require(
            confidence is None
            or (
                type(confidence) in (int, float)
                and math.isfinite(confidence)
                and 0 <= confidence <= 1
            ),
            "Invalid prediction confidence.",
        )

        field["page_number"] = page["page_number"]

    return restored


class AdditionalPageExtractor:

    def __init__(self):

        self.guard, self.freeze = (
            verify_original_experiment()
        )

        self.ocr = OCREngine()

        self.baseline = BaselineExtractor()

        self.improved = ImprovedExtractor(
            config=ImprovedConfig(
                alternative_sources=("sparse_text",),
                enable_bbox_refinement=True,
                require_baseline_cache=True,
                field_policy=True,
            )
        )

        require(
            canonical_json(
                self.improved.configuration()
            )
            == canonical_json(
                self.freeze["configuration"]
            ),
            "Improved configuration differs from freeze.",
        )

    def configuration(self):

        return {
            "extension_version": VERSION,
            "original_configuration":
                self.improved.configuration(),
            "ocr_configurations": {
                source: configuration_for_source(source)
                for source in SOURCES
            },
            "ocr_environment": self.ocr.environment,
            "page_local_representation": True,
            "actual_page_numbers_restored": True,
            "original_scoring_scope": "first_page_only",
            "post_evaluation_extension": True,
        }

    def authorize_page(self, page):

        split = page["dataset_split"]

        if split == "test":
            verify_extension_freeze(self)

        require(
            split in EXPECTED_COUNTS,
            "Invalid page partition.",
        )

        ids = (
            self.guard.development_ids
            if split == "development"
            else self.guard.test_ids
        )

        require(
            page["document_id"] in ids,
            "Document is outside requested partition.",
        )

        require(
            type(page["page_number"]) is int
            and page["page_number"] >= 2,
            "Only additional pages are permitted.",
        )

        path = project_file(page["image_path"])

        require(
            sha256_file(path) == page["image_sha256"],
            "Page image fingerprint changed.",
        )

        return path

    def recognize_page(self, image, page, source):

        require(
            source in SOURCES,
            "Unsupported OCR source.",
        )

        original_configuration = copy.deepcopy(
            self.ocr.configuration
        )

        try:

            self.ocr.configuration = (
                configuration_for_source(source)
            )

            input_bytes = prepare_ocr_input(
                image,
                source,
            )

            # This page-local representation is required
            # by the frozen extraction algorithms.
            # Actual page identity is stored separately.

            result = self.ocr.run_tesseract(
                input_bytes,
                page["document_id"],
                1,
                page["image_width"],
                page["image_height"],
            )

        finally:

            self.ocr.configuration = (
                original_configuration
            )

        require(
            result["document_id"] == page["document_id"],
            "OCR document identity mismatch.",
        )

        require(
            result["page_number"] == 1,
            "OCR page-local identity mismatch.",
        )

        require(
            result["image_width"] == page["image_width"]
            and result["image_height"] == page["image_height"],
            "OCR dimensions mismatch.",
        )

        require(
            result["ocr_completed"] is True,
            "OCR execution did not complete.",
        )

        return result

    def extract_local_fields(self, results, page):

        require(
            "control" in results,
            "Control OCR is required.",
        )

        baseline = self.baseline.predict(
            results["control"]
        )

        # The original improved extractor checks
        # development membership before its pure
        # extraction stage. Authorize the actual
        # partition first, then use a temporary
        # membership context for this single page.

        original_ids = self.improved.development_ids

        try:

            self.improved.development_ids = {
                page["document_id"]
            }

            improved = (
                self.improved.extract_field_policy(
                    results
                )
            )

        finally:

            self.improved.development_ids = original_ids

        return {
            "baseline": restore_page_fields(
                baseline["fields"],
                page,
            ),
            "improved": restore_page_fields(
                improved["fields"],
                page,
            ),
        }

    def process_page(self, page):

        path = self.authorize_page(page)

        started = time.perf_counter()

        results = {}
        errors = []

        with Image.open(path) as original:

            image = original.convert("RGB")

            try:

                require(
                    image.size == (
                        page["image_width"],
                        page["image_height"],
                    ),
                    "Actual image dimensions changed.",
                )

                for source in SOURCES:

                    try:

                        results[source] = (
                            self.recognize_page(
                                image,
                                page,
                                source,
                            )
                        )

                    except ExtensionIntegrityError:
                        raise

                    except Exception as exc:

                        errors.append({
                            "stage": "ocr",
                            "source": source,
                            "error_type":
                                type(exc).__name__,
                            "message": str(exc),
                        })

            finally:

                image.close()

        for source, result in results.items():

            if result["status"] != "completed":

                errors.append({
                    "stage": "ocr",
                    "source": source,
                    "message": result["status"],
                })

        fields = {
            "baseline": [],
            "improved": [],
        }

        method_errors = {
            "baseline": [
                error for error in errors
                if error.get("source") == "control"
            ],
            "improved": list(errors),
        }

        completed_methods = set()

        if "control" in results:

            try:

                baseline = self.baseline.predict(
                    results["control"]
                )

                fields["baseline"] = (
                    restore_page_fields(
                        baseline["fields"],
                        page,
                    )
                )

                completed_methods.add("baseline")

            except ExtensionIntegrityError:
                raise

            except Exception as exc:

                method_errors["baseline"].append({
                    "stage": "extraction",
                    "message": str(exc),
                    "error_type": type(exc).__name__,
                })

            original_ids = (
                self.improved.development_ids
            )

            try:

                self.improved.development_ids = {
                    page["document_id"]
                }

                improved = (
                    self.improved.extract_field_policy(
                        results
                    )
                )

                fields["improved"] = (
                    restore_page_fields(
                        improved["fields"],
                        page,
                    )
                )

                completed_methods.add("improved")

            except ExtensionIntegrityError:
                raise

            except Exception as exc:

                method_errors["improved"].append({
                    "stage": "extraction",
                    "message": str(exc),
                    "error_type": type(exc).__name__,
                })

            finally:

                self.improved.development_ids = (
                    original_ids
                )

        records = {}

        for method in ("baseline", "improved"):

            if method not in completed_methods:
                status = "failed"

            elif method_errors[method]:
                status = "partial"

            else:
                status = "success"

            records[method] = {
                "schema_version": VERSION,
                "document_id": page["document_id"],
                "dataset_split": page["dataset_split"],
                "method": method,
                "page_number": page["page_number"],
                "image_width": page["image_width"],
                "image_height": page["image_height"],
                "image_sha256": page["image_sha256"],
                "status": status,
                "fields": fields[method],
                "errors": method_errors[method],
                "post_evaluation_extension": True,
                "scored": False,
            }

        require(
            sha256_file(path) == page["image_sha256"],
            "Page image changed during extraction.",
        )

        return {
            "page": page,
            "records": records,
            "ocr": results,
            "ocr_representation": (
                "page-local; actual identity in page metadata"
            ),
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }


def implementation_hash():

    return sha256_file(
        Path(__file__).resolve()
    )


def verify_extension_freeze(extractor):

    require(
        EXTENSION_FREEZE.is_file(),
        "Extension freeze required before test processing.",
    )

    freeze = read_json(EXTENSION_FREEZE)

    require(
        freeze["implementation_sha256"]
        == implementation_hash(),
        "Extension implementation changed after freeze.",
    )

    require(
        freeze["protected_hashes"] == PROTECTED_HASHES,
        "Protected fingerprint inventory changed.",
    )

    require(
        canonical_json(freeze["configuration"])
        == canonical_json(extractor.configuration()),
        "Extension configuration changed after freeze.",
    )

    require(
        freeze["post_evaluation_extension"] is True,
        "Missing retrospective extension disclosure.",
    )

    verify_hashes(
        freeze["development_output_hashes"]
    )

    return freeze


def validate_batch(records, inventory, method):

    expected = {
        (
            page["document_id"],
            page["page_number"],
        )
        for page in inventory
    }

    actual = {
        (
            record["document_id"],
            record["page_number"],
        )
        for record in records
    }

    require(
        len(records) == len(expected)
        and actual == expected,
        "Incomplete or duplicate page records.",
    )

    inventory_by_identity = {
        (page["document_id"], page["page_number"]): page
        for page in inventory
    }

    require(len(inventory_by_identity) == len(inventory),
            "Duplicate inventory identities.")

    for record in records:
        page = inventory_by_identity[(record["document_id"], record["page_number"])]
        for key in ("dataset_split", "image_width", "image_height", "image_sha256"):
            require(record[key] == page[key], f"Page metadata mismatch: {key}")
        require(record["post_evaluation_extension"] is True,
                "Missing extension provenance.")
        if record["status"] == "partial":
            require(bool(record["errors"]), "Partial record requires errors.")
        local_fields = copy.deepcopy(record["fields"])
        for field in local_fields:
            require(field["page_number"] == page["page_number"],
                    "Incorrect actual page number.")
            field["page_number"] = 1
        restore_page_fields(local_fields, page)

        require(
            record["method"] == method,
            "Method identity mismatch.",
        )

        require(
            record["status"] in {
                "success",
                "partial",
                "failed",
            },
            "Invalid page status.",
        )

        require(
            record["scored"] is False,
            "Extension records must remain unscored.",
        )

        if record["status"] == "failed":

            require(
                not record["fields"]
                and bool(record["errors"]),
                "Invalid failed page record.",
            )

        if record["status"] == "success":

            require(
                not record["errors"],
                "Successful record contains errors.",
            )

        for field in record["fields"]:

            require(
                field["page_number"]
                == record["page_number"],
                "Incorrect restored page number.",
            )


def run_extension(dataset_split, run_id, apply=False):

    validate_run_id(run_id)

    extractor = AdditionalPageExtractor()
    if dataset_split == "test":
        verify_extension_freeze(extractor)

    inventory = load_page_inventory(dataset_split)

    destination = (
        OUTPUT_ROOT
        / dataset_split
        / run_id
    )

    require(
        not destination.exists(),
        "Extension run already exists.",
    )

    if dataset_split == "test":

        verify_extension_freeze(extractor)

    print("ADDITIONAL-PAGE EXTRACTION")
    print("=" * 65)
    print("Dataset split:", dataset_split)
    print("Additional pages:", len(inventory))
    print("Original experiment integrity: PASSED")
    print("Original extraction configuration: VERIFIED")
    print("Post-evaluation extension: True")
    print("Original annotations used: False")

    if not apply:

        print("Execution mode: PREFLIGHT")
        print("OCR executed: False")
        print("PREFLIGHT: PASSED")

        return

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=destination.parent,
        )
    )

    started = time.perf_counter()

    records = {
        "baseline": [],
        "improved": [],
    }

    try:

        for page in tqdm(
            inventory,
            desc=f"Additional {dataset_split} pages",
        ):

            result = extractor.process_page(page)

            for method in records:

                records[method].append(
                    result["records"][method]
                )

            write_json(
                temporary
                / "diagnostics"
                / page["document_id"]
                / f"page_{page['page_number']:03d}.json",
                result,
            )

        statistics = {}

        for method, predictions in records.items():

            validate_batch(
                predictions,
                inventory,
                method,
            )

            write_json(
                temporary / f"{method}_pages.json",
                predictions,
            )

            statistics[method] = {
                "page_records": len(predictions),
                "status_counts": dict(
                    Counter(
                        record["status"]
                        for record in predictions
                    )
                ),
                "field_count": sum(
                    len(record["fields"])
                    for record in predictions
                ),
                "field_counts": dict(
                    Counter(
                        field["field_name"]
                        for record in predictions
                        for field in record["fields"]
                    )
                ),
            }

        verify_original_experiment()

        verify_hashes({
            page["image_path"]: page["image_sha256"]
            for page in inventory
        })

        if dataset_split == "test":

            verify_extension_freeze(extractor)

        output_hashes = {
            path.relative_to(temporary).as_posix():
                sha256_file(path)
            for path in sorted(
                temporary.rglob("*.json")
            )
        }

        summary = {
            "schema_version": VERSION,
            "run_id": run_id,
            "created_at_utc": timestamp(),
            "dataset_split": dataset_split,
            "additional_page_count": len(inventory),
            "document_count": len({
                page["document_id"]
                for page in inventory
            }),
            "inventory": inventory,
            "methods": statistics,
            "configuration": extractor.configuration(),
            "implementation_sha256":
                implementation_hash(),
            "protected_hashes": PROTECTED_HASHES,
            "output_sha256": output_hashes,
            "complete_page_record_coverage": True,
            "original_experiment_unchanged": True,
            "original_annotations_accessed": False,
            "prediction_tuning_performed": False,
            "post_evaluation_extension": True,
            "scored": False,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

        write_json(
            temporary / "summary.json",
            summary,
        )

        require(
            not destination.exists(),
            "Destination unexpectedly exists.",
        )

        os.rename(
            temporary,
            destination,
        )

    except BaseException:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

        raise

    print("\nEXTENSION RUN COMPLETE")

    for method, stats in statistics.items():

        print(method, ":", stats)

    print("Output:", destination)
    print("Original experiment unchanged: True")
    print("Scored: False")


def freeze_extension(development_run_id):

    validate_run_id(development_run_id)

    require(
        not EXTENSION_FREEZE.exists(),
        "Extension freeze already exists.",
    )

    extractor = AdditionalPageExtractor()

    directory = (
        OUTPUT_ROOT
        / "development"
        / development_run_id
    )

    summary_path = directory / "summary.json"

    summary = read_json(summary_path)

    require(
        summary["dataset_split"] == "development"
        and summary["additional_page_count"] == 110
        and summary["complete_page_record_coverage"]
        is True,
        "Invalid development extension summary.",
    )

    require(
        summary["implementation_sha256"]
        == implementation_hash(),
        "Implementation changed since development run.",
    )

    require(
        canonical_json(summary["configuration"])
        == canonical_json(extractor.configuration()),
        "Development configuration mismatch.",
    )

    inventory = load_page_inventory("development")

    require(
        summary["inventory"] == inventory,
        "Development page inventory changed.",
    )

    for method in ("baseline", "improved"):

        records = read_json(
            directory / f"{method}_pages.json"
        )

        validate_batch(
            records,
            inventory,
            method,
        )

    fingerprints = {
        relative_path(directory / filename): digest
        for filename, digest
        in summary["output_sha256"].items()
    }

    fingerprints[relative_path(summary_path)] = (
        sha256_file(summary_path)
    )

    verify_hashes(fingerprints)

    freeze = {
        "freeze_id": "extension_freeze_v1",
        "created_at_utc": timestamp(),
        "development_run_id": development_run_id,
        "implementation_sha256": implementation_hash(),
        "configuration": extractor.configuration(),
        "protected_hashes": PROTECTED_HASHES,
        "development_output_hashes": fingerprints,
        "post_evaluation_extension": True,
        "original_test_evaluation_already_completed": True,
        "original_experiment_unchanged": True,
        "additional_test_pages_processed": False,
        "scored": False,
    }

    write_json(
        EXTENSION_FREEZE,
        freeze,
    )

    verify_extension_freeze(extractor)

    print("EXTENSION FREEZE: CREATED")
    print("Path:", EXTENSION_FREEZE)
    print("SHA256:", sha256_file(EXTENSION_FREEZE))


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run = commands.add_parser("run")

    run.add_argument(
        "--split",
        choices=("development", "test"),
        required=True,
    )

    run.add_argument(
        "--run-id",
        required=True,
    )

    run.add_argument(
        "--apply",
        action="store_true",
    )

    freeze = commands.add_parser("freeze")

    freeze.add_argument(
        "--development-run-id",
        required=True,
    )

    args = parser.parse_args()

    if args.command == "run":

        run_extension(
            args.split,
            args.run_id,
            apply=args.apply,
        )

    elif args.command == "freeze":

        freeze_extension(
            args.development_run_id
        )


if __name__ == "__main__":
    main()
