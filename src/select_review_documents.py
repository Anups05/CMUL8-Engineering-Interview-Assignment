
"""Select a reproducible development-only sample for human review."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts/dataset_split.json"

PREDICTION_ROOT = (
    ROOT
    / "artifacts/predictions/improved/development"
    / "field_policy_integrated_dev_v1"
)

PREDICTION_PATH = PREDICTION_ROOT / "predictions.json"
DIAGNOSTICS_PATH = PREDICTION_ROOT / "diagnostics"

IMAGE_ROOT = ROOT / "data/images"

LABEL_STUDIO_ROOT = ROOT / "artifacts/label_studio"
IMPORT_ROOT = LABEL_STUDIO_ROOT / "imports"
REVIEW_IMAGE_ROOT = LABEL_STUDIO_ROOT / "images"

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_PREDICTION_HASH = (
    "bb591b384a6b78dddea74f77f92442e2d"
    "76252a2f476acbcbfb560bedf42080f"
)

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

EXPECTED_FIELD_COUNTS = {
    "invoice_date": 151,
    "invoice_number": 195,
    "total_amount": 86,
    "amount_due": 44,
    "purchase_order": 102,
}

SEED = 42
DOCUMENTS_PER_CATEGORY = 4
SAMPLE_SIZE = 20

CATEGORIES = (
    "low_confidence",
    "sparse_predictions",
    "purchase_order",
    "ambiguous_candidates",
    "random_development",
)


def require(condition: bool, message: str) -> None:
    """Raise a clear validation error."""

    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    """Calculate a file fingerprint."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path):
    """Load a JSON artifact."""

    require(path.is_file(), f"Missing file: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def valid_identifier(value: str) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None
    )


def load_development_split() -> set[str]:
    """Verify the frozen split and return development IDs."""

    require(
        sha256_file(SPLIT_PATH) == EXPECTED_SPLIT_HASH,
        "Frozen dataset split fingerprint changed",
    )

    split = load_json(SPLIT_PATH)

    development = split["development"]
    test = split["test"]

    require(isinstance(development, list), "Invalid development split")
    require(isinstance(test, list), "Invalid test split")

    require(len(development) == 200, "Expected 200 development IDs")
    require(len(test) == 150, "Expected 150 held-out IDs")

    require(
        all(valid_identifier(doc_id) for doc_id in development + test),
        "Invalid document identifier",
    )

    development_ids = set(development)
    test_ids = set(test)

    require(len(development_ids) == 200, "Duplicate development IDs")
    require(len(test_ids) == 150, "Duplicate held-out IDs")

    require(
        development_ids.isdisjoint(test_ids),
        "Development/test split overlap detected",
    )

    return development_ids


def load_predictions(
    development_ids: set[str],
) -> dict[str, dict]:
    """Load and verify the frozen automated predictions."""

    require(
        sha256_file(PREDICTION_PATH) == EXPECTED_PREDICTION_HASH,
        "Frozen automated prediction fingerprint changed",
    )

    predictions = load_json(PREDICTION_PATH)

    require(isinstance(predictions, list), "Expected prediction list")
    require(len(predictions) == 200, "Expected 200 predictions")

    indexed = {}
    field_counts = Counter()

    for prediction in predictions:
        document_id = prediction["document_id"]

        require(
            document_id in development_ids,
            f"Non-development prediction: {document_id}",
        )

        require(
            document_id not in indexed,
            f"Duplicate prediction: {document_id}",
        )

        require(
            prediction["dataset_split"] == "development",
            f"Invalid prediction split: {document_id}",
        )

        require(
            prediction["method"] == "improved",
            f"Invalid prediction method: {document_id}",
        )

        require(
            prediction["status"] == "success",
            f"Unexpected prediction status: {document_id}",
        )

        require(
            prediction["pages_processed"] == [1],
            f"Unexpected page coverage: {document_id}",
        )

        for field in prediction["fields"]:
            field_name = field["field_name"]

            require(
                field_name in FIELDS,
                f"Unknown field: {field_name}",
            )

            confidence = field["confidence"]

            require(
                isinstance(confidence, (int, float))
                and not isinstance(confidence, bool)
                and math.isfinite(confidence)
                and 0 <= confidence <= 1,
                f"Invalid confidence: {document_id}",
            )

            require(
                field["page_number"] == 1,
                f"Unexpected field page: {document_id}",
            )

            field_counts[field_name] += 1

        indexed[document_id] = prediction

    require(
        set(indexed) == development_ids,
        "Incomplete development prediction coverage",
    )

    require(
        dict(field_counts) == EXPECTED_FIELD_COUNTS,
        "Unexpected prediction field distribution",
    )

    return indexed


def load_diagnostics(
    development_ids: set[str],
) -> tuple[dict[str, dict], dict[str, str]]:
    """Load development diagnostics and record fingerprints."""

    files = sorted(DIAGNOSTICS_PATH.glob("*.json"))

    require(len(files) == 200, "Expected 200 diagnostic files")

    indexed = {}
    fingerprints = {}

    for path in files:
        diagnostic = load_json(path)
        document_id = diagnostic["document_id"]

        require(
            document_id in development_ids,
            f"Non-development diagnostic: {document_id}",
        )

        require(
            document_id not in indexed,
            f"Duplicate diagnostic: {document_id}",
        )

        require(
            diagnostic["dataset_split"] == "development",
            f"Invalid diagnostic split: {document_id}",
        )

        require(
            diagnostic["method"] == "improved",
            f"Invalid diagnostic method: {document_id}",
        )

        require(
            diagnostic["status"] == "success",
            f"Invalid diagnostic status: {document_id}",
        )

        require(
            diagnostic["ground_truth_used"] is False,
            f"Ground truth used: {document_id}",
        )

        require(
            diagnostic["held_out_test_accessed"] is False,
            f"Held-out access detected: {document_id}",
        )

        ambiguous_count = diagnostic["extraction"]["ambiguous_count"]

        require(
            isinstance(ambiguous_count, int)
            and not isinstance(ambiguous_count, bool)
            and ambiguous_count >= 0,
            f"Invalid ambiguity count: {document_id}",
        )

        indexed[document_id] = diagnostic
        fingerprints[relative_path(path)] = sha256_file(path)

    require(
        set(indexed) == development_ids,
        "Incomplete diagnostic coverage",
    )

    return indexed, fingerprints


def build_document_statistics(
    predictions: dict[str, dict],
    diagnostics: dict[str, dict],
) -> dict[str, dict]:
    """Build selection features without reading ground truth."""

    statistics = {}

    for document_id in sorted(predictions):
        fields = predictions[document_id]["fields"]
        diagnostic = diagnostics[document_id]

        require(
            diagnostic["field_count"] == len(fields),
            f"Diagnostic field count mismatch: {document_id}",
        )

        confidences = [
            float(field["confidence"])
            for field in fields
        ]

        field_names = {
            field["field_name"]
            for field in fields
        }

        purchase_orders = [
            field for field in fields
            if field["field_name"] == "purchase_order"
        ]

        po_confidences = [
            float(field["confidence"])
            for field in purchase_orders
        ]

        statistics[document_id] = {
            "document_id": document_id,
            "predicted_field_count": len(fields),
            "unique_field_count": len(field_names),
            "predicted_field_names": sorted(field_names),
            "unpredicted_field_names": sorted(
                set(FIELDS) - field_names
            ),
            "mean_confidence": (
                sum(confidences) / len(confidences)
                if confidences else None
            ),
            "minimum_confidence": (
                min(confidences)
                if confidences else None
            ),
            "purchase_order_count": len(purchase_orders),
            "minimum_purchase_order_confidence": (
                min(po_confidences)
                if po_confidences else None
            ),
            "ambiguous_count": (
                diagnostic["extraction"]["ambiguous_count"]
            ),
        }

    return statistics


def select_documents(
    statistics: dict[str, dict],
    seed: int = SEED,
) -> list[dict]:
    """Select five non-overlapping groups deterministically."""

    selected = []
    used = set()

    def add_category(
        category: str,
        candidates: list[dict],
        reason: str,
    ) -> None:

        available = [
            item for item in candidates
            if item["document_id"] not in used
        ]

        require(
            len(available) >= DOCUMENTS_PER_CATEGORY,
            f"Insufficient candidates for category: {category}",
        )

        for item in available[:DOCUMENTS_PER_CATEGORY]:
            document_id = item["document_id"]

            selected.append({
                **item,
                "selection_category": category,
                "selection_reason": reason,
            })

            used.add(document_id)

    rows = list(statistics.values())

    low_confidence = sorted(
        [
            item for item in rows
            if item["mean_confidence"] is not None
        ],
        key=lambda item: (
            item["mean_confidence"],
            item["minimum_confidence"],
            item["document_id"],
        ),
    )

    add_category(
        "low_confidence",
        low_confidence,
        "Low mean OCR confidence among predicted fields",
    )

    sparse = sorted(
        rows,
        key=lambda item: (
            item["unique_field_count"],
            item["predicted_field_count"],
            item["document_id"],
        ),
    )

    add_category(
        "sparse_predictions",
        sparse,
        "Few predicted field types or occurrences",
    )

    purchase_order = sorted(
        [
            item for item in rows
            if item["purchase_order_count"] > 0
        ],
        key=lambda item: (
            -item["purchase_order_count"],
            item["minimum_purchase_order_confidence"],
            item["document_id"],
        ),
    )

    add_category(
        "purchase_order",
        purchase_order,
        "Purchase order predictions requiring human verification",
    )

    ambiguous = sorted(
        [
            item for item in rows
            if item["ambiguous_count"] > 0
        ],
        key=lambda item: (
            -item["ambiguous_count"],
            item["document_id"],
        ),
    )

    add_category(
        "ambiguous_candidates",
        ambiguous,
        "High ambiguity count across extraction branches",
    )

    remaining = sorted(
        [
            item for item in rows
            if item["document_id"] not in used
        ],
        key=lambda item: item["document_id"],
    )

    random.Random(seed).shuffle(remaining)

    add_category(
        "random_development",
        remaining,
        f"Random selection from remaining development IDs; seed={seed}",
    )

    require(len(selected) == SAMPLE_SIZE, "Incorrect sample size")
    require(len(used) == SAMPLE_SIZE, "Duplicate selected documents")

    counts = Counter(
        item["selection_category"]
        for item in selected
    )

    require(
        counts == Counter({
            category: DOCUMENTS_PER_CATEGORY
            for category in CATEGORIES
        }),
        "Incorrect category distribution",
    )

    return selected


def verify_fingerprints(fingerprints: dict[str, str]) -> None:
    """Verify that source artifacts have not changed."""

    for path_string, expected in fingerprints.items():
        path = ROOT / path_string

        require(
            path.is_file(),
            f"Source artifact disappeared: {path_string}",
        )

        require(
            sha256_file(path) == expected,
            f"Source artifact changed: {path_string}",
        )


def prepare_review_sample(run_id: str) -> dict:
    """Select documents and publish private review artifacts."""

    require(valid_identifier(run_id), "Invalid run ID")

    development_ids = load_development_split()
    predictions = load_predictions(development_ids)

    diagnostics, diagnostic_hashes = load_diagnostics(
        development_ids
    )

    statistics = build_document_statistics(
        predictions,
        diagnostics,
    )

    selected = select_documents(statistics)

    require(
        selected == select_documents(statistics),
        "Non-deterministic selection detected",
    )

    IMPORT_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEW_IMAGE_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_path = IMPORT_ROOT / f"{run_id}.json"
    final_image_dir = REVIEW_IMAGE_ROOT / run_id

    require(
        not manifest_path.exists(),
        f"Manifest already exists: {manifest_path}",
    )

    require(
        not final_image_dir.exists(),
        f"Image directory already exists: {final_image_dir}",
    )

    source_hashes = {
        relative_path(SPLIT_PATH): EXPECTED_SPLIT_HASH,
        relative_path(PREDICTION_PATH): EXPECTED_PREDICTION_HASH,
        **diagnostic_hashes,
    }

    records = []

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=REVIEW_IMAGE_ROOT,
        )
    )

    image_dir_published = False
    manifest_created = False

    try:
        for index, item in enumerate(selected, start=1):
            document_id = item["document_id"]

            require(
                document_id in development_ids,
                f"Invalid selected document: {document_id}",
            )

            source_image = (
                IMAGE_ROOT / document_id / "page_001.png"
            )

            require(
                source_image.is_file(),
                f"Missing source image: {document_id}",
            )

            source_hash = sha256_file(source_image)

            source_hashes[
                relative_path(source_image)
            ] = source_hash

            with Image.open(source_image) as image:
                width, height = image.size
                require(
                    image.format == "PNG",
                    f"Unexpected image format: {document_id}",
                )
                image.verify()

            require(
                width > 0 and height > 0,
                f"Invalid image dimensions: {document_id}",
            )

            filename = f"{document_id}.png"
            destination = temp_dir / filename

            shutil.copyfile(source_image, destination)

            require(
                sha256_file(destination) == source_hash,
                f"Copied image fingerprint mismatch: {document_id}",
            )

            with Image.open(destination) as image:
                require(
                    image.size == (width, height),
                    f"Image dimensions changed: {document_id}",
                )

            records.append({
                **item,
                "review_index": index,
                "dataset_split": "development",
                "page_number": 1,
                "image_width": width,
                "image_height": height,
                "source_image": relative_path(source_image),
                "review_image": relative_path(
                    final_image_dir / filename
                ),
                "local_files_path": (
                    f"{run_id}/{filename}"
                ),
                "image_sha256": source_hash,
            })

        require(
            len(list(temp_dir.glob("*.png"))) == SAMPLE_SIZE,
            "Incorrect copied image count",
        )

        verify_fingerprints(source_hashes)

        category_counts = Counter(
            record["selection_category"]
            for record in records
        )

        manifest = {
            "version": "1.0",
            "run_id": run_id,
            "created_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "dataset_split": "development",
            "source_prediction_run": (
                "field_policy_integrated_dev_v1"
            ),
            "source_prediction_sha256": (
                EXPECTED_PREDICTION_HASH
            ),
            "dataset_split_sha256": EXPECTED_SPLIT_HASH,
            "development_document_count": len(development_ids),
            "selected_document_count": len(records),
            "selection_seed": SEED,
            "selection_method": (
                "deterministic_targeted_and_random"
            ),
            "category_counts": dict(category_counts),
            "selected_fields": list(FIELDS),
            "source_artifact_hashes": source_hashes,
            "source_artifacts_unchanged": True,
            "image_dimensions_preserved": True,
            "image_fingerprints_verified": True,
            "ground_truth_annotations_read": False,
            "held_out_test_accessed": False,
            "additional_ocr_calls": 0,
            "human_review_completed": False,
            "selection_validation_passed": True,
            "documents": records,
            "limitations": [
                "Targeted sample is not representative.",
                "Unpredicted fields are not confirmed missing fields.",
                "OCR confidence is not calibrated correctness probability.",
                "Ambiguity counts cover both complete extraction branches.",
                "Human review has not yet been performed.",
            ],
        }

        temp_dir.rename(final_image_dir)
        image_dir_published = True

        with manifest_path.open("x", encoding="utf-8") as handle:
            manifest_created = True

            json.dump(
                manifest,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            handle.write("\n")

    except Exception:
        if manifest_created:
            manifest_path.unlink(missing_ok=True)

        if image_dir_published:
            shutil.rmtree(final_image_dir, ignore_errors=True)

        raise

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select a development-only invoice sample "
            "for Label Studio human review."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Unique review sample identifier",
    )

    args = parser.parse_args()

    manifest = prepare_review_sample(args.run_id)

    print("\nDEVELOPMENT HUMAN REVIEW SAMPLE")
    print("=" * 55)

    print("Run ID:", manifest["run_id"])
    print("Dataset split:", manifest["dataset_split"])
    print(
        "Development documents:",
        manifest["development_document_count"],
    )
    print(
        "Selected documents:",
        manifest["selected_document_count"],
    )
    print("Selection seed:", manifest["selection_seed"])

    print("\nSelection categories:")

    for category in CATEGORIES:
        print(
            f"  {category}: "
            f"{manifest['category_counts'][category]}"
        )

    print("\nSelected documents:")

    for item in manifest["documents"]:
        print(
            f"  {item['review_index']:02d}. "
            f"{item['document_id']} | "
            f"{item['selection_category']} | "
            f"fields={item['predicted_field_count']} | "
            f"ambiguity={item['ambiguous_count']}"
        )

    print(
        "\nSource artifacts verified:",
        len(manifest["source_artifact_hashes"]),
    )

    print(
        "Source artifacts unchanged:",
        manifest["source_artifacts_unchanged"],
    )

    print(
        "Image dimensions preserved:",
        manifest["image_dimensions_preserved"],
    )

    print(
        "Image fingerprints verified:",
        manifest["image_fingerprints_verified"],
    )

    print(
        "Ground truth annotations read:",
        manifest["ground_truth_annotations_read"],
    )

    print(
        "Held-out test accessed:",
        manifest["held_out_test_accessed"],
    )

    print(
        "Additional OCR calls:",
        manifest["additional_ocr_calls"],
    )

    print(
        "Human review completed:",
        manifest["human_review_completed"],
    )

    print(
        "Selection validation passed:",
        manifest["selection_validation_passed"],
    )

    print(
        "\nManifest:",
        IMPORT_ROOT / f"{args.run_id}.json",
    )

    print(
        "Review images:",
        REVIEW_IMAGE_ROOT / args.run_id,
    )


if __name__ == "__main__":
    main()
