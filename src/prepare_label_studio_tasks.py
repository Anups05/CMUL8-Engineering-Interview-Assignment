
"""Convert frozen development predictions into Label Studio tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
import xml.etree.ElementTree as ET

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts/dataset_split.json"

PREDICTION_PATH = (
    ROOT
    / "artifacts/predictions/improved/development"
    / "field_policy_integrated_dev_v1"
    / "predictions.json"
)

IMPORT_ROOT = ROOT / "artifacts/label_studio/imports"

MANIFEST_PATH = IMPORT_ROOT / "review_manifest_v1.json"

IMAGE_ROOT = ROOT / "artifacts/label_studio/images"

CONFIG_PATH = (
    ROOT / "configs/label_studio/invoice_review.xml"
)

GUIDELINES_PATH = (
    ROOT / "configs/label_studio/REVIEW_GUIDELINES.md"
)

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_PREDICTION_HASH = (
    "bb591b384a6b78dddea74f77f92442e2d"
    "76252a2f476acbcbfb560bedf42080f"
)

EXPECTED_CONFIG_HASH = (
    "eac3bd337aac0d982da9010db2d892679"
    "feab4ff4cdc9607ced5f35c2e192f0d"
)

EXPECTED_GUIDELINES_HASH = (
    "7241e60f6b88cf7349e63e72800f060e7"
    "7560a15a963bd5d0f787066265c8781"
)

FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

MODEL_VERSION = "integrated_field_policy_v1"

EXPECTED_DOCUMENT_COUNT = 20
EXPECTED_FIELD_COUNT = 47
EXPECTED_EMPTY_TASK_COUNT = 4

IMAGE_NAME = "invoice_image"
RECTANGLE_NAME = "field_label"
TRANSCRIPTION_NAME = "field_value"


def require(condition: bool, message: str) -> None:
    """Raise a descriptive validation error."""

    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    """Calculate a SHA256 fingerprint."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path):
    """Load a required JSON file."""

    require(path.is_file(), f"Missing file: {path}")

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def relative_path(path: Path) -> str:
    """Return a repository-relative path."""

    return path.relative_to(ROOT).as_posix()


def safe_repository_path(path_string: str) -> Path:
    """Resolve a path without allowing repository escape."""

    path = (ROOT / path_string).resolve()

    require(
        path.is_relative_to(ROOT.resolve()),
        f"Path outside repository: {path_string}",
    )

    return path


def valid_identifier(value: str) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(
            r"[A-Za-z0-9_-]+",
            value,
        ) is not None
    )


def valid_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def verify_hash(path: Path, expected: str) -> None:
    """Verify a protected file."""

    require(path.is_file(), f"Missing file: {path}")

    require(
        sha256_file(path) == expected,
        f"Fingerprint mismatch: {path}",
    )


def verify_configuration() -> None:
    """Validate the frozen labeling contract."""

    verify_hash(CONFIG_PATH, EXPECTED_CONFIG_HASH)

    verify_hash(
        GUIDELINES_PATH,
        EXPECTED_GUIDELINES_HASH,
    )

    root = ET.parse(CONFIG_PATH).getroot()

    images = root.findall(".//Image")
    rectangles = root.findall(".//RectangleLabels")
    transcriptions = root.findall(".//TextArea")

    require(
        len(images) == 1,
        "Expected exactly one image component",
    )

    require(
        len(rectangles) == 1,
        "Expected exactly one rectangle control",
    )

    require(
        len(transcriptions) == 1,
        "Expected exactly one transcription control",
    )

    image = images[0]
    rectangle = rectangles[0]
    transcription = transcriptions[0]

    require(
        image.attrib["name"] == IMAGE_NAME,
        "Image name mismatch",
    )

    require(
        image.attrib["value"] == "$image",
        "Image data key mismatch",
    )

    require(
        rectangle.attrib["name"] == RECTANGLE_NAME,
        "Rectangle control name mismatch",
    )

    require(
        rectangle.attrib["toName"] == IMAGE_NAME,
        "Rectangle target mismatch",
    )

    require(
        transcription.attrib["name"] == TRANSCRIPTION_NAME,
        "Transcription control name mismatch",
    )

    require(
        transcription.attrib["toName"] == IMAGE_NAME,
        "Transcription target mismatch",
    )

    require(
        transcription.attrib["perRegion"] == "true",
        "Per-region transcription is required",
    )

    labels = rectangle.findall("Label")

    require(
        len(labels) == len(FIELDS),
        "Unexpected label count",
    )

    require(
        {label.attrib["value"] for label in labels}
        == set(FIELDS),
        "Configured field labels mismatch",
    )


def load_development_ids() -> set[str]:
    """Verify split integrity."""

    verify_hash(
        SPLIT_PATH,
        EXPECTED_SPLIT_HASH,
    )

    split = load_json(SPLIT_PATH)

    development = split["development"]
    test = split["test"]

    require(
        len(development) == 200,
        "Expected 200 development documents",
    )

    require(
        len(test) == 150,
        "Expected 150 held-out documents",
    )

    development_ids = set(development)
    test_ids = set(test)

    require(
        len(development_ids) == 200,
        "Duplicate development IDs",
    )

    require(
        len(test_ids) == 150,
        "Duplicate held-out IDs",
    )

    require(
        development_ids.isdisjoint(test_ids),
        "Development/test overlap detected",
    )

    return development_ids


def load_prediction_index(
    development_ids: set[str],
) -> dict[str, dict]:
    """Load the protected automated predictions."""

    verify_hash(
        PREDICTION_PATH,
        EXPECTED_PREDICTION_HASH,
    )

    predictions = load_json(PREDICTION_PATH)

    require(
        isinstance(predictions, list),
        "Expected prediction list",
    )

    require(
        len(predictions) == 200,
        "Unexpected prediction count",
    )

    indexed = {}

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
            f"Unexpected status: {document_id}",
        )

        require(
            prediction["pages_processed"] == [1],
            f"Unexpected page coverage: {document_id}",
        )

        indexed[document_id] = prediction

    require(
        set(indexed) == development_ids,
        "Incomplete development prediction coverage",
    )

    return indexed


def load_review_manifest(
    development_ids: set[str],
) -> dict:
    """Validate the selected development review sample."""

    manifest = load_json(MANIFEST_PATH)

    require(
        manifest["run_id"] == "review_manifest_v1",
        "Unexpected review manifest",
    )

    require(
        manifest["dataset_split"] == "development",
        "Review sample is not development-only",
    )

    require(
        manifest["source_prediction_sha256"]
        == EXPECTED_PREDICTION_HASH,
        "Manifest prediction fingerprint mismatch",
    )

    require(
        manifest["dataset_split_sha256"]
        == EXPECTED_SPLIT_HASH,
        "Manifest split fingerprint mismatch",
    )

    require(
        manifest["selection_validation_passed"] is True,
        "Review selection validation did not pass",
    )

    require(
        manifest["held_out_test_accessed"] is False,
        "Held-out access detected",
    )

    require(
        manifest["ground_truth_annotations_read"] is False,
        "Ground-truth access detected",
    )

    documents = manifest["documents"]

    require(
        len(documents) == EXPECTED_DOCUMENT_COUNT,
        "Unexpected review sample size",
    )

    require(
        manifest["selected_document_count"]
        == len(documents),
        "Manifest document count mismatch",
    )

    ids = [item["document_id"] for item in documents]

    require(
        len(set(ids)) == EXPECTED_DOCUMENT_COUNT,
        "Duplicate review documents",
    )

    require(
        set(ids).issubset(development_ids),
        "Review sample contains non-development IDs",
    )

    require(
        all(valid_identifier(doc_id) for doc_id in ids),
        "Invalid review document identifier",
    )

    require(
        [item["review_index"] for item in documents]
        == list(range(1, EXPECTED_DOCUMENT_COUNT + 1)),
        "Unexpected review ordering",
    )

    for path_string, expected in (
        manifest["source_artifact_hashes"].items()
    ):
        path = safe_repository_path(path_string)
        verify_hash(path, expected)

    return manifest


def pixel_bbox_to_percentage(
    bbox: dict,
    width: int,
    height: int,
) -> dict:
    """Convert absolute xyxy coordinates to percentage xywh."""

    require(
        isinstance(width, int)
        and isinstance(height, int)
        and width > 0
        and height > 0,
        "Invalid image dimensions",
    )

    coordinates = [
        bbox["xmin"],
        bbox["ymin"],
        bbox["xmax"],
        bbox["ymax"],
    ]

    require(
        all(valid_number(value) for value in coordinates),
        "Invalid bounding-box coordinate",
    )

    xmin, ymin, xmax, ymax = coordinates

    require(
        0 <= xmin < xmax <= width,
        f"Invalid horizontal bounding box: {bbox}",
    )

    require(
        0 <= ymin < ymax <= height,
        f"Invalid vertical bounding box: {bbox}",
    )

    return {
        "x": xmin / width * 100.0,
        "y": ymin / height * 100.0,
        "width": (xmax - xmin) / width * 100.0,
        "height": (ymax - ymin) / height * 100.0,
        "rotation": 0,
    }


def percentage_bbox_to_pixel(
    value: dict,
    width: int,
    height: int,
) -> dict:
    """Reverse percentage coordinates for round-trip validation."""

    return {
        "xmin": round(value["x"] / 100.0 * width),
        "ymin": round(value["y"] / 100.0 * height),
        "xmax": round(
            (value["x"] + value["width"])
            / 100.0 * width
        ),
        "ymax": round(
            (value["y"] + value["height"])
            / 100.0 * height
        ),
    }


def build_region_id(
    document_id: str,
    field_index: int,
) -> str:
    """Generate a deterministic Label Studio region ID."""

    identifier = (
        f"{MODEL_VERSION}:{document_id}:{field_index}"
    )

    return hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()[:16]


def convert_field(
    field: dict,
    document_id: str,
    field_index: int,
    width: int,
    height: int,
) -> tuple[list[dict], dict]:
    """Convert one prediction into two associated results."""

    field_name = field["field_name"]
    raw_text = field["raw_text"]
    confidence = field["confidence"]

    require(
        field_name in FIELDS,
        f"Unsupported field: {field_name}",
    )

    require(
        isinstance(raw_text, str)
        and bool(raw_text.strip()),
        f"Empty transcription: {document_id}",
    )

    require(
        field["page_number"] == 1,
        f"Unsupported page: {document_id}",
    )

    require(
        valid_number(confidence)
        and 0 <= confidence <= 1,
        f"Invalid confidence: {document_id}",
    )

    region_id = build_region_id(
        document_id,
        field_index,
    )

    geometry = pixel_bbox_to_percentage(
        field["bbox"],
        width,
        height,
    )

    recovered_bbox = percentage_bbox_to_pixel(
        geometry,
        width,
        height,
    )

    require(
        recovered_bbox == field["bbox"],
        f"Bounding-box round-trip mismatch: {document_id}",
    )

    rectangle = {
        "id": region_id,
        "from_name": RECTANGLE_NAME,
        "to_name": IMAGE_NAME,
        "type": "rectanglelabels",
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "value": {
            **geometry,
            "rectanglelabels": [field_name],
        },
    }

    transcription = {
        "id": region_id,
        "from_name": TRANSCRIPTION_NAME,
        "to_name": IMAGE_NAME,
        "type": "textarea",
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "value": {
            **geometry,
            "text": [raw_text],
        },
    }

    metadata = {
        "region_id": region_id,
        "document_id": document_id,
        "field_index": field_index,
        "field_name": field_name,
        "raw_text": raw_text,
        "normalized_text": field["normalized_text"],
        "confidence": confidence,
        "original_bbox": field["bbox"],
        "percentage_bbox": geometry,
        "round_trip_verified": True,
    }

    return [rectangle, transcription], metadata


def verify_review_image(record: dict) -> tuple[int, int, str]:
    """Verify copied review images and local serving paths."""

    document_id = record["document_id"]

    image_path = safe_repository_path(
        record["review_image"]
    )

    expected_path = (
        IMAGE_ROOT
        / "review_manifest_v1"
        / f"{document_id}.png"
    ).resolve()

    require(
        image_path == expected_path,
        f"Unexpected review image path: {document_id}",
    )

    verify_hash(
        image_path,
        record["image_sha256"],
    )

    with Image.open(image_path) as image:
        width, height = image.size

        require(
            image.format == "PNG",
            f"Unexpected image format: {document_id}",
        )

        image.verify()

    require(
        width == record["image_width"]
        and height == record["image_height"],
        f"Image dimensions mismatch: {document_id}",
    )

    local_path = image_path.relative_to(
        IMAGE_ROOT.resolve()
    ).as_posix()

    require(
        local_path == record["local_files_path"],
        f"Local image path mismatch: {document_id}",
    )

    image_url = (
        "/data/local-files/?d="
        + quote(local_path, safe="/")
    )

    return width, height, image_url


def build_task(
    record: dict,
    prediction: dict,
) -> tuple[dict, list[dict]]:
    """Build one Label Studio import task."""

    document_id = record["document_id"]

    require(
        prediction["document_id"] == document_id,
        "Prediction/document identity mismatch",
    )

    require(
        record["dataset_split"] == "development",
        f"Unexpected review split: {document_id}",
    )

    width, height, image_url = verify_review_image(
        record
    )

    fields = prediction["fields"]

    require(
        len(fields) == record["predicted_field_count"],
        f"Prediction count mismatch: {document_id}",
    )

    results = []
    metadata = []

    for index, field in enumerate(fields):
        field_results, field_metadata = convert_field(
            field=field,
            document_id=document_id,
            field_index=index,
            width=width,
            height=height,
        )

        results.extend(field_results)
        metadata.append(field_metadata)

    task = {
        "data": {
            "image": image_url,
            "document_id": document_id,
            "dataset_split": "development",
            "review_index": record["review_index"],
            "selection_category": (
                record["selection_category"]
            ),
            "predicted_field_count": len(fields),
        },
        "predictions": [],
    }

    if results:
        mean_confidence = (
            sum(
                field["confidence"]
                for field in fields
            )
            / len(fields)
        )

        task["predictions"].append({
            "model_version": MODEL_VERSION,
            "score": mean_confidence,
            "result": results,
        })

    return task, metadata


def validate_tasks(
    tasks: list[dict],
    expected_ids: set[str],
) -> dict:
    """Independently validate the generated import structure."""

    require(
        len(tasks) == EXPECTED_DOCUMENT_COUNT,
        "Unexpected task count",
    )

    ids = [
        task["data"]["document_id"]
        for task in tasks
    ]

    require(
        len(set(ids)) == len(ids),
        "Duplicate task documents",
    )

    require(
        set(ids) == expected_ids,
        "Task coverage mismatch",
    )

    rectangle_count = 0
    transcription_count = 0
    empty_task_count = 0
    all_region_ids = set()
    field_counts = Counter()

    for task in tasks:
        document_id = task["data"]["document_id"]

        require(
            task["data"]["dataset_split"] == "development",
            f"Invalid task split: {document_id}",
        )

        require(
            "annotations" not in task,
            "Machine predictions must not be human annotations",
        )

        predictions = task["predictions"]

        if not predictions:
            empty_task_count += 1

            require(
                task["data"]["predicted_field_count"] == 0,
                f"Unexpected empty task: {document_id}",
            )

            continue

        require(
            len(predictions) == 1,
            f"Unexpected prediction group count: {document_id}",
        )

        prediction = predictions[0]

        require(
            prediction["model_version"] == MODEL_VERSION,
            "Unexpected model version",
        )

        regions = {}

        for result in prediction["result"]:
            region_id = result["id"]

            regions.setdefault(
                region_id,
                [],
            ).append(result)

        require(
            len(regions)
            == task["data"]["predicted_field_count"],
            f"Region count mismatch: {document_id}",
        )

        for region_id, results in regions.items():
            require(
                region_id not in all_region_ids,
                f"Duplicate region ID: {region_id}",
            )

            all_region_ids.add(region_id)

            require(
                len(results) == 2,
                f"Unpaired region: {region_id}",
            )

            by_type = {
                result["type"]: result
                for result in results
            }

            require(
                set(by_type) == {
                    "rectanglelabels",
                    "textarea",
                },
                f"Invalid region result types: {region_id}",
            )

            rectangle = by_type["rectanglelabels"]
            transcription = by_type["textarea"]

            require(
                rectangle["from_name"] == RECTANGLE_NAME,
                "Invalid rectangle control",
            )

            require(
                transcription["from_name"]
                == TRANSCRIPTION_NAME,
                "Invalid transcription control",
            )

            require(
                rectangle["to_name"] == IMAGE_NAME
                and transcription["to_name"] == IMAGE_NAME,
                "Invalid result target",
            )

            for key in (
                "original_width",
                "original_height",
                "image_rotation",
            ):
                require(
                    rectangle[key] == transcription[key],
                    f"Region metadata mismatch: {region_id}",
                )

            for key in (
                "x",
                "y",
                "width",
                "height",
                "rotation",
            ):
                require(
                    rectangle["value"][key]
                    == transcription["value"][key],
                    f"Region geometry mismatch: {region_id}",
                )

            value = rectangle["value"]

            require(
                0 <= value["x"] < 100
                and 0 <= value["y"] < 100
                and value["width"] > 0
                and value["height"] > 0
                and value["x"] + value["width"]
                <= 100.000000001
                and value["y"] + value["height"]
                <= 100.000000001,
                f"Invalid percentage geometry: {region_id}",
            )

            labels = value["rectanglelabels"]

            require(
                len(labels) == 1
                and labels[0] in FIELDS,
                f"Invalid region label: {region_id}",
            )

            text = transcription["value"]["text"]

            require(
                len(text) == 1
                and isinstance(text[0], str)
                and bool(text[0].strip()),
                f"Invalid region transcription: {region_id}",
            )

            field_counts[labels[0]] += 1
            rectangle_count += 1
            transcription_count += 1

    require(
        rectangle_count == EXPECTED_FIELD_COUNT,
        "Unexpected rectangle result count",
    )

    require(
        transcription_count == EXPECTED_FIELD_COUNT,
        "Unexpected transcription result count",
    )

    require(
        empty_task_count == EXPECTED_EMPTY_TASK_COUNT,
        "Unexpected empty task count",
    )

    return {
        "task_count": len(tasks),
        "unique_document_count": len(set(ids)),
        "tasks_with_predictions": (
            len(tasks) - empty_task_count
        ),
        "tasks_without_predictions": empty_task_count,
        "rectangle_result_count": rectangle_count,
        "transcription_result_count": transcription_count,
        "total_result_count": (
            rectangle_count + transcription_count
        ),
        "unique_region_count": len(all_region_ids),
        "field_counts": dict(field_counts),
    }


def write_json(path: Path, value) -> None:
    """Write JSON without silently overwriting existing files."""

    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def prepare_tasks(run_id: str) -> dict:
    """Generate validated import tasks and conversion metadata."""

    require(
        valid_identifier(run_id),
        "Invalid run ID",
    )

    output_dir = IMPORT_ROOT / run_id

    require(
        not output_dir.exists(),
        f"Output directory already exists: {output_dir}",
    )

    verify_configuration()

    development_ids = load_development_ids()

    predictions = load_prediction_index(
        development_ids
    )

    manifest_hash = sha256_file(MANIFEST_PATH)

    manifest = load_review_manifest(
        development_ids
    )

    documents = manifest["documents"]

    protected_hashes = {
        **manifest["source_artifact_hashes"],
        relative_path(MANIFEST_PATH): manifest_hash,
        relative_path(CONFIG_PATH): EXPECTED_CONFIG_HASH,
        relative_path(GUIDELINES_PATH): (
            EXPECTED_GUIDELINES_HASH
        ),
    }

    tasks = []
    region_metadata = []

    for record in documents:
        document_id = record["document_id"]

        task, metadata = build_task(
            record,
            predictions[document_id],
        )

        tasks.append(task)
        region_metadata.extend(metadata)

        protected_hashes[
            record["review_image"]
        ] = record["image_sha256"]

    expected_ids = {
        record["document_id"]
        for record in documents
    }

    statistics = validate_tasks(
        tasks,
        expected_ids,
    )

    require(
        len(region_metadata) == EXPECTED_FIELD_COUNT,
        "Unexpected region metadata count",
    )

    for path_string, expected in protected_hashes.items():
        verify_hash(
            safe_repository_path(path_string),
            expected,
        )

    IMPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=f".{run_id}_",
        dir=IMPORT_ROOT,
    ) as temp_name:

        temporary_dir = Path(temp_name)

        publish_dir = temporary_dir / run_id
        publish_dir.mkdir()

        tasks_path = publish_dir / "tasks.json"
        metadata_path = publish_dir / "region_metadata.json"

        write_json(tasks_path, tasks)

        write_json(
            metadata_path,
            region_metadata,
        )

        require(
            load_json(tasks_path) == tasks,
            "Serialized task verification failed",
        )

        require(
            load_json(metadata_path) == region_metadata,
            "Serialized metadata verification failed",
        )

        summary = {
            "version": "1.0",
            "run_id": run_id,
            "created_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "dataset_split": "development",
            "model_version": MODEL_VERSION,
            "source_review_manifest": (
                relative_path(MANIFEST_PATH)
            ),
            "source_review_manifest_sha256": manifest_hash,
            "source_prediction_sha256": (
                EXPECTED_PREDICTION_HASH
            ),
            "labeling_configuration_sha256": (
                EXPECTED_CONFIG_HASH
            ),
            **statistics,
            "bbox_round_trip_verified_count": (
                len(region_metadata)
            ),
            "source_artifact_hashes": protected_hashes,
            "source_artifacts_unchanged": True,
            "tasks_sha256": sha256_file(tasks_path),
            "region_metadata_sha256": (
                sha256_file(metadata_path)
            ),
            "machine_predictions_only": True,
            "human_annotations_created": 0,
            "additional_ocr_calls": 0,
            "ground_truth_annotations_read": False,
            "held_out_test_accessed": False,
            "conversion_validation_passed": True,
            "limitations": [
                "Local image serving requires runtime verification.",
                "Label Studio import compatibility requires testing.",
                "Prediction confidence is not calibrated probability.",
                "No human review has been performed.",
            ],
        }

        write_json(
            publish_dir / "summary.json",
            summary,
        )

        for path_string, expected in protected_hashes.items():
            verify_hash(
                safe_repository_path(path_string),
                expected,
            )

        require(
            not output_dir.exists(),
            "Output directory already exists",
        )

        publish_dir.rename(output_dir)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare development-only Label Studio "
            "invoice review tasks."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Unique conversion run identifier",
    )

    args = parser.parse_args()

    summary = prepare_tasks(args.run_id)

    print("\nLABEL STUDIO TASK CONVERSION")
    print("=" * 55)

    keys = (
        "run_id",
        "dataset_split",
        "task_count",
        "unique_document_count",
        "tasks_with_predictions",
        "tasks_without_predictions",
        "rectangle_result_count",
        "transcription_result_count",
        "total_result_count",
        "unique_region_count",
        "bbox_round_trip_verified_count",
        "source_artifacts_unchanged",
        "machine_predictions_only",
        "human_annotations_created",
        "additional_ocr_calls",
        "ground_truth_annotations_read",
        "held_out_test_accessed",
        "conversion_validation_passed",
    )

    for key in keys:
        label = key.replace("_", " ").capitalize()
        print(f"{label}: {summary[key]}")

    print("\nField distribution:")

    for field_name, count in sorted(
        summary["field_counts"].items()
    ):
        print(f"  {field_name}: {count}")

    print(
        "\nSource fingerprints verified:",
        len(summary["source_artifact_hashes"]),
    )

    print(
        "\nOutput directory:",
        IMPORT_ROOT / args.run_id,
    )


if __name__ == "__main__":
    main()
