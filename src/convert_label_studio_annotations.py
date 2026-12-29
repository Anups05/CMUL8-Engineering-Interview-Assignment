
"""Convert reviewed Label Studio annotations into standardized predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile

from collections import Counter
from pathlib import Path

from PIL import Image

from normalize_fields import normalize_field
from validate_predictions import PredictionValidator


ROOT = Path(__file__).resolve().parents[1]

EXPORT_PATH = (
    ROOT / "artifacts/label_studio/exports"
    / "human_review_export_v1.json"
)

MANIFEST_PATH = (
    ROOT / "artifacts/label_studio/imports"
    / "review_manifest_v1.json"
)

SPLIT_PATH = ROOT / "artifacts/dataset_split.json"

OUTPUT_ROOT = ROOT / "artifacts/label_studio/reviewed"

IMAGE_ROOT = ROOT / "data/images"

REVIEW_IMAGE_ROOT = (
    ROOT / "artifacts/label_studio/images"
    / "review_manifest_v1"
)

EXPECTED_DOCUMENTS = 20
EXPECTED_FIELDS = 67

EXPECTED_EXPORT_SHA256 = (
    "3029c07b0f5bf03051e8ebbf212b64f247"
    "ed843c43ee66b37e39d4890718ab0e"
)

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_IDS = frozenset({
    "mqnk0010", "frvp0060", "tngn0205", "mpfm0044",
    "gmfh0118", "lnmx0042", "lqbv0206", "mtvb0105",
    "fhkc0141", "rtnb0108", "fkwb0046", "mfmj0110",
    "mykk0143", "trvf0145", "fmnp0115", "fqcm0034",
    "ffpm0094", "fydc0210", "ppvx0047", "rqkh0042",
})

ALLOWED_FIELDS = frozenset({
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
})

PROTECTED_FILES = (
    EXPORT_PATH,
    MANIFEST_PATH,
    SPLIT_PATH,
    ROOT / "schemas/prediction.schema.json",
    ROOT / "schemas/evaluation_config.json",
    ROOT / "src/normalize_fields.py",
    ROOT / "src/validate_predictions.py",
    ROOT / "src/improved_extractor.py",
    ROOT / "src/run_improved.py",
    ROOT / (
        "artifacts/predictions/improved/development/"
        "field_policy_integrated_dev_v1/predictions.json"
    ),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, payload):
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def snapshot(paths):
    return {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in paths
    }


def finite_number(value, name):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool),
        f"Invalid numeric value: {name}",
    )

    value = float(value)

    require(
        math.isfinite(value),
        f"Non-finite numeric value: {name}",
    )

    return value


def percentage_to_bbox(value, width, height):
    """Convert unrotated percentage coordinates to pixel xyxy."""

    x = finite_number(value["x"], "x")
    y = finite_number(value["y"], "y")
    w = finite_number(value["width"], "width")
    h = finite_number(value["height"], "height")

    rotation = finite_number(
        value.get("rotation", 0), "rotation"
    )

    require(rotation == 0, "Rotated region unsupported")
    require(w > 0 and h > 0, "Empty bounding box")

    tolerance = 1e-6

    require(
        x >= -tolerance
        and y >= -tolerance
        and x + w <= 100 + tolerance
        and y + h <= 100 + tolerance,
        "Bounding box outside image boundaries",
    )

    xmin = max(0, min(width, x * width / 100))
    ymin = max(0, min(height, y * height / 100))

    xmax = max(
        0, min(width, (x + w) * width / 100)
    )
    ymax = max(
        0, min(height, (y + h) * height / 100)
    )

    bbox = {
        "xmin": round(xmin, 6),
        "ymin": round(ymin, 6),
        "xmax": round(xmax, 6),
        "ymax": round(ymax, 6),
    }

    require(
        bbox["xmin"] < bbox["xmax"]
        and bbox["ymin"] < bbox["ymax"],
        "Invalid converted bounding box",
    )

    return bbox


def verify_image(document_id, task_data):
    expected_url = (
        "/data/local-files/?d="
        f"review_manifest_v1/{document_id}.png"
    )

    require(
        task_data["image"] == expected_url,
        f"{document_id}: unexpected image URL",
    )

    original = (
        IMAGE_ROOT / document_id / "page_001.png"
    )

    review_copy = (
        REVIEW_IMAGE_ROOT / f"{document_id}.png"
    )

    require(
        original.is_file() and review_copy.is_file(),
        f"{document_id}: missing image",
    )

    original_hash = sha256_file(original)
    review_hash = sha256_file(review_copy)

    require(
        original_hash == review_hash,
        f"{document_id}: review image differs from original",
    )

    with Image.open(original) as image:
        width, height = image.size

    return width, height, original_hash


def convert_regions(results, width, height):
    """Pair rectangle labels and transcriptions by region ID."""

    require(
        isinstance(results, list),
        "Annotation results must be a list",
    )

    regions = {}

    for result in results:
        region_id = result.get("id")
        result_type = result.get("type")

        require(
            isinstance(region_id, str) and region_id,
            "Missing region ID",
        )

        require(
            result_type in {"rectanglelabels", "textarea"},
            f"Unsupported result type: {result_type}",
        )

        expected_from = (
            "field_label"
            if result_type == "rectanglelabels"
            else "field_value"
        )

        require(
            result.get("from_name") == expected_from,
            f"{region_id}: unexpected from_name",
        )

        require(
            result.get("to_name") == "invoice_image",
            f"{region_id}: unexpected to_name",
        )

        require(
            result.get("original_width") == width
            and result.get("original_height") == height,
            f"{region_id}: image dimension mismatch",
        )

        require(
            result.get("image_rotation", 0) == 0,
            f"{region_id}: image rotation unsupported",
        )

        pair = regions.setdefault(region_id, {})

        require(
            result_type not in pair,
            f"{region_id}: duplicate result type",
        )

        pair[result_type] = result

    fields = []
    provenance = []
    signatures = set()

    for region_id, pair in regions.items():
        require(
            set(pair) == {"rectanglelabels", "textarea"},
            f"{region_id}: incomplete annotation pair",
        )

        rectangle = pair["rectanglelabels"]
        textarea = pair["textarea"]

        rectangle_value = rectangle["value"]
        textarea_value = textarea["value"]

        labels = rectangle_value.get("rectanglelabels")

        require(
            isinstance(labels, list) and len(labels) == 1,
            f"{region_id}: expected exactly one label",
        )

        field_name = labels[0]

        require(
            field_name in ALLOWED_FIELDS,
            f"{region_id}: unsupported field {field_name}",
        )

        texts = textarea_value.get("text")

        require(
            isinstance(texts, list)
            and len(texts) == 1
            and isinstance(texts[0], str)
            and bool(texts[0].strip()),
            f"{region_id}: missing or invalid transcription",
        )

        raw_text = texts[0]

        bbox = percentage_to_bbox(
            rectangle_value, width, height
        )

        # The rectangle is authoritative for localization.
        # Verify matching textarea geometry when supplied.
        coordinate_keys = {"x", "y", "width", "height"}

        if coordinate_keys.issubset(textarea_value):
            text_bbox = percentage_to_bbox(
                textarea_value, width, height
            )

            require(
                all(
                    abs(bbox[key] - text_bbox[key]) <= 0.01
                    for key in bbox
                ),
                f"{region_id}: inconsistent paired geometry",
            )

        normalized_text = normalize_field(
            field_name, raw_text
        )

        signature = (
            field_name,
            raw_text,
            tuple(bbox.values()),
        )

        require(
            signature not in signatures,
            f"{region_id}: exact duplicate annotation",
        )

        signatures.add(signature)

        fields.append({
            "field_name": field_name,
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "page_number": 1,
            "bbox": bbox,
            "confidence": None,
        })

        provenance.append({
            "region_id": region_id,
            "field_name": field_name,
            "rectangle_origin": rectangle.get("origin"),
            "transcription_origin": textarea.get("origin"),
        })

    return fields, provenance


def convert_task(task, validator):
    data = task["data"]
    document_id = data["document_id"]

    require(
        document_id in EXPECTED_IDS,
        f"Unexpected review document: {document_id}",
    )

    require(
        data["dataset_split"] == "development",
        f"{document_id}: non-development task",
    )

    annotations = task.get("annotations", [])

    require(
        len(annotations) == 1,
        f"{document_id}: expected exactly one annotation",
    )

    annotation = annotations[0]

    require(
        annotation.get("was_cancelled") is False,
        f"{document_id}: cancelled annotation",
    )

    require(
        annotation.get("completed_by") is not None,
        f"{document_id}: missing reviewer",
    )

    width, height, image_hash = verify_image(
        document_id, data
    )

    # Never use task["predictions"] or annotation["prediction"]
    # as reviewed output.
    fields, region_provenance = convert_regions(
        annotation["result"],
        width,
        height,
    )

    require(
        annotation.get("result_count") == len(fields),
        f"{document_id}: annotation count mismatch",
    )

    lead_time = finite_number(
        annotation["lead_time"], "lead_time"
    )

    require(
        lead_time >= 0,
        f"{document_id}: negative review duration",
    )

    prediction = {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "development",
        "method": "human_reviewed",
        "status": "success",
        "processing_time_seconds": lead_time,
        "pages_processed": [1],
        "fields": fields,
        "errors": [],
    }

    validator.validate_or_raise(prediction)

    provenance = {
        "document_id": document_id,
        "task_id": task["id"],
        "annotation_id": annotation["id"],
        "reviewer_id": annotation["completed_by"],
        "review_index": data["review_index"],
        "selection_category": data["selection_category"],
        "created_at": annotation.get("created_at"),
        "updated_at": annotation.get("updated_at"),
        "review_lead_time_seconds": lead_time,
        "original_width": width,
        "original_height": height,
        "image_sha256": image_hash,
        "machine_predicted_field_count": (
            data["predicted_field_count"]
        ),
        "reviewed_field_count": len(fields),
        "regions": region_provenance,
    }

    return prediction, provenance


def run_conversion(run_id):
    require(
        re.fullmatch(r"[A-Za-z0-9_-]+", run_id),
        "Invalid run ID",
    )

    destination = OUTPUT_ROOT / run_id

    if destination.exists():
        raise FileExistsError(
            f"Run already exists: {destination}"
        )

    before = snapshot(PROTECTED_FILES)

    require(
        sha256_file(EXPORT_PATH) == EXPECTED_EXPORT_SHA256,
        "Export fingerprint mismatch",
    )

    require(
        sha256_file(SPLIT_PATH) == EXPECTED_SPLIT_SHA256,
        "Frozen split fingerprint mismatch",
    )

    tasks = load_json(EXPORT_PATH)

    require(
        isinstance(tasks, list)
        and len(tasks) == EXPECTED_DOCUMENTS,
        "Unexpected export task count",
    )

    document_ids = [
        task["data"]["document_id"] for task in tasks
    ]

    require(
        len(set(document_ids)) == EXPECTED_DOCUMENTS,
        "Duplicate review documents",
    )

    require(
        set(document_ids) == EXPECTED_IDS,
        "Review document coverage mismatch",
    )

    require(
        len({task["id"] for task in tasks})
        == EXPECTED_DOCUMENTS,
        "Duplicate task IDs",
    )

    require(
        sorted(
            task["data"]["review_index"] for task in tasks
        ) == list(range(1, EXPECTED_DOCUMENTS + 1)),
        "Invalid review indices",
    )

    validator = PredictionValidator()

    predictions = []
    provenance = []

    for task in sorted(
        tasks, key=lambda item: item["data"]["review_index"]
    ):
        prediction, details = convert_task(
            task, validator
        )

        predictions.append(prediction)
        provenance.append(details)

        print(
            f'{prediction["document_id"]}: '
            f'{len(prediction["fields"])} reviewed fields'
        )

    annotation_ids = {
        item["annotation_id"] for item in provenance
    }

    require(
        len(annotation_ids) == EXPECTED_DOCUMENTS,
        "Duplicate annotation IDs",
    )

    # Existing validator checks actual dataset membership.
    # Completeness is checked against our 20-document subset,
    # not against all 200 development documents.
    errors = validator.validate_batch(
        predictions,
        expected_split="development",
        expected_method="human_reviewed",
        require_complete=False,
    )

    require(
        not errors,
        f"Batch validation failed: {errors}",
    )

    field_counts = Counter(
        field["field_name"]
        for prediction in predictions
        for field in prediction["fields"]
    )

    total_fields = sum(field_counts.values())

    require(
        total_fields == EXPECTED_FIELDS,
        f"Expected {EXPECTED_FIELDS} fields, got {total_fields}",
    )

    after = snapshot(PROTECTED_FILES)

    require(
        before == after,
        "Protected input files changed",
    )

    summary = {
        "run_id": run_id,
        "method": "human_reviewed",
        "dataset_split": "development",
        "review_scope": "selected_development_subset",
        "review_provenance": (
            "Human-operated Label Studio review with "
            "AI-assisted visual interpretation"
        ),
        "document_count": len(predictions),
        "successful_documents": len(predictions),
        "reviewed_field_count": total_fields,
        "field_counts": {
            name: field_counts[name]
            for name in sorted(ALLOWED_FIELDS)
        },
        "original_machine_field_count": sum(
            item["machine_predicted_field_count"]
            for item in provenance
        ),
        "documents_without_machine_predictions": sum(
            item["machine_predicted_field_count"] == 0
            for item in provenance
        ),
        "total_review_lead_time_seconds": round(
            sum(
                item["review_lead_time_seconds"]
                for item in provenance
            ),
            6,
        ),
        "confidence_policy": "null_for_human_reviewed_fields",
        "timing_policy": (
            "Label Studio annotation lead_time; "
            "not automated inference runtime"
        ),
        "coordinate_policy": (
            "Unrotated percentage coordinates converted "
            "to original image pixel xyxy"
        ),
        "document_ids": document_ids,
        "export_sha256": sha256_file(EXPORT_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "split_sha256": sha256_file(SPLIT_PATH),
        "protected_input_fingerprints": before,
        "protected_inputs_unchanged": True,
        "batch_validation_passed": True,
        "subset_coverage_passed": True,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".conversion_",
        dir=OUTPUT_ROOT,
    ) as temporary:
        staging = Path(temporary) / "output"
        staging.mkdir()

        prediction_path = staging / "predictions.json"

        write_json(prediction_path, predictions)
        write_json(staging / "provenance.json", provenance)

        summary["predictions_sha256"] = sha256_file(
            prediction_path
        )

        write_json(staging / "summary.json", summary)

        require(
            snapshot(PROTECTED_FILES) == before,
            "Protected inputs changed before publication",
        )

        staging.rename(destination)

    print("\nHUMAN REVIEW CONVERSION SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to: {destination}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument("--run-id", required=True)

    args = parser.parse_args()

    run_conversion(args.run_id)


if __name__ == "__main__":
    main()
