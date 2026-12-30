import ast
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
SPLIT_REPORT_PATH = ROOT / "reports" / "split_validation.json"
ANNOTATION_DIR = ROOT / "data" / "annotations"
IMAGE_DIR = ROOT / "data" / "images"
OUTPUT_PATH = ROOT / "reports" / "annotation_dimension_issues.json"


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def verify_split():
    report = load_json(SPLIT_REPORT_PATH)

    actual_checksum = hashlib.sha256(
        SPLIT_PATH.read_bytes()
    ).hexdigest()

    if actual_checksum != report["split_sha256"]:
        raise RuntimeError("Frozen split checksum mismatch")

    split = load_json(SPLIT_PATH)

    development = split["development"]
    test = split["test"]

    if len(development) != 200 or len(test) != 150:
        raise RuntimeError("Unexpected split sizes")

    if len(set(development + test)) != 350:
        raise RuntimeError("Duplicate or overlapping split IDs")

    return development


def parse_dimensions(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)

    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError("Invalid annotation dimensions")

    height = int(value[0])
    width = int(value[1])

    if width <= 0 or height <= 0:
        raise ValueError("Non-positive annotation dimensions")

    return width, height


def main():
    development = verify_split()

    mismatches = []

    for document_id in development:
        annotation = load_json(
            ANNOTATION_DIR / f"{document_id}.json"
        )

        annotation_width, annotation_height = parse_dimensions(
            annotation["image_dims"]
        )

        image_path = (
            IMAGE_DIR / document_id / "page_001.png"
        )

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        if (
            annotation_width == image_width
            and annotation_height == image_height
        ):
            continue

        scale_x = image_width / annotation_width
        scale_y = image_height / annotation_height

        relative_scale_difference = (
            abs(scale_x - scale_y) / max(scale_x, scale_y)
        )

        record = {
            "document_id": document_id,
            "annotation_width": annotation_width,
            "annotation_height": annotation_height,
            "image_width": image_width,
            "image_height": image_height,
            "scale_x": round(scale_x, 8),
            "scale_y": round(scale_y, 8),
            "relative_scale_difference": round(
                relative_scale_difference, 8
            ),
            "visual_verification_required": True,
        }

        mismatches.append(record)

    report = {
        "documents_inspected": len(development),
        "dimension_mismatch_count": len(mismatches),
        "dimension_mismatches": mismatches,
        "frozen_split_checksum_verified": True,
        "test_annotations_accessed": False,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nANNOTATION DIMENSION INSPECTION")
    print("=" * 70)

    print(f"Development documents: {len(development)}")
    print(f"Dimension mismatches: {len(mismatches)}")

    for record in mismatches:
        print(json.dumps(record, indent=2))

    print(f"\nReport saved to: {OUTPUT_PATH}")
    print("Test annotations accessed: False")


if __name__ == "__main__":
    main()