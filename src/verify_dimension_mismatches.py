import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
SPLIT_REPORT = ROOT / "reports" / "split_validation.json"
ISSUES_PATH = ROOT / "reports" / "annotation_dimension_issues.json"

OUTPUT_DIR = ROOT / "evidence" / "dimension_mismatches"


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def draw_box(draw, bbox, sx, sy, width, height, color):
    if not isinstance(bbox, dict):
        return False

    try:
        x1 = float(bbox["xmin"]) * sx
        y1 = float(bbox["ymin"]) * sy
        x2 = float(bbox["xmax"]) * sx
        y2 = float(bbox["ymax"]) * sy
    except (KeyError, TypeError, ValueError):
        return False

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):
        return False

    draw.rectangle(
        (x1, y1, x2, y2),
        outline=color,
        width=3,
    )

    return True


def main():
    expected_checksum = load_json(
        SPLIT_REPORT
    )["split_sha256"]

    actual_checksum = hashlib.sha256(
        SPLIT_PATH.read_bytes()
    ).hexdigest()

    if actual_checksum != expected_checksum:
        raise RuntimeError("Frozen split checksum mismatch")

    split = load_json(SPLIT_PATH)
    development = set(split["development"])
    test = set(split["test"])

    if (
        len(development) != 200
        or len(test) != 150
        or development & test
    ):
        raise RuntimeError("Invalid frozen split")

    issues = load_json(ISSUES_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for record in issues["dimension_mismatches"]:
        document_id = record["document_id"]

        if document_id not in development:
            raise RuntimeError(
                f"Non-development document: {document_id}"
            )

        annotation = load_json(
            ROOT / "data" / "annotations"
            / f"{document_id}.json"
        )

        image_path = (
            ROOT / "data" / "images"
            / document_id / "page_001.png"
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        width, height = image.size

        sx = width / record["annotation_width"]
        sy = height / record["annotation_height"]

        draw = ImageDraw.Draw(image)

        for field in annotation["Fields"]:
            key = field.get("key")
            value = field.get("value")

            if isinstance(key, dict):
                draw_box(
                    draw,
                    key.get("bbox"),
                    sx, sy, width, height,
                    "blue",
                )

            if isinstance(value, dict):
                draw_box(
                    draw,
                    value.get("bbox"),
                    sx, sy, width, height,
                    "green",
                )

        output_path = (
            OUTPUT_DIR / f"{document_id}_scaled.png"
        )

        image.save(output_path)

        print(f"Generated: {output_path}")

    print("Test annotations accessed: False")


if __name__ == "__main__":
    main()