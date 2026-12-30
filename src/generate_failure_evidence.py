
import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from analyze_baseline_failures import (
    require,
    save_json,
    validate_run_id,
)

from load_ground_truth import (
    get_first_page,
    load_frozen_context,
    load_json,
    sha256_file,
)

from ocr_engine import OCREngine


ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_ROOT = ROOT / "reports" / "failure_analysis"

OUTPUT_ROOT = ROOT / "evidence" / "baseline_failures"

GREEN = (22, 163, 74)
RED = (220, 38, 38)
BLUE = (96, 165, 250)


def get_font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def drawable_bbox(bbox, width, height):
    if not isinstance(bbox, dict):
        return None

    try:
        xmin = bbox["xmin"]
        ymin = bbox["ymin"]
        xmax = bbox["xmax"]
        ymax = bbox["ymax"]
    except KeyError:
        return None

    if not all(
        type(value) is int
        for value in (xmin, ymin, xmax, ymax)
    ):
        return None

    if not (
        0 <= xmin < xmax <= width
        and 0 <= ymin < ymax <= height
    ):
        return None

    return xmin, ymin, xmax, ymax


def draw_labeled_box(
    draw,
    coordinates,
    label,
    color,
    font,
    image_width,
    image_height,
    line_width,
):
    xmin, ymin, xmax, ymax = coordinates

    draw.rectangle(
        coordinates,
        outline=color,
        width=line_width,
    )

    text_box = draw.textbbox(
        (0, 0),
        label,
        font=font,
    )

    text_width = text_box[2] - text_box[0] + 8
    text_height = text_box[3] - text_box[1] + 8

    label_x = max(
        0,
        min(xmin, image_width - text_width),
    )

    label_y = max(
        0,
        min(
            ymin - text_height,
            image_height - text_height,
        ),
    )

    draw.rectangle(
        (
            label_x,
            label_y,
            label_x + text_width,
            label_y + text_height,
        ),
        fill=color,
    )

    draw.text(
        (
            label_x + 4 - text_box[0],
            label_y + 4 - text_box[1],
        ),
        label,
        font=font,
        fill=(255, 255, 255),
    )


def create_overlay(image, case, words):
    overlay = image.convert("RGB")

    draw = ImageDraw.Draw(overlay)

    width, height = overlay.size

    font = get_font(max(14, width // 80))

    line_width = max(3, width // 500)

    for word in words:
        coordinates = drawable_bbox(
            word.get("bbox"),
            width,
            height,
        )

        if coordinates is not None:
            draw.rectangle(
                coordinates,
                outline=BLUE,
                width=1,
            )

    skipped_gt = 0
    skipped_predictions = 0

    for index, expected in enumerate(
        case["ground_truth"],
        start=1,
    ):
        if (
            not expected.get("bbox_valid", True)
            or not expected.get("dimensions_match", True)
        ):
            skipped_gt += 1
            continue

        coordinates = drawable_bbox(
            expected.get("bbox"),
            width,
            height,
        )

        if coordinates is None:
            skipped_gt += 1
            continue

        draw_labeled_box(
            draw,
            coordinates,
            f"GT {index}",
            GREEN,
            font,
            width,
            height,
            line_width + 2,
        )

    for index, prediction in enumerate(
        case["predictions"],
        start=1,
    ):
        coordinates = drawable_bbox(
            prediction.get("bbox"),
            width,
            height,
        )

        if coordinates is None:
            skipped_predictions += 1
            continue

        draw_labeled_box(
            draw,
            coordinates,
            f"PRED {index}",
            RED,
            font,
            width,
            height,
            line_width,
        )

    return overlay, {
        "skipped_ground_truth_boxes": skipped_gt,
        "skipped_prediction_boxes": skipped_predictions,
    }


def read_cached_ocr(engine, document_id):
    engine.validate_document(document_id, 1)

    # Read-only cache access. Do not call recognize(),
    # because a cache miss could trigger new OCR.
    cache_root = (
        ROOT
        / "artifacts"
        / "ocr_cache"
        / "development"
        / document_id
        / "page_001"
    )

    candidates = []

    for path in sorted(cache_root.glob("*.json")):
        cached = load_json(path)

        result = cached.get("result")

        if not isinstance(result, dict):
            continue

        if (
            result.get("document_id") != document_id
            or result.get("dataset_split") != "development"
            or result.get("page_number") != 1
            or result.get("ocr_completed") is not True
        ):
            continue

        candidates.append((path, result))

    require(
        len(candidates) == 1,
        f"Expected exactly one usable OCR cache entry "
        f"for {document_id}; found {len(candidates)}",
    )

    path, result = candidates[0]

    words = result.get("words")

    require(
        isinstance(words, list),
        f"OCR cache has no words list: {document_id}",
    )

    return path, result


def reconstruct_text(words):
    lines = []
    current_line = None
    current_words = []

    for word in words:
        line_key = (
            word.get("block_number"),
            word.get("paragraph_number"),
            word.get("line_number"),
        )

        if (
            current_line is not None
            and line_key != current_line
        ):
            lines.append(" ".join(current_words))
            current_words = []

        current_words.append(word["text"])
        current_line = line_key

    if current_words:
        lines.append(" ".join(current_words))

    return "\n".join(lines)


def run_evidence_generation(run_id):
    validate_run_id(run_id)

    analysis_dir = ANALYSIS_ROOT / run_id

    summary_path = analysis_dir / "summary.json"

    cases_path = analysis_dir / "review_cases.json"

    summary = load_json(summary_path)

    require(
        summary["analysis_passed"] is True,
        "Source failure analysis did not pass",
    )

    require(
        summary["dataset_split"] == "development",
        "Only development evidence is allowed",
    )

    require(
        sha256_file(cases_path)
        == summary["review_cases_sha256"],
        "Review case checksum mismatch",
    )

    cases = load_json(cases_path)["cases"]

    require(
        len(cases) == summary["review_cases_selected"],
        "Review case count mismatch",
    )

    require(
        len({case["case_id"] for case in cases})
        == len(cases),
        "Duplicate review case IDs",
    )

    context = load_frozen_context()

    development_ids = set(
        context["split"]["development"]
    )

    for case in cases:
        require(
            case["document_id"] in development_ids,
            "Held-out review case detected",
        )

        require(
            case["field_name"] in context["selected_fields"],
            "Unsupported review field",
        )

        require(
            case["case_id"]
            == (
                case["document_id"]
                + "__"
                + case["field_name"]
            ),
            "Invalid review case identity",
        )

    output_dir = OUTPUT_ROOT / run_id

    require(
        not output_dir.exists(),
        "Evidence directory already exists",
    )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_dir = Path(tempfile.mkdtemp(
        prefix=".baseline_evidence_",
        dir=output_dir.parent,
    ))

    engine = OCREngine()

    generated = []
    cached_documents = {}

    try:
        for case in cases:
            document_id = case["document_id"]

            page = get_first_page(
                context["metadata"][document_id]
            )

            image_path = Path(page["image_path"])

            if not image_path.is_absolute():
                image_path = ROOT / image_path

            require(
                image_path.is_file(),
                f"Missing rendered image: {document_id}",
            )

            if document_id not in cached_documents:
                cache_path, ocr_result = read_cached_ocr(
                    engine,
                    document_id,
                )

                cached_documents[document_id] = (
                    cache_path,
                    ocr_result,
                    sha256_file(cache_path),
                )

            cache_path, ocr_result, cache_hash = (
                cached_documents[document_id]
            )

            words = ocr_result["words"]

            image_hash = sha256_file(image_path)

            case_dir = temporary_dir / case["case_id"]

            case_dir.mkdir(exist_ok=False)

            with Image.open(image_path) as source:
                image = source.convert("RGB")

                require(
                    image.size == (
                        page["image_width"],
                        page["image_height"],
                    ),
                    "Rendered image dimensions mismatch",
                )

                image.save(case_dir / "original.png")

                overlay, drawing_report = create_overlay(
                    image,
                    case,
                    words,
                )

                overlay.save(case_dir / "overlay.png")

            with (
                case_dir / "ocr_text.txt"
            ).open("x", encoding="utf-8") as file:
                file.write(reconstruct_text(words))
                file.write("\n")

            save_json(
                case_dir / "ocr_words.json",
                words,
            )

            save_json(
                case_dir / "case_details.json",
                {
                    **case,
                    "drawing_report": drawing_report,
                    "ocr_cache_sha256": cache_hash,
                    "image_sha256": image_hash,
                    "ocr_word_count": len(words),
                    "ocr_rerun": False,
                },
            )

            require(
                sha256_file(image_path) == image_hash,
                "Source image changed",
            )

            generated.append({
                "case_id": case["case_id"],
                "document_id": document_id,
                "field_name": case["field_name"],
                "category": case["category"],
                "ocr_word_count": len(words),
                **drawing_report,
            })

            print(
                f"[{len(generated)}/{len(cases)}] "
                f"{case['case_id']}"
            )

        for cache_path, _, cache_hash in (
            cached_documents.values()
        ):
            require(
                sha256_file(cache_path) == cache_hash,
                "OCR cache changed during evidence generation",
            )

        require(
            sha256_file(cases_path)
            == summary["review_cases_sha256"],
            "Review cases changed during evidence generation",
        )

        manifest = {
            "run_id": run_id,
            "dataset_split": "development",
            "cases_requested": len(cases),
            "cases_generated": len(generated),
            "unique_documents": len(cached_documents),
            "category_counts": dict(Counter(
                item["category"]
                for item in generated
            )),
            "ocr_cache_read_only": True,
            "ocr_rerun": False,
            "original_annotations_modified": False,
            "test_documents_processed": False,
            "evidence_generation_passed": True,
            "cases": generated,
        }

        save_json(
            temporary_dir / "manifest.json",
            manifest,
        )

        require(
            not output_dir.exists(),
            "Evidence directory already exists",
        )

        temporary_dir.rename(output_dir)

    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)

    print("\nFAILURE EVIDENCE SUMMARY")
    print("=" * 70)
    print("Cases generated:", len(generated))
    print("Unique documents:", len(cached_documents))
    print("OCR cache read only: True")
    print("OCR rerun: False")
    print("Test documents processed: False")
    print("Evidence generation passed: True")
    print("Evidence saved to:", output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Generate development failure evidence"
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        run_evidence_generation(args.run_id)
        return 0

    except KeyboardInterrupt:
        print("\nEvidence generation interrupted")
        return 130

    except Exception as error:
        print(
            f"EVIDENCE GENERATION FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
