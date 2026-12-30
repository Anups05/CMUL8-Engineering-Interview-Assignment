import argparse
import ast
import hashlib
import json
import math
import platform
import random
import re
import subprocess
from pathlib import Path
from io import BytesIO

import PIL
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIR = ROOT / "data" / "annotations"
IMAGE_DIR = ROOT / "data" / "images"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

SPLIT_PATH = ARTIFACT_DIR / "dataset_split.json"
METADATA_PATH = ARTIFACT_DIR / "image_metadata.json"
SPLIT_VALIDATION_PATH = REPORT_DIR / "split_validation.json"
ANALYSIS_PATH = REPORT_DIR / "development_annotation_analysis.json"
REPORT_PATH = REPORT_DIR / "annotation_alignment.json"
OUTPUT_DIR = ROOT / "evidence" / "annotation_alignment"

DEV_SIZE = 200
TEST_SIZE = 150
SEED = 42
MAX_ASPECT_RATIO_DIFFERENCE = 0.002

KEY_COLOR = (25, 85, 210)
VALUE_COLOR = (0, 135, 65)

ISSUE_CATEGORIES = [
    "dimension_mismatches",
    "repeated_fields",
    "invalid_value_boxes",
    "invalid_key_boxes",
    "dimension_errors",
    "empty_values",
    "invalid_field_entries",
    "invalid_labels",
    "missing_annotations",
    "parsing_errors",
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_json_with_hash(path):
    data = path.read_bytes()
    return json.loads(data.decode("utf-8-sig")), sha256_bytes(data)


def load_json(path):
    return load_json_with_hash(path)[0]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)

    temporary.replace(path)


def git_output(*args):
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_ids(ids, count, name):
    if not isinstance(ids, list) or len(ids) != count:
        raise ValueError(f"{name} must contain exactly {count} IDs")

    if not all(
        isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_-]+", item)
        for item in ids
    ):
        raise ValueError(f"{name} contains invalid document IDs")

    if len(set(ids)) != count:
        raise ValueError(f"{name} contains duplicate document IDs")

    return set(ids)


def load_inputs():
    split, split_hash = load_json_with_hash(SPLIT_PATH)
    validation = load_json(SPLIT_VALIDATION_PATH)

    if split_hash != validation["split_sha256"]:
        raise ValueError("Frozen dataset split checksum mismatch")

    development = split["development"]
    dev_ids = validate_ids(development, DEV_SIZE, "Development split")
    test_ids = validate_ids(split["test"], TEST_SIZE, "Test split")

    if dev_ids & test_ids:
        raise ValueError("Development and test IDs overlap")

    metadata_records, metadata_hash = load_json_with_hash(METADATA_PATH)

    if not isinstance(metadata_records, list) or not all(
        isinstance(item, dict) for item in metadata_records
    ):
        raise ValueError("Invalid image metadata structure")

    metadata_ids = validate_ids(
        [item.get("document_id") for item in metadata_records],
        DEV_SIZE + TEST_SIZE,
        "Image metadata",
    )

    if dev_ids | test_ids != metadata_ids:
        raise ValueError("Frozen split does not cover all image metadata IDs")

    analysis, analysis_hash = load_json_with_hash(ANALYSIS_PATH)

    if (
        analysis.get("dataset_split") != "development"
        or analysis.get("test_annotations_accessed") is not False
        or analysis.get("expected_documents") != DEV_SIZE
    ):
        raise ValueError("Analysis report has invalid development provenance")

    analysis_provenance = analysis.get("provenance") or {}
    analysis_split_hash = (
        analysis_provenance.get("split_sha256") or analysis.get("split_sha256")
    )

    if analysis_split_hash != split_hash:
        raise ValueError(
            "Analysis split checksum missing or different. "
            "Regenerate the development annotation analysis first."
        )

    committed_metadata_hash = (
        analysis_provenance.get("metadata_sha256")
        or analysis_provenance.get("image_metadata_sha256")
        or analysis.get("metadata_sha256")
        or analysis.get("image_metadata_sha256")
    )

    if committed_metadata_hash and committed_metadata_hash != metadata_hash:
        raise ValueError("Image metadata changed after annotation analysis")

    if "document_statistics" in analysis:
        documents = analysis["document_statistics"]

        if not isinstance(documents, list) or not all(
            isinstance(item, dict) for item in documents
        ):
            raise ValueError("Invalid document statistics")

        checked_ids = validate_ids(
            [item.get("document_id") for item in documents],
            DEV_SIZE,
            "Annotation analysis",
        )

        if checked_ids != dev_ids:
            raise ValueError("Analysis document IDs do not match the frozen split")

    metadata = {item["document_id"]: item for item in metadata_records}

    provenance = {
        "split_sha256": split_hash,
        "analysis_sha256": analysis_hash,
        "image_metadata_sha256": metadata_hash,
        "analysis_git_commit": analysis_provenance.get("git_commit"),
        "git_commit": git_output("rev-parse", "HEAD"),
        "split_git_commit": git_output(
            "log", "-1", "--format=%H", "--", SPLIT_PATH.relative_to(ROOT).as_posix()
        ),
        "python_version": platform.python_version(),
        "pillow_version": PIL.__version__,
    }

    return development, metadata, analysis, provenance


def positive_integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected positive integer")

    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        raise ValueError("Expected finite integer")

    if value <= 0:
        raise ValueError("Expected positive integer")

    return int(value)


def parse_image_dimensions(raw):
    dimensions = ast.literal_eval(raw) if isinstance(raw, str) else raw

    if not isinstance(dimensions, (list, tuple)) or len(dimensions) < 2:
        raise ValueError("Invalid image_dims structure")

    return positive_integer(dimensions[1]), positive_integer(dimensions[0])


def validate_bbox(bbox, width, height):
    if not isinstance(bbox, dict):
        return "missing_or_invalid_bbox"

    keys = ("xmin", "ymin", "xmax", "ymax")

    if not all(key in bbox for key in keys):
        return "missing_coordinates"

    coordinates = [bbox[key] for key in keys]

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (not isinstance(value, float) or math.isfinite(value))
        for value in coordinates
    ):
        return "non_numeric_or_non_finite_coordinates"

    xmin, ymin, xmax, ymax = coordinates

    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
        if xmin >= xmax or ymin >= ymax:
            return "invalid_bbox_geometry"
        return "bbox_out_of_bounds"

    return None


def calculate_scale(original_width, original_height, rendered_width, rendered_height):
    for dimension in (original_width, original_height, rendered_width, rendered_height):
        positive_integer(dimension)

    scale_x = rendered_width / original_width
    scale_y = rendered_height / original_height

    aspect_difference = abs(scale_x / scale_y - 1)

    if aspect_difference > MAX_ASPECT_RATIO_DIFFERENCE:
        raise ValueError(
            f"Aspect ratio difference {aspect_difference:.4%} exceeds "
            f"{MAX_ASPECT_RATIO_DIFFERENCE:.4%}; possible crop, rotation or wrong page"
        )

    return scale_x, scale_y, aspect_difference


def transform_bbox(bbox, original_width, original_height, rendered_width,
                   rendered_height, scale_x, scale_y):
    error = validate_bbox(bbox, original_width, original_height)

    if error:
        raise ValueError(error)

    coordinates = [
        bbox["xmin"] * scale_x,
        bbox["ymin"] * scale_y,
        bbox["xmax"] * scale_x,
        bbox["ymax"] * scale_y,
    ]

    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Non-finite transformed coordinates")

    xmin, ymin, xmax, ymax = coordinates

    if not (
        0 <= xmin < xmax <= rendered_width + 1e-8
        and 0 <= ymin < ymax <= rendered_height + 1e-8
    ):
        raise ValueError("Transformed bounding box outside rendered image")

    coordinates[2] = min(xmax, rendered_width)
    coordinates[3] = min(ymax, rendered_height)

    if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
        raise ValueError("Degenerate transformed bounding box")

    return coordinates


def issue_groups(development_ids, analysis):
    development_set = set(development_ids)
    groups = {category: set() for category in ISSUE_CATEGORIES}

    def add(category, item):
        document_id = item if isinstance(item, str) else item.get("document_id")

        if not isinstance(document_id, str) or document_id not in development_set:
            raise ValueError(f"Analysis contains an ID outside development: {document_id}")

        groups[category].add(document_id)

    for category in ISSUE_CATEGORIES:
        items = analysis.get(category, [])

        if not isinstance(items, list):
            raise ValueError(f"Invalid analysis category: {category}")

        for item in items:
            if not isinstance(item, (str, dict)):
                raise ValueError(f"Invalid item in {category}")
            add(category, item)

    invalid_bboxes = analysis.get("invalid_bboxes", [])
    if not isinstance(invalid_bboxes, list):
        raise ValueError("Invalid invalid_bboxes category")

    for item in invalid_bboxes:
        if not isinstance(item, dict):
            raise ValueError("Invalid bounding-box issue record")

        category = (
            "invalid_key_boxes" if item.get("component") == "key"
            else "invalid_value_boxes"
        )
        add(category, item)

    return groups


def select_documents(development_ids, groups, sample_count, seed):
    if not 1 <= sample_count <= len(development_ids):
        raise ValueError("Invalid sample count")

    generator = random.Random(seed)
    selected = []
    selection_reason = {}

    def add(document_id, reason):
        if document_id not in selection_reason and len(selected) < sample_count:
            selected.append(document_id)
            selection_reason[document_id] = reason

    known_issues = set().union(*groups.values())
    routine = sorted(set(development_ids) - known_issues)

    if routine and (sample_count > 1 or not known_issues):
        add(generator.choice(routine), "no_known_quality_issue")

    for category in ISSUE_CATEGORIES:
        if len(selected) >= sample_count:
            break

        if groups[category].intersection(selected):
            continue

        candidates = sorted(groups[category] - set(selected))

        if candidates:
            add(generator.choice(candidates), category)

    if len(selected) < sample_count:
        remaining = sorted(set(development_ids) - set(selected))

        for document_id in generator.sample(remaining, sample_count - len(selected)):
            add(document_id, "seeded_random_fill")

    return selected, selection_reason


def resolve_annotation_page(annotation, fields):
    explicit_pages = set()

    if annotation.get("page_number") is not None:
        explicit_pages.add(positive_integer(annotation["page_number"]))

    for item in fields:
        if not isinstance(item, dict):
            continue

        for entry in (item, item.get("key"), item.get("value")):
            if isinstance(entry, dict) and entry.get("page_number") is not None:
                explicit_pages.add(positive_integer(entry["page_number"]))

    if len(explicit_pages) > 1:
        raise ValueError("Mixed-page annotation requires page-specific image dimensions")

    if explicit_pages:
        return next(iter(explicit_pages)), "explicit_one_based_page_number"

    return 1, "first_page_assumption"


def rendered_page_info(metadata, page_number):
    pages = metadata.get("pages")

    if not isinstance(pages, list) or not all(isinstance(page, dict) for page in pages):
        raise ValueError("Rendered page metadata is invalid")

    matches = [
        page for index, page in enumerate(pages, 1)
        if positive_integer(page.get("page_number", index)) == page_number
    ]

    if len(matches) != 1:
        raise ValueError(f"Expected exactly one metadata entry for page {page_number}")

    return matches[0]


def get_font():
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, 18)
        except OSError:
            continue

    return ImageFont.load_default()


def draw_overlay(image, records):
    draw = ImageDraw.Draw(image)
    font = get_font()
    occupied_labels = []

    drawable = [record for record in records if record["status"] == "drawn"]

    for record in drawable:
        xmin, ymin, xmax, ymax = record["transformed_bbox"]

        drawing_box = (
            max(0, math.floor(xmin)),
            max(0, math.floor(ymin)),
            min(image.width - 1, math.ceil(xmax) - 1),
            min(image.height - 1, math.ceil(ymax) - 1),
        )

        color = KEY_COLOR if record["component"] == "key" else VALUE_COLOR
        draw.rectangle(drawing_box, outline=color, width=3)

    protected_boxes = [record["transformed_bbox"] for record in drawable]

    for record in drawable:
        xmin, ymin, xmax, ymax = record["transformed_bbox"]
        color = KEY_COLOR if record["component"] == "key" else VALUE_COLOR

        label = record["display_id"]

        if record["component"] == "value":
            clean_label = re.sub(r"[^\x20-\x7e]", "?", record["field_name"])
            label += " " + clean_label[:32]

        while len(label) > len(record["display_id"]) and (
            draw.textbbox((0, 0), label, font=font)[2] + 8 > image.width
        ):
            label = label[:-1]

        record["display_label"] = label

        bounds = draw.textbbox((0, 0), label, font=font)
        label_width = min(image.width, bounds[2] - bounds[0] + 8)
        label_height = min(image.height, bounds[3] - bounds[1] + 8)

        positions = [
            (xmin, ymin - label_height - 2),
            (xmin, ymax + 2),
            (xmax + 2, ymin),
            (xmin - label_width - 2, ymin),
            (xmin, ymin),
        ]

        candidates = []

        for x, y in positions:
            left = max(0, min(int(x), image.width - label_width))
            top = max(0, min(int(y), image.height - label_height))
            rect = (left, top, left + label_width, top + label_height)

            overlap = sum(
                max(0, min(rect[2], previous[2]) - max(rect[0], previous[0]))
                * max(0, min(rect[3], previous[3]) - max(rect[1], previous[1]))
                for previous in occupied_labels
            )
            text_overlap = sum(
                max(0, min(rect[2], box[2]) - max(rect[0], box[0]))
                * max(0, min(rect[3], box[3]) - max(rect[1], box[1]))
                for box in protected_boxes
            )
            candidates.append(((text_overlap, overlap), rect))

        _, rect = min(candidates, key=lambda item: item[0])
        occupied_labels.append(rect)

        draw.rectangle(
            (rect[0], rect[1], rect[2] - 1, rect[3] - 1),
            fill=color,
        )
        draw.text(
            (rect[0] + 4 - bounds[0], rect[1] + 4 - bounds[1]),
            label, font=font, fill="white",
        )


def verify_document(document_id, metadata, development_set):
    if document_id not in development_set:
        raise ValueError("Only development documents may be opened")

    result = {
        "document_id": document_id,
        "overlay_generated": False,
        "key_boxes_drawn": 0,
        "value_boxes_drawn": 0,
        "skipped_key_boxes": 0,
        "skipped_value_boxes": 0,
        "box_issues": [],
        "box_records": [],
        "visual_alignment_verified": None,
        "coordinate_mapping_verified": None,
        "review_notes": "",
    }

    try:
        annotation_path = ANNOTATION_DIR / f"{document_id}.json"
        annotation, annotation_hash = load_json_with_hash(annotation_path)
        result["annotation_sha256"] = annotation_hash

        if not isinstance(annotation, dict) or not isinstance(annotation.get("Fields"), list):
            raise ValueError("Annotation must contain a Fields list")

        fields = annotation["Fields"]
        original_width, original_height = parse_image_dimensions(annotation.get("image_dims"))
        result["annotation_dimensions"] = [original_width, original_height]
        result["field_entry_count"] = len(fields)

        page_number, page_basis = resolve_annotation_page(annotation, fields)
        page_info = rendered_page_info(metadata, page_number)

        image_path = IMAGE_DIR / document_id / f"page_{page_number:03d}.png"

        result["page_number"] = page_number
        result["page_mapping_basis"] = page_basis
        result["page_identity_requires_confirmation"] = (
            page_basis == "first_page_assumption"
            and len(metadata["pages"]) > 1
        )
        result["image_path"] = image_path.relative_to(ROOT).as_posix()
        result["rendered_rotation"] = page_info.get("rotation")

        image_bytes = image_path.read_bytes()
        result["rendered_image_sha256"] = sha256_bytes(image_bytes)

        with Image.open(BytesIO(image_bytes)) as source:
            image = source.convert("RGB")

        width, height = image.size
        result["rendered_dimensions"] = [width, height]

        metadata_dimensions = [
            positive_integer(page_info["image_width"]),
            positive_integer(page_info["image_height"]),
        ]

        if [width, height] != metadata_dimensions:
            raise ValueError("Actual rendered image dimensions differ from saved metadata")

        scale_x, scale_y, aspect_difference = calculate_scale(
            original_width, original_height, width, height
        )

        dimensions_match = (original_width, original_height) == (width, height)

        result.update({
            "dimensions_match": dimensions_match,
            "coordinate_transformation": (
                "identity" if dimensions_match else "proportional_scaling"
            ),
            "scale_x": scale_x,
            "scale_y": scale_y,
            "aspect_ratio_difference_percentage": round(aspect_difference * 100, 6),
            "coordinate_mapping_verified": None,
        })

        for index, item in enumerate(fields):
            item_valid = isinstance(item, dict)
            value = item.get("value") if item_valid else None

            label = str(value.get("label", "VALUE")) if isinstance(value, dict) else "UNKNOWN"

            for component, prefix in (("key", "K"), ("value", "V")):
                record = {
                    "annotation_index": index,
                    "component": component,
                    "field_name": label,
                    "display_id": f"{prefix}{index + 1:03d}",
                    "status": "skipped",
                }

                try:
                    entry = item.get(component) if item_valid else None

                    if not isinstance(entry, dict):
                        raise ValueError("Missing or malformed annotation component")

                    bbox = entry.get("bbox")

                    transformed = transform_bbox(
                        bbox, original_width, original_height, width, height,
                        scale_x, scale_y
                    )

                    record["original_bbox"] = [
                        bbox[name] for name in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    record["transformed_bbox"] = transformed
                    record["status"] = "drawn"
                    result[f"{component}_boxes_drawn"] += 1

                except (ValueError, TypeError, OverflowError) as error:
                    record["reason"] = str(error)
                    result[f"skipped_{component}_boxes"] += 1
                    result["box_issues"].append({
                        "annotation_index": index,
                        "field_name": label,
                        "component": component,
                        "reason": str(error),
                    })

                result["box_records"].append(record)

        draw_overlay(image, result["box_records"])

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        filename = (
            f"{document_id}_overlay.png" if page_number == 1
            else f"{document_id}_page_{page_number:03d}_overlay.png"
        )

        output_path = OUTPUT_DIR / filename
        temporary = output_path.with_suffix(".tmp.png")

        try:
            image.save(temporary, format="PNG")
            temporary.replace(output_path)
        finally:
            if temporary.exists():
                temporary.unlink()

        result.update({
            "overlay_generated": True,
            "output_path": output_path.relative_to(ROOT).as_posix(),
            "overlay_sha256": sha256_bytes(output_path.read_bytes()),
        })

        if result["value_boxes_drawn"] == 0:
            result["review_warning"] = "No value boxes available to verify"

    except (OSError, ValueError, TypeError, SyntaxError, KeyError, OverflowError) as error:
        result["error"] = str(error)

    return result


def protect_existing_evidence(selected_ids, overwrite_unreviewed):
    tracked_overlays = {}

    if REPORT_PATH.exists():
        existing = load_json(REPORT_PATH)

        reviewed = (
            existing.get("manual_visual_verification_completed") is True
            or existing.get("visual_alignment_passed") is not None
            or bool(str(existing.get("review_notes") or "").strip())
        )

        reviewed = reviewed or any(
            item.get("visual_alignment_verified") is not None
            or item.get("coordinate_mapping_verified") is not None
            or bool(str(item.get("review_notes") or "").strip())
            for item in existing.get("results", [])
        )

        if reviewed:
            raise ValueError("Manual review exists. Archive the report and overlays before rerunning.")

        if not overwrite_unreviewed:
            raise ValueError(
                "Alignment report already exists. Use --overwrite-unreviewed "
                "only to regenerate unreviewed evidence."
            )

        if set(existing.get("selected_documents", [])) != set(selected_ids):
            raise ValueError("Selected documents changed. Archive existing evidence before rerunning.")

        for item in existing.get("results", []):
            if not item.get("overlay_generated"):
                continue
            doc_id = item["document_id"]
            if doc_id not in selected_ids:
                raise ValueError("Unexpected document in existing evidence")
            annotation_path = ANNOTATION_DIR / f"{doc_id}.json"
            image_path = IMAGE_DIR / doc_id / f"page_{positive_integer(item['page_number']):03d}.png"
            if (sha256_bytes(annotation_path.read_bytes()) != item.get("annotation_sha256")
                    or sha256_bytes(image_path.read_bytes()) != item.get("rendered_image_sha256")):
                raise ValueError("Source evidence changed. Archive existing evidence before rerunning.")

        tracked_overlays = {
            item["output_path"]: item.get("overlay_sha256")
            for item in existing.get("results", [])
            if item.get("overlay_generated") and item.get("output_path")
        }

    for document_id in selected_ids:
        paths = (
            [OUTPUT_DIR / f"{document_id}_overlay.png"]
            + list(OUTPUT_DIR.glob(f"{document_id}_page_*_overlay.png"))
        )

        for path in paths:
            if not path.exists():
                continue

            relative_path = path.relative_to(ROOT).as_posix()
            expected_hash = tracked_overlays.get(relative_path)

            if (
                not overwrite_unreviewed
                or not expected_hash
                or sha256_bytes(path.read_bytes()) != expected_hash
            ):
                raise ValueError(
                    f"Existing overlay for {document_id} is untracked or modified. "
                    "Archive it before rerunning."
                )


def main():
    parser = argparse.ArgumentParser(description="Development annotation alignment review")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--samples", type=int)
    selection.add_argument("--document-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite-unreviewed", action="store_true")

    args = parser.parse_args()

    development_ids, metadata, analysis, provenance = load_inputs()
    development_set = set(development_ids)
    groups = issue_groups(development_ids, analysis)

    if args.document_id:
        selected = list(dict.fromkeys(args.document_id))

        if not set(selected).issubset(development_set):
            raise ValueError("Only development documents may be inspected")

        reasons = {document_id: "explicit_document" for document_id in selected}
        method = "explicit_documents"
    else:
        sample_count = 10 if args.samples is None else args.samples
        selected, reasons = select_documents(
            development_ids, groups, sample_count, args.seed
        )
        method = "issue_coverage_plus_seeded_random_sample"

    protect_existing_evidence(selected, args.overwrite_unreviewed)

    if analysis.get("analysis_successful") is not True:
        print("WARNING: Development annotation analysis is incomplete.")

    results = []

    print("\nBOUNDING BOX ALIGNMENT VERIFICATION")
    print("=" * 80)

    for index, document_id in enumerate(selected, 1):
        result = verify_document(document_id, metadata[document_id], development_set)

        result["selection_reason"] = reasons[document_id]
        result["known_quality_issues"] = [
            category for category, ids in groups.items() if document_id in ids
        ]

        results.append(result)

        if result["overlay_generated"]:
            print(
                f"{index:02d}. {document_id} | page {result['page_number']} | "
                f"{result['coordinate_transformation']} | "
                f"Keys: {result['key_boxes_drawn']} | Values: {result['value_boxes_drawn']} | "
                f"Skipped: {result['skipped_key_boxes'] + result['skipped_value_boxes']}"
            )
        else:
            print(f"{index:02d}. {document_id} | ERROR: {result.get('error')}")

    generated = [item for item in results if item["overlay_generated"]]
    errors = [
        {"document_id": item["document_id"], "error": item.get("error", "Overlay not generated")}
        for item in results if not item["overlay_generated"]
    ]

    skipped_keys = sum(item["skipped_key_boxes"] for item in results)
    skipped_values = sum(item["skipped_value_boxes"] for item in results)
    empty_overlays = [
        item["document_id"] for item in generated if item["value_boxes_drawn"] == 0
    ]

    incomplete_analysis = analysis.get("analysis_successful") is not True
    automated_checks_passed = not (
        errors or skipped_values or empty_overlays or incomplete_analysis
    )

    report = {
        "dataset_split": "development",
        "test_annotations_accessed": False,
        "provenance": provenance,
        "analysis_successful": not incomplete_analysis,
        "sample_seed": args.seed,
        "sample_selection": method,
        "selected_documents": selected,
        "sample_count": len(selected),
        "selection_issue_coverage": {
            category: {
                "development_documents": len(ids),
                "selected_documents": len(ids.intersection(selected)),
            }
            for category, ids in groups.items()
        },
        "overlays_generated": len(generated),
        "matching_dimension_documents": sum(
            item["coordinate_transformation"] == "identity" for item in generated
        ),
        "scaled_documents": sum(
            item["coordinate_transformation"] == "proportional_scaling" for item in generated
        ),
        "maximum_aspect_ratio_difference": MAX_ASPECT_RATIO_DIFFERENCE,
        "skipped_key_boxes": skipped_keys,
        "skipped_value_boxes": skipped_values,
        "overlays_without_value_boxes": empty_overlays,
        "error_count": len(errors),
        "errors": errors,
        "results": results,
        "automated_checks_passed": automated_checks_passed,
        "automated_value_box_checks_passed": automated_checks_passed,
        "all_drawable_key_and_value_boxes_valid": not (errors or skipped_keys or skipped_values or empty_overlays),
        "automated_check_definition": "All selected overlays generated, at least one valid value box per overlay, no skipped value boxes, complete development analysis. Key issues are reported separately.",
        "manual_visual_verification_completed": False,
        "visual_alignment_passed": None,
        "coordinate_convention": "Continuous [xmin, ymin, xmax, ymax] in page-image pixels",
        "transformation_assumption": (
            "Same uncropped, unrotated source page; independent x/y scaling "
            "is accepted only for approximately equal aspect ratios."
        ),
        "review_requirement": (
            "Inspect every overlay, verify page identity and box alignment, "
            "record visual_alignment_verified, coordinate_mapping_verified and "
            "review_notes for each sample. "
            "Successful scaling or overlay generation alone is not validation."
        ),
    }

    save_json(REPORT_PATH, report)

    print("\nALIGNMENT VERIFICATION SUMMARY")
    print(f"Selected documents: {len(selected)}")
    print(f"Overlays generated: {len(generated)}")
    print(f"Scaled documents: {report['scaled_documents']}")
    print(f"Skipped key boxes: {skipped_keys}")
    print(f"Skipped value boxes: {skipped_values}")
    print(f"Errors: {len(errors)}")
    print(f"Overlays without value boxes: {len(empty_overlays)}")
    print("Test annotations accessed: False")
    print(f"Report saved to: {REPORT_PATH}")
    print(f"Overlay directory: {OUTPUT_DIR}")
    print("Manual visual verification is still required.")

    if skipped_keys:
        print("WARNING: Invalid key boxes are recorded; inspect value boxes separately.")

    if not automated_checks_passed:
        raise SystemExit("Alignment evidence requires investigation; review the saved report.")


if __name__ == "__main__":
    main()
