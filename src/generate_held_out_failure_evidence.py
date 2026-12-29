
"""Generate retrospective visual evidence for held-out failures.

Reads finalized matching reports, existing invoice images,
cached OCR results and extraction diagnostics.

Does not rerun OCR, change predictions, modify source images,
or access original annotation files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from held_out_evaluation_guard import HeldOutEvaluationGuard

from analyze_held_out_failures import (
    load_matching_documents,
    verify_comparable_ground_truth,
)

from compare_held_out import load_verified_inputs


ROOT = Path(__file__).resolve().parents[1]

REPORT_ROOT = ROOT / "reports/failure_analysis"

EVIDENCE_ROOT = ROOT / "evidence/held_out_failures"

IMAGE_ROOT = ROOT / "data/images"

OCR_ROOT = ROOT / "artifacts/ocr_cache/test"

DIAGNOSTIC_ROOT = (
    ROOT
    / "artifacts/predictions/held_out"
    / "held_out_inference_v1/improved/diagnostics"
)

SOURCES = ("control", "sparse_text")

EXPECTED_CASE_COUNT = 12

COLORS = {
    "ground_truth": "#15803d",
    "baseline": "#d97706",
    "improved": "#2563eb",
    "failure": "#dc2626",
}

MAX_DISPLAY_WIDTH = 1800

MAX_DISPLAY_HEIGHT = 2400


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, payload):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def validate_run_id(run_id):

    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        f"Invalid run ID: {run_id}",
    )


def load_protected_json(path, protected):

    require(
        path.is_file(),
        f"Missing required file: {path}",
    )

    fingerprint = sha256_file(path)

    payload = load_json(path)

    require(
        sha256_file(path) == fingerprint,
        f"Input changed during loading: {path}",
    )

    protected[path] = fingerprint

    return payload


def verify_protected_inputs(protected):

    for path, expected_hash in protected.items():

        require(
            sha256_file(path) == expected_hash,
            f"Protected input changed: {path}",
        )


# ============================================================
# Analysis input validation
# ============================================================


def load_analysis_cases(analysis_run_id, protected):

    root = REPORT_ROOT / analysis_run_id

    summary = load_protected_json(
        root / "summary.json",
        protected,
    )

    require(
        summary["analysis_completed"] is True,
        "Quantitative analysis is incomplete.",
    )

    require(
        summary["dataset_split"] == "test",
        "Unexpected analysis dataset split.",
    )

    require(
        summary["selected_case_count"]
        == EXPECTED_CASE_COUNT,
        "Unexpected selected case count.",
    )

    require(
        summary["prediction_tuning_performed"] is False,
        "Prediction tuning detected.",
    )

    require(
        summary["run_id"] == analysis_run_id,
        "Analysis run identity mismatch.",
    )

    for filename, expected_hash in (
        summary["output_sha256"].items()
    ):

        require(
            Path(filename).name == filename,
            "Invalid analysis artifact filename.",
        )

        path = root / filename

        require(
            sha256_file(path) == expected_hash,
            f"Analysis artifact changed: {filename}",
        )

        protected[path] = expected_hash

    cases = load_protected_json(
        root / "selected_failure_cases.json",
        protected,
    )

    require(
        len(cases) == EXPECTED_CASE_COUNT,
        "Invalid qualitative case count.",
    )

    case_ids = [
        case["case_id"]
        for case in cases
    ]

    require(
        case_ids == [
            f"HOF-{index:03d}"
            for index in range(1, 13)
        ],
        "Unexpected qualitative case identities.",
    )

    groups = {
        (
            case["document_id"],
            case["field_name"],
        )
        for case in cases
    }

    require(
        len(groups) == EXPECTED_CASE_COUNT,
        "Duplicate qualitative document-field groups.",
    )

    return cases


def validate_case(case, improved_document):

    field = case["field_name"]

    group = improved_document["fields"][field]

    index = case["occurrence_index"]

    require(
        type(index) is int and index >= 0,
        "Invalid selected occurrence index.",
    )

    joint = group["results"]["joint"]

    if case["error_type"] == "false_negative":

        require(
            index in joint[
                "unmatched_ground_truth_indices"
            ],
            "Selected ground truth is not a joint failure.",
        )

        occurrence = group["ground_truth"][index]

    elif case["error_type"] == "false_positive":

        require(
            index in joint[
                "unmatched_prediction_indices"
            ],
            "Selected prediction is not a joint failure.",
        )

        occurrence = group["predictions"][index]

    else:

        raise RuntimeError(
            "Unknown selected failure type."
        )

    require(
        occurrence["raw_text"] == case["raw_text"],
        "Selected occurrence text mismatch.",
    )

    require(
        occurrence["bbox"] == case["bbox"],
        "Selected occurrence bounding-box mismatch.",
    )

    return occurrence


# ============================================================
# Bounding-box utilities
# ============================================================


def bbox_tuple(bbox):

    require(
        isinstance(bbox, dict),
        "Bounding box must be a dictionary.",
    )

    coordinates = tuple(
        float(bbox[key])
        for key in (
            "xmin",
            "ymin",
            "xmax",
            "ymax",
        )
    )

    require(
        all(math.isfinite(value) for value in coordinates),
        "Non-finite bounding-box coordinate.",
    )

    x1, y1, x2, y2 = coordinates

    require(
        x2 > x1 and y2 > y1,
        "Invalid bounding-box extent.",
    )

    return coordinates


def bbox_iou(first, second):

    ax1, ay1, ax2, ay2 = bbox_tuple(first)

    bx1, by1, bx2, by2 = bbox_tuple(second)

    intersection = (
        max(0.0, min(ax2, bx2) - max(ax1, bx1))
        * max(0.0, min(ay2, by2) - max(ay1, by1))
    )

    area_a = (ax2 - ax1) * (ay2 - ay1)

    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union else 0.0


def bbox_distance(first, second):

    ax1, ay1, ax2, ay2 = bbox_tuple(first)

    bx1, by1, bx2, by2 = bbox_tuple(second)

    horizontal = max(
        0.0,
        ax1 - bx2,
        bx1 - ax2,
    )

    vertical = max(
        0.0,
        ay1 - by2,
        by1 - ay2,
    )

    return math.hypot(horizontal, vertical)


def collect_boxes(case, baseline_group, improved_group):

    boxes = []

    for index, occurrence in enumerate(
        improved_group["ground_truth"]
    ):

        boxes.append({
            "role": "ground_truth",
            "label": f"GT{index + 1}",
            "raw_text": occurrence["raw_text"],
            "bbox": occurrence["bbox"],
        })

    for method, group in (
        ("baseline", baseline_group),
        ("improved", improved_group),
    ):

        prefix = "B" if method == "baseline" else "I"

        for index, occurrence in enumerate(
            group["predictions"]
        ):

            boxes.append({
                "role": method,
                "label": f"{prefix}{index + 1}",
                "raw_text": occurrence["raw_text"],
                "bbox": occurrence["bbox"],
            })

    boxes.append({
        "role": "failure",
        "label": "TARGET",
        "raw_text": case["raw_text"],
        "bbox": case["bbox"],
    })

    return boxes


# ============================================================
# Existing OCR and diagnostic loading
# ============================================================


def load_cached_ocr(
    document_id,
    source,
    image_size,
    protected,
):

    require(
        source in SOURCES,
        f"Unsupported OCR source: {source}",
    )

    cache_directory = (
        OCR_ROOT
        / source
        / document_id
        / "page_001"
    )

    files = sorted(
        cache_directory.glob("*.json")
    )

    require(
        len(files) == 1,
        f"Expected one OCR cache: {document_id}/{source}",
    )

    path = files[0]

    payload = load_protected_json(
        path,
        protected,
    )

    result = payload["result"]

    require(
        result["document_id"] == document_id,
        "OCR document identity mismatch.",
    )

    require(
        result["dataset_split"] == "test",
        "OCR dataset split mismatch.",
    )

    require(
        result["page_number"] == 1,
        "Unexpected OCR page number.",
    )

    require(
        result["ocr_completed"] is True,
        "Incomplete cached OCR.",
    )

    require(
        (
            result["image_width"],
            result["image_height"],
        ) == image_size,
        "OCR and invoice image dimensions differ.",
    )

    require(
        result["word_count"] == len(result["words"]),
        "OCR token accounting mismatch.",
    )

    return path, result


def load_diagnostics(document_id, protected):

    path = DIAGNOSTIC_ROOT / f"{document_id}.json"

    payload = load_protected_json(
        path,
        protected,
    )

    require(
        payload["document_id"] == document_id,
        "Diagnostic document identity mismatch.",
    )

    require(
        payload["dataset_split"] == "test",
        "Diagnostic split mismatch.",
    )

    require(
        payload["method"] == "improved",
        "Unexpected diagnostic method.",
    )

    require(
        payload["ground_truth_used"] is False,
        "Ground truth used during inference.",
    )

    require(
        isinstance(payload["extraction"], dict),
        "Missing extraction diagnostics.",
    )

    return payload


def nearby_tokens(words, bbox, limit=40):

    _, y1, _, y2 = bbox_tuple(bbox)

    height = y2 - y1

    radius = max(
        100.0,
        height * 3.0,
    )

    candidates = []

    for word in words:

        distance = bbox_distance(
            word["bbox"],
            bbox,
        )

        if distance <= radius:

            candidates.append({
                **word,
                "distance_to_region": round(
                    distance, 4
                ),
                "region_iou": round(
                    bbox_iou(word["bbox"], bbox),
                    6,
                ),
            })

    candidates.sort(
        key=lambda word: (
            word["distance_to_region"],
            word["bbox"]["ymin"],
            word["bbox"]["xmin"],
            word["token_id"],
        )
    )

    return candidates[:limit]


def field_candidates(diagnostics, field):

    extraction = diagnostics["extraction"]

    return {
        "field_policy": extraction.get(
            "field_policy", {}
        ).get(field),
        "selected": [
            candidate
            for candidate in extraction.get(
                "selected_candidates", []
            )
            if candidate["field_name"] == field
        ],
        "rejected": [
            candidate
            for candidate in extraction.get(
                "rejected_candidates", []
            )
            if candidate["field_name"] == field
        ],
    }


def build_pairwise_ious(group):

    rows = []

    for prediction_index, prediction in enumerate(
        group["predictions"]
    ):

        for ground_truth_index, ground_truth in enumerate(
            group["ground_truth"]
        ):

            rows.append({
                "prediction_index": prediction_index,
                "ground_truth_index": ground_truth_index,
                "prediction_text": prediction["raw_text"],
                "ground_truth_text": ground_truth["raw_text"],
                "iou": round(
                    bbox_iou(
                        prediction["bbox"],
                        ground_truth["bbox"],
                    ),
                    8,
                ),
            })

    return rows


# ============================================================
# Visual evidence
# ============================================================


def load_font(size, bold=False):

    candidates = (
        (
            "C:/Windows/Fonts/arialbd.ttf",
            "DejaVuSans-Bold.ttf",
        )
        if bold
        else (
            "C:/Windows/Fonts/arial.ttf",
            "DejaVuSans.ttf",
        )
    )

    for candidate in candidates:

        try:

            return ImageFont.truetype(
                candidate,
                size,
            )

        except OSError:

            continue

    return ImageFont.load_default()


def scaled_bbox(bbox, scale_x, scale_y, offset_y):

    x1, y1, x2, y2 = bbox_tuple(bbox)

    return (
        round(x1 * scale_x),
        round(y1 * scale_y) + offset_y,
        round(x2 * scale_x),
        round(y2 * scale_y) + offset_y,
    )


def draw_dashed_rectangle(
    draw,
    rectangle,
    color,
    width=4,
    dash=12,
):

    x1, y1, x2, y2 = rectangle

    for x in range(x1, x2, dash * 2):

        end = min(x + dash, x2)

        draw.line(
            (x, y1, end, y1),
            fill=color,
            width=width,
        )

        draw.line(
            (x, y2, end, y2),
            fill=color,
            width=width,
        )

    for y in range(y1, y2, dash * 2):

        end = min(y + dash, y2)

        draw.line(
            (x1, y, x1, end),
            fill=color,
            width=width,
        )

        draw.line(
            (x2, y, x2, end),
            fill=color,
            width=width,
        )


def draw_label(
    draw,
    label,
    x,
    y,
    color,
    font,
    canvas_width,
):

    bounds = draw.textbbox(
        (0, 0),
        label,
        font=font,
    )

    width = bounds[2] - bounds[0] + 12

    height = bounds[3] - bounds[1] + 10

    x = max(
        0,
        min(x, canvas_width - width),
    )

    y = max(0, y)

    draw.rectangle(
        (x, y, x + width, y + height),
        fill=color,
    )

    draw.text(
        (
            x + 6 - bounds[0],
            y + 5 - bounds[1],
        ),
        label,
        font=font,
        fill="white",
    )


def render_evidence_image(
    image_path,
    case,
    boxes,
    output_path,
):

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    original_width, original_height = image.size

    scale = min(
        1.0,
        MAX_DISPLAY_WIDTH / original_width,
        MAX_DISPLAY_HEIGHT / original_height,
    )

    display_width = max(
        1,
        round(original_width * scale),
    )

    display_height = max(
        1,
        round(original_height * scale),
    )

    resized = image.resize(
        (display_width, display_height),
        Image.Resampling.LANCZOS,
    )

    image.close()

    canvas_width = max(
        display_width,
        1000,
    )

    header_height = 180

    footer_height = 65

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            display_height
            + header_height
            + footer_height,
        ),
        "white",
    )

    canvas.paste(
        resized,
        (0, header_height),
    )

    resized.close()

    draw = ImageDraw.Draw(canvas)

    title_font = load_font(29, bold=True)

    body_font = load_font(21)

    label_font = load_font(19, bold=True)

    draw.rectangle(
        (0, 0, canvas_width, header_height - 1),
        fill="#172033",
    )

    draw.text(
        (20, 15),
        f"{case['case_id']} | {case['document_id']}",
        font=title_font,
        fill="white",
    )

    draw.text(
        (20, 57),
        (
            f"{case['field_name']} | "
            f"{case['error_type']}"
        ),
        font=body_font,
        fill="white",
    )

    draw.text(
        (20, 91),
        case["observed_category"],
        font=body_font,
        fill="#dbeafe",
    )

    legend = [
        ("ground_truth", "Ground truth"),
        ("baseline", "Baseline"),
        ("improved", "Improved"),
        ("failure", "Target failure"),
    ]

    legend_x = 20

    for role, label in legend:

        draw.rectangle(
            (
                legend_x,
                135,
                legend_x + 18,
                153,
            ),
            fill=COLORS[role],
        )

        draw.text(
            (legend_x + 25, 132),
            label,
            font=body_font,
            fill="white",
        )

        legend_x += 225

    scale_x = display_width / original_width

    scale_y = display_height / original_height

    label_positions = []

    for box in boxes:

        role = box["role"]

        rectangle = scaled_bbox(
            box["bbox"],
            scale_x,
            scale_y,
            header_height,
        )

        color = COLORS[role]

        if role == "failure":

            draw_dashed_rectangle(
                draw,
                rectangle,
                color,
                width=5,
                dash=14,
            )

        elif role == "baseline":

            draw_dashed_rectangle(
                draw,
                rectangle,
                color,
                width=3,
                dash=8,
            )

        else:

            draw.rectangle(
                rectangle,
                outline=color,
                width=4,
            )

        label_positions.append((
            box["label"],
            rectangle,
            color,
            role,
        ))

    for label, rectangle, color, role in label_positions:

        x1, y1, x2, y2 = rectangle

        if role == "ground_truth":

            label_x = x1

            label_y = max(
                header_height,
                y1 - 32,
            )

        elif role == "baseline":

            label_x = x1

            label_y = y2 + 3

        elif role == "improved":

            label_x = x2 + 4

            label_y = y1

        else:

            label_x = x2 + 4

            label_y = y2 + 4

        draw_label(
            draw,
            label,
            label_x,
            label_y,
            color,
            label_font,
            canvas_width,
        )

    footer_y = header_height + display_height

    draw.rectangle(
        (
            0,
            footer_y,
            canvas_width,
            canvas.height,
        ),
        fill="#f1f5f9",
    )

    draw.text(
        (20, footer_y + 8),
        (
            f"Original: {original_width} x "
            f"{original_height} px | "
            f"Display scale: {scale:.3f}"
        ),
        font=body_font,
        fill="#334155",
    )

    draw.text(
        (20, footer_y + 34),
        "Retrospective evidence; root cause not yet verified.",
        font=body_font,
        fill="#334155",
    )

    canvas.save(
        output_path,
        format="PNG",
        optimize=True,
    )

    canvas.close()

    return {
        "original_width": original_width,
        "original_height": original_height,
        "display_width": display_width,
        "display_height": display_height,
        "display_scale": scale,
        "header_height": header_height,
    }


# ============================================================
# Readable case report
# ============================================================


def build_case_markdown(context):

    case = context["case"]

    lines = [
        f"# {case['case_id']} — {case['field_name']}",
        "",
        f"- Document: {case['document_id']}",
        f"- Error type: {case['error_type']}",
        f"- Observed category: {case['observed_category']}",
        f"- Target text: {case['raw_text']}",
        "- Root cause: pending review",
        "",
        "## Reference and predictions",
        "",
    ]

    for label, records in (
        (
            "Ground truth",
            context["improved_group"]["ground_truth"],
        ),
        (
            "Baseline",
            context["baseline_group"]["predictions"],
        ),
        (
            "Improved",
            context["improved_group"]["predictions"],
        ),
    ):

        lines.append(f"### {label}")

        if not records:

            lines.append("- No occurrences.")

        for index, record in enumerate(records, 1):

            lines.append(
                f"- {index}: {record['raw_text']} "
                f"| bbox={record['bbox']}"
            )

        lines.append("")

    lines.extend([
        "## OCR context",
        "",
        "Nearby tokens are spatially selected, not a "
        "reconstructed reading-order transcript.",
        "",
    ])

    for source, details in context["ocr_context"].items():

        lines.append(f"### {source}")

        lines.append(
            f"- Full-page OCR words: {details['word_count']}"
        )

        lines.append("")

        for region in details["regions"]:

            lines.append(
                f"Region: {region['label']} "
                f"({region['role']})"
            )

            lines.append("")

            if not region["tokens"]:

                lines.append("- No nearby OCR tokens.")

            for word in region["tokens"]:

                lines.append(
                    f"- {word['text']} "
                    f"| confidence={word['confidence']} "
                    f"| distance={word['distance_to_region']} "
                    f"| bbox={word['bbox']}"
                )

            lines.append("")

    lines.extend([
        "## Extraction candidates",
        "",
    ])

    candidates = context["field_candidates"]

    lines.append(
        f"- Field policy: {candidates['field_policy']}"
    )

    for status in ("selected", "rejected"):

        lines.append(f"### {status}")

        if not candidates[status]:

            lines.append("- No candidates.")

        for candidate in candidates[status]:

            lines.append(
                f"- {candidate['raw_text']} "
                f"| source={candidate.get('ocr_source')} "
                f"| score={candidate.get('improved_score')} "
                f"| label={candidate.get('label')} "
                f"| relation={candidate.get('relation')} "
                f"| rejection={candidate.get('rejection_reasons')}"
            )

        lines.append("")

    lines.extend([
        "## Review questions",
        "",
        "1. Does the reference value agree with the invoice?",
        "2. Is the correct value present in cached OCR?",
        "3. Was the correct candidate generated?",
        "4. Was it rejected or assigned to another field?",
        "5. Does the predicted box cover the correct value?",
        "6. Is the observed error caused by normalization?",
        "7. Is annotation ambiguity a plausible explanation?",
        "",
        "Do not assign a root cause without supporting evidence.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# Generate one complete evidence package
# ============================================================


def generate_case(
    case,
    baseline,
    improved,
    temporary,
    protected,
):

    document_id = case["document_id"]

    field = case["field_name"]

    require(
        document_id in baseline
        and document_id in improved,
        "Selected document not in held-out matching reports.",
    )

    validate_case(
        case,
        improved[document_id],
    )

    baseline_group = baseline[
        document_id
    ]["fields"][field]

    improved_group = improved[
        document_id
    ]["fields"][field]

    image_path = (
        IMAGE_ROOT
        / document_id
        / "page_001.png"
    )

    require(
        image_path.is_file(),
        f"Missing invoice image: {image_path}",
    )

    protected[image_path] = sha256_file(
        image_path
    )

    with Image.open(image_path) as image:

        image_size = image.size

    boxes = collect_boxes(
        case,
        baseline_group,
        improved_group,
    )

    for box in boxes:

        x1, y1, x2, y2 = bbox_tuple(
            box["bbox"]
        )

        require(
            0 <= x1 < x2 <= image_size[0]
            and 0 <= y1 < y2 <= image_size[1],
            f"Bounding box outside image: {case['case_id']}",
        )

    ocr_context = {}

    for source in SOURCES:

        cache_path, result = load_cached_ocr(
            document_id,
            source,
            image_size,
            protected,
        )

        ocr_context[source] = {
            "cache_path": (
                cache_path.relative_to(ROOT).as_posix()
            ),
            "cache_sha256": protected[cache_path],
            "word_count": result["word_count"],
            "status": result["status"],
            "regions": [
                {
                    **box,
                    "tokens": nearby_tokens(
                        result["words"],
                        box["bbox"],
                    ),
                }
                for box in boxes
            ],
        }

    diagnostics = load_diagnostics(
        document_id,
        protected,
    )

    context = {
        "schema_version": "1.0",
        "case": case,
        "image_path": (
            image_path.relative_to(ROOT).as_posix()
        ),
        "image_sha256": protected[image_path],
        "image_dimensions": {
            "width": image_size[0],
            "height": image_size[1],
        },
        "baseline_group": baseline_group,
        "improved_group": improved_group,
        "baseline_pairwise_ious": (
            build_pairwise_ious(baseline_group)
        ),
        "improved_pairwise_ious": (
            build_pairwise_ious(improved_group)
        ),
        "ocr_context": ocr_context,
        "field_candidates": field_candidates(
            diagnostics,
            field,
        ),
        "root_cause_verified": False,
        "ocr_rerun": False,
        "new_annotation_access": False,
        "prediction_tuning_performed": False,
    }

    case_directory = (
        temporary / case["case_id"]
    )

    case_directory.mkdir()

    image_output = (
        case_directory / "evidence.png"
    )

    context["visualization"] = render_evidence_image(
        image_path,
        case,
        boxes,
        image_output,
    )

    save_json(
        case_directory / "context.json",
        context,
    )

    (
        case_directory / "review.md"
    ).write_text(
        build_case_markdown(context),
        encoding="utf-8",
    )

    with Image.open(image_output) as generated:

        generated.verify()

    return {
        "case_id": case["case_id"],
        "document_id": document_id,
        "field_name": field,
        "error_type": case["error_type"],
        "observed_category": case["observed_category"],
        "image": (
            f"{case['case_id']}/evidence.png"
        ),
        "context": (
            f"{case['case_id']}/context.json"
        ),
        "review": (
            f"{case['case_id']}/review.md"
        ),
        "ocr_sources": list(SOURCES),
        "root_cause_verified": False,
    }


# ============================================================
# Main evidence runner
# ============================================================


def run_evidence(analysis_run_id, run_id):

    validate_run_id(analysis_run_id)

    validate_run_id(run_id)

    output = EVIDENCE_ROOT / run_id

    require(
        not output.exists(),
        f"Evidence output already exists: {output}",
    )

    _, _, _, protected = load_verified_inputs()

    authorization = HeldOutEvaluationGuard().verify()

    expected_ids = set(
        authorization["document_ids"]
    )

    cases = load_analysis_cases(
        analysis_run_id,
        protected,
    )

    baseline = load_matching_documents(
        "baseline",
        expected_ids,
    )

    improved = load_matching_documents(
        "improved",
        expected_ids,
    )

    verify_comparable_ground_truth(
        baseline,
        improved,
    )

    EVIDENCE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=EVIDENCE_ROOT,
        )
    )

    records = []

    try:

        for case in cases:

            record = generate_case(
                case,
                baseline,
                improved,
                temporary,
                protected,
            )

            records.append(record)

            print(
                f"PASS: {record['case_id']} "
                f"{record['document_id']} "
                f"{record['field_name']}"
            )

        require(
            len(records) == EXPECTED_CASE_COUNT,
            "Evidence coverage mismatch.",
        )

        image_count = len(
            list(temporary.rglob("*.png"))
        )

        context_count = len(
            list(temporary.rglob("context.json"))
        )

        review_count = len(
            list(temporary.rglob("review.md"))
        )

        require(
            image_count
            == context_count
            == review_count
            == EXPECTED_CASE_COUNT,
            "Incomplete evidence artifacts.",
        )

        index_lines = [
            "# Held-out failure evidence",
            "",
            "Retrospective diagnostic sample of 12 cases.",
            "",
            "| Case | Document | Field | Image | Context | Review |",
            "|---|---|---|---|---|---|",
        ]

        for record in records:

            index_lines.append(
                f"| {record['case_id']} "
                f"| {record['document_id']} "
                f"| {record['field_name']} "
                f"| [Image]({record['image']}) "
                f"| [JSON]({record['context']}) "
                f"| [Review]({record['review']}) |"
            )

        index_lines.extend([
            "",
            "Root-cause verification remains pending.",
            "",
        ])

        (
            temporary / "index.md"
        ).write_text(
            "\n".join(index_lines),
            encoding="utf-8",
        )

        verify_protected_inputs(protected)

        HeldOutEvaluationGuard().verify()

        summary = {
            "schema_version": "1.0",
            "run_id": run_id,
            "analysis_run_id": analysis_run_id,
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_split": "test",
            "case_count": len(records),
            "unique_document_count": len({
                record["document_id"]
                for record in records
            }),
            "image_count": image_count,
            "context_count": context_count,
            "review_count": review_count,
            "field_distribution": dict(
                Counter(
                    record["field_name"]
                    for record in records
                )
            ),
            "ocr_sources": list(SOURCES),
            "cases": records,
            "input_sha256": {
                path.relative_to(ROOT).as_posix(): digest
                for path, digest in protected.items()
            },
            "output_sha256": {
                path.relative_to(temporary).as_posix():
                    sha256_file(path)
                for path in sorted(temporary.rglob("*"))
                if path.is_file()
            },
            "inputs_unchanged": True,
            "finalized_predictions_unchanged": True,
            "source_images_unchanged": True,
            "new_annotation_access": False,
            "ocr_rerun": False,
            "prediction_tuning_performed": False,
            "root_causes_verified": False,
            "evidence_generation_completed": True,
        }

        save_json(
            temporary / "summary.json",
            summary,
        )

        require(
            not output.exists(),
            "Evidence output appeared during execution.",
        )

        temporary.rename(output)

    except BaseException:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

        raise

    print("\nHELD-OUT FAILURE EVIDENCE")
    print("=" * 65)

    print("Cases:", len(records))

    print(
        "Unique documents:",
        summary["unique_document_count"],
    )

    print("Evidence images:", image_count)

    print("Structured contexts:", context_count)

    print("Readable review files:", review_count)

    print(
        "Protected input fingerprints:",
        len(protected),
    )

    print("\nPASS: All selected cases validated")
    print("PASS: Existing OCR cache reused")
    print("PASS: Source images unchanged")
    print("PASS: Finalized predictions unchanged")
    print("PASS: Protected inputs unchanged")
    print("PASS: No new annotation access")
    print("PASS: No OCR rerun")
    print("PASS: No prediction tuning")

    print(f"\nOutput: {output}")

    print("\nFAILURE EVIDENCE GENERATION: PASSED")

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--analysis-run-id",
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:

        run_evidence(
            args.analysis_run_id,
            args.run_id,
        )

    except Exception as exc:

        parser.exit(
            2,
            f"EVIDENCE GENERATION FAILED: {exc}\n",
        )


if __name__ == "__main__":

    main()
