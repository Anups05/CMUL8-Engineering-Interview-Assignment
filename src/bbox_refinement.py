
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import statistics

from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from image_preprocessing import load_development_ids
from normalize_fields import normalize_field


ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

AMOUNT_FIELDS = {
    "total_amount",
    "amount_due",
}

CURRENCY_SYMBOLS = {
    "$", "£", "€", "¥", "₹",
}

BOX_KEYS = (
    "xmin", "ymin", "xmax", "ymax"
)

OCR_SOURCES = {
    "control",
    "contrast",
    "sparse_text",
    "otsu",
    "adaptive",
    "sharpen",
    "uniform_text",
}


@dataclass(frozen=True)
class RefinementConfig:
    horizontal_padding_ratio: float = 0.08
    vertical_padding_ratio: float = 0.12

    maximum_padding_pixels: int = 6

    currency_maximum_gap_ratio: float = 0.50
    currency_minimum_vertical_overlap: float = 0.70

    include_currency_symbols: bool = True
    protect_neighboring_words: bool = True

    def __post_init__(self):
        for value in (
            self.horizontal_padding_ratio,
            self.vertical_padding_ratio,
            self.currency_maximum_gap_ratio,
            self.currency_minimum_vertical_overlap,
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    "Invalid refinement configuration."
                )

        if (
            not isinstance(
                self.maximum_padding_pixels, int
            )
            or self.maximum_padding_pixels < 0
        ):
            raise ValueError("Invalid maximum padding.")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def validate_bbox(
    box: dict,
    width: int,
    height: int,
) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    for key in BOX_KEYS:
        if (
            not isinstance(box[key], int)
            or isinstance(box[key], bool)
        ):
            raise ValueError(
                "Bounding-box coordinates must be integers."
            )

    if not (
        0 <= box["xmin"] < box["xmax"] <= width
        and
        0 <= box["ymin"] < box["ymax"] <= height
    ):
        raise ValueError(
            "Bounding box outside image boundaries."
        )


def bbox_area(box: dict) -> int:
    return (
        (box["xmax"] - box["xmin"])
        * (box["ymax"] - box["ymin"])
    )


def bbox_height(box: dict) -> int:
    return box["ymax"] - box["ymin"]


def intersection_area(
    first: dict,
    second: dict,
) -> int:
    width = max(
        0,
        min(first["xmax"], second["xmax"])
        - max(first["xmin"], second["xmin"]),
    )

    height = max(
        0,
        min(first["ymax"], second["ymax"])
        - max(first["ymin"], second["ymin"]),
    )

    return width * height


def bbox_iou(first: dict, second: dict) -> float:
    intersection = intersection_area(
        first, second
    )

    union = (
        bbox_area(first)
        + bbox_area(second)
        - intersection
    )

    return intersection / union if union else 0.0


def union_boxes(boxes: list[dict]) -> dict:
    if not boxes:
        raise ValueError("No bounding boxes supplied.")

    return {
        "xmin": min(box["xmin"] for box in boxes),
        "ymin": min(box["ymin"] for box in boxes),
        "xmax": max(box["xmax"] for box in boxes),
        "ymax": max(box["ymax"] for box in boxes),
    }


def vertical_overlap_ratio(
    first: dict,
    second: dict,
) -> float:
    overlap = max(
        0,
        min(first["ymax"], second["ymax"])
        - max(first["ymin"], second["ymin"]),
    )

    smaller_height = min(
        bbox_height(first),
        bbox_height(second),
    )

    return (
        overlap / smaller_height
        if smaller_height > 0
        else 0.0
    )


def line_identity(word: dict) -> tuple:
    return (
        word["page_number"],
        word["block_number"],
        word["paragraph_number"],
        word["line_number"],
    )


def build_token_index(
    ocr_result: dict,
) -> dict[int, dict]:
    if ocr_result.get("dataset_split") != "development":
        raise ValueError(
            "Only development OCR is permitted."
        )

    if ocr_result.get("page_number") != 1:
        raise ValueError("Only page 1 is supported.")

    if ocr_result.get("ocr_completed") is not True:
        raise ValueError("OCR is incomplete.")

    width = ocr_result["image_width"]
    height = ocr_result["image_height"]

    index = {}

    for word in ocr_result["words"]:
        token_id = word["token_id"]

        if token_id in index:
            raise ValueError("Duplicate OCR token ID.")

        validate_bbox(
            word["bbox"],
            width,
            height,
        )

        if word["page_number"] != 1:
            raise ValueError("Unexpected OCR word page.")

        index[token_id] = word

    return index


def get_candidate_tokens(
    candidate: dict,
    token_index: dict,
) -> list[dict]:
    token_ids = candidate["token_ids"]

    if not token_ids:
        raise ValueError("Candidate has no token IDs.")

    if len(token_ids) != len(set(token_ids)):
        raise ValueError("Duplicate candidate token IDs.")

    missing = [
        token_id
        for token_id in token_ids
        if token_id not in token_index
    ]

    if missing:
        raise ValueError(
            f"Missing OCR tokens: {missing}"
        )

    return [
        token_index[token_id]
        for token_id in token_ids
    ]


def find_currency_token(
    candidate: dict,
    selected_words: list[dict],
    token_index: dict,
    config: RefinementConfig,
) -> dict | None:
    if not config.include_currency_symbols:
        return None

    if candidate["field_name"] not in AMOUNT_FIELDS:
        return None

    if any(
        symbol in candidate["raw_text"]
        for symbol in CURRENCY_SYMBOLS
    ):
        return None

    if not selected_words:
        return None

    first_word = min(
        selected_words,
        key=lambda word: word["bbox"]["xmin"],
    )

    first_box = first_word["bbox"]

    selected_ids = {
        word["token_id"]
        for word in selected_words
    }

    median_height = statistics.median(
        bbox_height(word["bbox"])
        for word in selected_words
    )

    maximum_gap = (
        median_height
        * config.currency_maximum_gap_ratio
    )

    eligible = []

    for word in token_index.values():
        if word["token_id"] in selected_ids:
            continue

        if word["text"].strip() not in CURRENCY_SYMBOLS:
            continue

        if line_identity(word) != line_identity(first_word):
            continue

        box = word["bbox"]

        gap = first_box["xmin"] - box["xmax"]

        if not 0 <= gap <= maximum_gap:
            continue

        overlap = vertical_overlap_ratio(
            first_box,
            box,
        )

        if overlap < config.currency_minimum_vertical_overlap:
            continue

        # Reject a symbol if another token lies
        # between it and the selected amount.
        intervening = any(
            other["token_id"] not in selected_ids
            and other["token_id"] != word["token_id"]
            and other["bbox"]["xmin"] < first_box["xmin"]
            and other["bbox"]["xmax"] > box["xmax"]
            and vertical_overlap_ratio(
                other["bbox"], first_box
            ) >= 0.50
            for other in token_index.values()
        )

        if intervening:
            continue

        eligible.append((gap, word))

    if not eligible:
        return None

    eligible.sort(
        key=lambda item: (
            item[0],
            item[1]["token_id"],
        )
    )

    return eligible[0][1]


def calculate_padding(
    selected_words: list[dict],
    config: RefinementConfig,
) -> tuple[int, int]:
    median_height = statistics.median(
        bbox_height(word["bbox"])
        for word in selected_words
    )

    horizontal = min(
        config.maximum_padding_pixels,
        round(
            median_height
            * config.horizontal_padding_ratio
        ),
    )

    vertical = min(
        config.maximum_padding_pixels,
        round(
            median_height
            * config.vertical_padding_ratio
        ),
    )

    return horizontal, vertical


def pad_bbox(
    box: dict,
    horizontal: int,
    vertical: int,
    width: int,
    height: int,
) -> dict:
    if horizontal < 0 or vertical < 0:
        raise ValueError("Padding cannot be negative.")

    return {
        "xmin": max(0, box["xmin"] - horizontal),
        "ymin": max(0, box["ymin"] - vertical),
        "xmax": min(width, box["xmax"] + horizontal),
        "ymax": min(height, box["ymax"] + vertical),
    }


def protect_neighbors(
    original_box: dict,
    padded_box: dict,
    neighboring_words: list[dict],
) -> dict:
    """
    Reduce padding if it introduces additional overlap
    with an unrelated OCR word.

    Existing token coverage is never removed.
    """
    result = dict(padded_box)

    for neighbor in neighboring_words:
        box = neighbor["bbox"]

        previous_overlap = intersection_area(
            original_box,
            box,
        )

        new_overlap = intersection_area(
            result,
            box,
        )

        if new_overlap <= previous_overlap:
            continue

        if box["xmax"] <= original_box["xmin"]:
            result["xmin"] = max(
                result["xmin"],
                box["xmax"],
            )

        if box["xmin"] >= original_box["xmax"]:
            result["xmax"] = min(
                result["xmax"],
                box["xmin"],
            )

        if box["ymax"] <= original_box["ymin"]:
            result["ymin"] = max(
                result["ymin"],
                box["ymax"],
            )

        if box["ymin"] >= original_box["ymax"]:
            result["ymax"] = min(
                result["ymax"],
                box["ymin"],
            )

    # Conservative fallback if expansion still
    # introduces overlap with any unrelated token.
    for neighbor in neighboring_words:
        if intersection_area(
            result, neighbor["bbox"]
        ) > intersection_area(
            original_box, neighbor["bbox"]
        ):
            return dict(original_box)

    return result


def refine_candidate(
    candidate: dict,
    ocr_result: dict,
    config: RefinementConfig | None = None,
) -> dict:
    config = config or RefinementConfig()

    width = ocr_result["image_width"]
    height = ocr_result["image_height"]

    original_box = dict(candidate["bbox"])

    validate_bbox(
        original_box,
        width,
        height,
    )

    token_index = build_token_index(
        ocr_result
    )

    selected_words = get_candidate_tokens(
        candidate,
        token_index,
    )

    original_token_box = union_boxes([
        word["bbox"]
        for word in selected_words
    ])

    actions = []

    if original_token_box != original_box:
        actions.append("reconstructed_token_union")

    refined_words = list(selected_words)

    refined_raw_text = candidate["raw_text"]

    currency_token = find_currency_token(
        candidate,
        selected_words,
        token_index,
        config,
    )

    if currency_token is not None:
        proposed_text = (
            currency_token["text"].strip()
            + " "
            + refined_raw_text
        )

        proposed_normalized = normalize_field(
            candidate["field_name"],
            proposed_text,
        )

        # Never change the normalized value merely
        # to include an adjacent currency symbol.
        if (
            proposed_normalized
            == candidate["normalized_text"]
        ):
            refined_words.append(currency_token)

            refined_raw_text = proposed_text

            actions.append(
                "included_adjacent_currency_symbol"
            )

    token_box = union_boxes([
        word["bbox"]
        for word in refined_words
    ])

    horizontal, vertical = calculate_padding(
        refined_words,
        config,
    )

    padded_box = pad_bbox(
        token_box,
        horizontal,
        vertical,
        width,
        height,
    )

    refined_ids = {
        word["token_id"]
        for word in refined_words
    }

    if config.protect_neighboring_words:
        neighbors = [
            word
            for token_id, word in token_index.items()
            if token_id not in refined_ids
        ]

        protected_box = protect_neighbors(
            token_box,
            padded_box,
            neighbors,
        )

        if protected_box != padded_box:
            actions.append(
                "restricted_padding_near_neighbor"
            )

        padded_box = protected_box

    if padded_box != token_box:
        actions.append("applied_adaptive_padding")

    validate_bbox(
        padded_box,
        width,
        height,
    )

    normalized = normalize_field(
        candidate["field_name"],
        refined_raw_text,
    )

    if normalized != candidate["normalized_text"]:
        raise ValueError(
            "Refinement changed normalized value."
        )

    result = copy.deepcopy(candidate)

    result["original_bbox"] = original_box

    result["original_raw_text"] = candidate["raw_text"]

    result["original_token_ids"] = list(
        candidate["token_ids"]
    )

    result["bbox"] = padded_box

    result["raw_text"] = refined_raw_text

    result["token_ids"] = [
        word["token_id"]
        for word in sorted(
            refined_words,
            key=lambda word: (
                word["bbox"]["xmin"],
                word["bbox"]["ymin"],
                word["token_id"],
            ),
        )
    ]

    result["bbox_refinement"] = {
        "version": VERSION,
        "actions": actions,
        "bbox_changed": padded_box != original_box,
        "raw_text_changed": (
            refined_raw_text != candidate["raw_text"]
        ),
        "normalized_value_preserved": True,
        "original_area": bbox_area(original_box),
        "refined_area": bbox_area(padded_box),
        "original_refined_iou": round(
            bbox_iou(original_box, padded_box),
            8,
        ),
        "horizontal_padding_requested": horizontal,
        "vertical_padding_requested": vertical,
        "ground_truth_used": False,
    }

    return result


def refine_selected_candidates(
    candidates: list[dict],
    ocr_results: dict[str, dict],
    config: RefinementConfig | None = None,
) -> list[dict]:
    config = config or RefinementConfig()

    if not ocr_results:
        raise ValueError("No OCR results supplied.")

    identities = {
        (
            result["document_id"],
            result["dataset_split"],
            result["page_number"],
            result["image_width"],
            result["image_height"],
        )
        for result in ocr_results.values()
    }

    if len(identities) != 1:
        raise ValueError("OCR source identity mismatch.")

    refined = []

    for candidate in candidates:
        source = candidate["ocr_source"]

        if source not in OCR_SOURCES:
            raise ValueError("Unsupported OCR source.")

        if source not in ocr_results:
            raise ValueError(
                f"Missing OCR source: {source}"
            )

        refined.append(
            refine_candidate(
                candidate,
                ocr_results[source],
                config,
            )
        )

    if len(refined) != len(candidates):
        raise RuntimeError("Candidate count changed.")

    return refined


def to_prediction_fields(
    candidates: list[dict],
) -> list[dict]:
    return [
        {
            "field_name": candidate["field_name"],
            "raw_text": candidate["raw_text"],
            "normalized_text": candidate["normalized_text"],
            "page_number": 1,
            "bbox": dict(candidate["bbox"]),
            "confidence": candidate["confidence"],
        }
        for candidate in candidates
    ]


def save_overlay(
    image_path: Path,
    candidates: list[dict],
    output_path: Path,
) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    try:
        draw = ImageDraw.Draw(image)

        for candidate in candidates:
            original = candidate["original_bbox"]
            refined = candidate["bbox"]

            draw.rectangle(
                (
                    original["xmin"],
                    original["ymin"],
                    original["xmax"] - 1,
                    original["ymax"] - 1,
                ),
                outline=(220, 60, 60),
                width=2,
            )

            draw.rectangle(
                (
                    refined["xmin"],
                    refined["ymin"],
                    refined["xmax"] - 1,
                    refined["ymax"] - 1,
                ),
                outline=(20, 160, 80),
                width=2,
            )

            label = candidate["field_name"]

            draw.text(
                (
                    refined["xmin"],
                    max(0, refined["ymin"] - 13),
                ),
                label,
                fill=(20, 100, 60),
            )

        image.save(output_path)

    finally:
        image.close()


def inspect_document(
    document_id: str,
    run_id: str,
) -> dict:
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError("Invalid run ID.")

    if document_id not in load_development_ids():
        raise ValueError(
            "Only development documents are permitted."
        )

    scoring_path = (
        ROOT
        / "artifacts"
        / "candidate_scoring"
        / "development"
        / run_id
        / document_id
        / "summary.json"
    )

    scoring = load_json(scoring_path)

    if scoring["document_id"] != document_id:
        raise ValueError("Scoring document mismatch.")

    if scoring["dataset_split"] != "development":
        raise ValueError("Non-development scoring data.")

    candidates = scoring["selected"]

    if len(candidates) != scoring["selected_count"]:
        raise ValueError("Selected count mismatch.")

    image_path = (
        ROOT
        / "data"
        / "images"
        / document_id
        / "page_001.png"
    )

    image_hash_before = sha256_file(image_path)

    with Image.open(image_path) as image:
        image_width, image_height = image.size

    sources = sorted({
        candidate["ocr_source"]
        for candidate in candidates
    })

    if not sources:
        sources = ["control"]

    ocr_results = {}

    for source in sources:
        if source not in OCR_SOURCES:
            raise ValueError("Unsupported OCR source.")

        path = (
            ROOT
            / "artifacts"
            / "enhanced_ocr"
            / "development"
            / run_id
            / document_id
            / f"{source}.json"
        )

        record = load_json(path)

        if record["variant"] != source:
            raise ValueError("OCR variant mismatch.")

        result = record["result"]

        if result["document_id"] != document_id:
            raise ValueError("OCR document mismatch.")

        if result["dataset_split"] != "development":
            raise ValueError("Non-development OCR.")

        if record["image_sha256"] != image_hash_before:
            raise ValueError("Original image hash mismatch.")

        if (
            result["image_width"],
            result["image_height"],
        ) != (
            image_width,
            image_height,
        ):
            raise ValueError("OCR image dimensions mismatch.")

        ocr_results[source] = result

    config = RefinementConfig()

    refined = refine_selected_candidates(
        candidates,
        ocr_results,
        config,
    )

    prediction_fields = to_prediction_fields(
        refined
    )

    changed_count = sum(
        candidate["bbox_refinement"]["bbox_changed"]
        for candidate in refined
    )

    currency_count = sum(
        "included_adjacent_currency_symbol"
        in candidate["bbox_refinement"]["actions"]
        for candidate in refined
    )

    summary = {
        "version": VERSION,
        "document_id": document_id,
        "dataset_split": "development",
        "source_run_id": run_id,
        "image_width": image_width,
        "image_height": image_height,
        "image_sha256": image_hash_before,
        "input_candidate_count": len(candidates),
        "refined_candidate_count": len(refined),
        "changed_bbox_count": changed_count,
        "currency_symbols_added": currency_count,
        "refinement_config": asdict(config),
        "candidates": refined,
        "prediction_fields": prediction_fields,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
    }

    output_dir = (
        ROOT
        / "artifacts"
        / "bbox_refinement"
        / "development"
        / run_id
        / document_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_overlay(
        image_path,
        refined,
        output_dir / "overlay.png",
    )

    if sha256_file(image_path) != image_hash_before:
        raise RuntimeError("Original image was modified.")

    summary["original_image_unchanged"] = True

    output_path = output_dir / "summary.json"

    temporary = output_path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(output_path)

    print("\nBOUNDING BOX REFINEMENT SUMMARY")
    print("=" * 55)
    print("Document:", document_id)
    print("Input candidates:", len(candidates))
    print("Refined candidates:", len(refined))
    print("Changed bounding boxes:", changed_count)
    print("Currency symbols added:", currency_count)
    print("Original image unchanged: True")
    print("Output:", output_path)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Refine development prediction bounding boxes."
        )
    )

    parser.add_argument(
        "--document-id",
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    inspect_document(
        args.document_id,
        args.run_id,
    )


if __name__ == "__main__":
    main()
