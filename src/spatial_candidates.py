
from __future__ import annotations

import argparse
import json
import math
import statistics

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from baseline_extractor import (
    BaselineExtractor,
    Candidate,
    OCRLine,
    box_height,
    build_candidates,
    canonical_label,
    detect_labels,
    union_bbox,
    vertical_overlap,
)

from image_preprocessing import load_development_ids


ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

EXTRA_BLOCKING_LABELS = (
    "po box",
    "p.o. box",
    "post office box",
    "payment terms",
    "terms",
    "shipping address",
    "billing address",
    "ship to",
    "bill to",
    "due date",
    "delivery date",
    "order date",
    "subtotal",
    "sub total",
    "tax total",
    "total tax",
    "total quantity",
    "total weight",
    "account number",
    "telephone number",
    "fax number",
)

ALLOWED_OCR_SOURCES = {
    "control",
    "contrast",
    "sparse_text",
    "otsu",
    "adaptive",
    "sharpen",
    "uniform_text",
}


@dataclass(frozen=True)
class SpatialConfig:
    minimum_vertical_overlap: float = 0.50
    maximum_center_offset: float = 0.45
    maximum_gap_in_word_heights: float = 8.0
    maximum_gap_page_fraction: float = 0.12
    minimum_height_ratio: float = 0.40

    def __post_init__(self):
        values = (
            self.minimum_vertical_overlap,
            self.maximum_center_offset,
            self.maximum_gap_in_word_heights,
            self.maximum_gap_page_fraction,
            self.minimum_height_ratio,
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite spatial configuration.")

        if not 0 < self.minimum_vertical_overlap <= 1:
            raise ValueError("Invalid overlap threshold.")

        if not 0 < self.maximum_center_offset <= 1:
            raise ValueError("Invalid center offset.")

        if self.maximum_gap_in_word_heights <= 0:
            raise ValueError("Invalid horizontal gap.")

        if not 0 < self.maximum_gap_page_fraction <= 1:
            raise ValueError("Invalid page gap fraction.")

        if not 0 < self.minimum_height_ratio <= 1:
            raise ValueError("Invalid height ratio.")


@dataclass(frozen=True)
class SpatialCandidate:
    candidate: Candidate
    ocr_source: str
    layout_sources: tuple[str, ...]

    @property
    def field_name(self):
        return self.candidate.field_name

    @property
    def normalized_text(self):
        return self.candidate.normalized_text

    @property
    def bbox(self):
        return self.candidate.bbox

    @property
    def score(self):
        return self.candidate.score


def center_y(box: dict) -> float:
    return (box["ymin"] + box["ymax"]) / 2.0


def validate_words(
    words: list,
    width: int,
    height: int,
) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    token_ids = set()

    for word in words:
        if word["page_number"] != 1:
            raise ValueError("Unexpected OCR page.")

        token_id = word["token_id"]

        if token_id in token_ids:
            raise ValueError("Duplicate OCR token ID.")

        token_ids.add(token_id)

        box = word["bbox"]

        if not (
            0 <= box["xmin"] < box["xmax"] <= width
            and
            0 <= box["ymin"] < box["ymax"] <= height
        ):
            raise ValueError("Invalid OCR word bounding box.")

        if not word["text"].strip():
            raise ValueError("Empty OCR word.")

        confidence = float(word["confidence"])

        if not math.isfinite(confidence):
            raise ValueError("Invalid OCR confidence.")

        if not 0 <= confidence <= 100:
            raise ValueError("OCR confidence outside range.")


def representative_row_box(words: list) -> dict:
    """
    Use median vertical boundaries to avoid row drift
    caused by unusually tall OCR tokens.
    """
    return {
        "xmin": min(
            word["bbox"]["xmin"] for word in words
        ),
        "ymin": statistics.median(
            word["bbox"]["ymin"] for word in words
        ),
        "xmax": max(
            word["bbox"]["xmax"] for word in words
        ),
        "ymax": statistics.median(
            word["bbox"]["ymax"] for word in words
        ),
    }


def row_compatibility(
    word: dict,
    row_words: list,
    config: SpatialConfig,
) -> float | None:
    word_box = word["bbox"]
    row_box = representative_row_box(row_words)

    word_height = box_height(word_box)
    row_height = box_height(row_box)

    if min(word_height, row_height) <= 0:
        return None

    height_ratio = (
        min(word_height, row_height)
        / max(word_height, row_height)
    )

    if height_ratio < config.minimum_height_ratio:
        return None

    overlap = vertical_overlap(
        word_box,
        row_box,
    )

    overlap_ratio = (
        overlap / min(word_height, row_height)
    )

    center_offset = abs(
        center_y(word_box) - center_y(row_box)
    )

    relative_offset = (
        center_offset
        / max(word_height, row_height)
    )

    if overlap_ratio < config.minimum_vertical_overlap:
        return None

    if relative_offset > config.maximum_center_offset:
        return None

    return overlap_ratio - relative_offset


def split_row_segments(
    row_words: list,
    image_width: int,
    config: SpatialConfig,
) -> list[list]:
    """
    Split physical rows at unusually large horizontal gaps.

    Separate segments remain available to the existing
    spatial association functions.
    """
    ordered = sorted(
        row_words,
        key=lambda word: (
            word["bbox"]["xmin"],
            word["bbox"]["ymin"],
            word["token_id"],
        ),
    )

    if not ordered:
        return []

    median_height = statistics.median(
        box_height(word["bbox"])
        for word in ordered
    )

    maximum_gap = min(
        median_height
        * config.maximum_gap_in_word_heights,
        image_width
        * config.maximum_gap_page_fraction,
    )

    segments = []
    current = [ordered[0]]

    current_right = ordered[0]["bbox"]["xmax"]

    for word in ordered[1:]:
        gap = word["bbox"]["xmin"] - current_right

        if gap > maximum_gap:
            segments.append(current)
            current = [word]
            current_right = word["bbox"]["xmax"]

        else:
            current.append(word)

            current_right = max(
                current_right,
                word["bbox"]["xmax"],
            )

    segments.append(current)

    return segments


def reconstruct_visual_lines(
    words: list,
    image_width: int,
    image_height: int,
    config: SpatialConfig | None = None,
) -> list[OCRLine]:
    config = config or SpatialConfig()

    validate_words(
        words,
        image_width,
        image_height,
    )

    if not words:
        return []

    ordered = sorted(
        words,
        key=lambda word: (
            center_y(word["bbox"]),
            word["bbox"]["xmin"],
            word["token_id"],
        ),
    )

    rows = []

    for word in ordered:
        best_index = None
        best_score = None

        for index, row_words in enumerate(rows):
            score = row_compatibility(
                word,
                row_words,
                config,
            )

            if score is None:
                continue

            if best_score is None or score > best_score:
                best_score = score
                best_index = index

        if best_index is None:
            rows.append([word])
        else:
            rows[best_index].append(word)

    rows.sort(
        key=lambda row: (
            representative_row_box(row)["ymin"],
            representative_row_box(row)["xmin"],
        )
    )

    lines = []

    for row_index, row_words in enumerate(rows, start=1):
        segments = split_row_segments(
            row_words,
            image_width,
            config,
        )

        for segment_index, segment in enumerate(
            segments,
            start=1,
        ):
            lines.append(
                OCRLine(
                    key=(
                        1,
                        row_index,
                        segment_index,
                        1,
                    ),
                    words=tuple(segment),
                    bbox=union_bbox(segment),
                )
            )

    lines.sort(
        key=lambda line: (
            line.bbox["ymin"],
            line.bbox["xmin"],
            line.key,
        )
    )

    original_ids = {
        word["token_id"]
        for word in words
    }

    reconstructed_ids = [
        word["token_id"]
        for line in lines
        for word in line.words
    ]

    if (
        len(reconstructed_ids) != len(original_ids)
        or set(reconstructed_ids) != original_ids
    ):
        raise RuntimeError(
            "Visual reconstruction lost or duplicated tokens."
        )

    return lines


def candidate_identity(candidate: Candidate) -> tuple:
    """
    Deduplicate only equivalent candidates from the
    same OCR source.

    Distinct physical occurrences remain separate.
    """
    box = candidate.bbox

    return (
        candidate.field_name,
        candidate.raw_text,
        candidate.normalized_text,
        box["xmin"],
        box["ymin"],
        box["xmax"],
        box["ymax"],
        tuple(candidate.token_ids),
    )


def deduplicate_candidates(
    candidates: list[SpatialCandidate],
) -> list[SpatialCandidate]:
    grouped = {}

    for item in candidates:
        key = (
            item.ocr_source,
            candidate_identity(item.candidate),
        )

        if key not in grouped:
            grouped[key] = item
            continue

        previous = grouped[key]

        best = (
            item.candidate
            if item.score > previous.score
            else previous.candidate
        )

        layout_sources = tuple(sorted(
            set(previous.layout_sources)
            | set(item.layout_sources)
        ))

        grouped[key] = SpatialCandidate(
            candidate=best,
            ocr_source=item.ocr_source,
            layout_sources=layout_sources,
        )

    return sorted(
        grouped.values(),
        key=lambda item: (
            item.field_name,
            -item.score,
            item.bbox["ymin"],
            item.bbox["xmin"],
            item.normalized_text,
            item.ocr_source,
        ),
    )


class SpatialCandidateGenerator:

    def __init__(
        self,
        field_config=None,
        spatial_config=None,
    ):
        self.baseline = BaselineExtractor(
            config=field_config,
        )

        self.config = (
            spatial_config or SpatialConfig()
        )

        self.aliases = dict(
            self.baseline.aliases
        )

        for alias in EXTRA_BLOCKING_LABELS:
            self.aliases.setdefault(
                canonical_label(alias),
                "__blocked__",
            )

    def generate_visual_candidates(
        self,
        ocr_result: dict,
    ) -> list[Candidate]:
        width = ocr_result["image_width"]
        height = ocr_result["image_height"]

        lines = reconstruct_visual_lines(
            ocr_result["words"],
            width,
            height,
            self.config,
        )

        if not lines:
            return []

        labels = detect_labels(
            lines,
            self.aliases,
        )

        labels_by_line = defaultdict(list)

        for label in labels:
            labels_by_line[
                label.line_index
            ].append(label)

        candidates = []

        for label in labels:
            if label.field_name == "__blocked__":
                continue

            candidates.extend(
                build_candidates(
                    label,
                    lines,
                    labels,
                    labels_by_line,
                    width,
                    height,
                )
            )

        return candidates

    def generate(
        self,
        ocr_result: dict,
        ocr_source: str = "control",
    ) -> list[SpatialCandidate]:
        if ocr_source not in ALLOWED_OCR_SOURCES:
            raise ValueError(
                f"Unsupported OCR source: {ocr_source}"
            )

        if ocr_result.get("dataset_split") != "development":
            raise ValueError(
                "Only development OCR is permitted."
            )

        if ocr_result.get("page_number") != 1:
            raise ValueError("Only page 1 is supported.")

        if ocr_result.get("ocr_completed") is not True:
            raise ValueError("OCR is incomplete.")

        validate_words(
            ocr_result["words"],
            ocr_result["image_width"],
            ocr_result["image_height"],
        )

        original = self.baseline.extract_candidates(
            ocr_result
        )

        visual = self.generate_visual_candidates(
            ocr_result
        )

        combined = [
            SpatialCandidate(
                candidate=candidate,
                ocr_source=ocr_source,
                layout_sources=("original_lines",),
            )
            for candidate in original
        ]

        combined.extend(
            SpatialCandidate(
                candidate=candidate,
                ocr_source=ocr_source,
                layout_sources=("visual_rows",),
            )
            for candidate in visual
        )

        return deduplicate_candidates(combined)

    def generate_multiple(
        self,
        ocr_results: dict[str, dict],
    ) -> list[SpatialCandidate]:
        if not ocr_results:
            raise ValueError("No OCR results supplied.")

        if "control" not in ocr_results:
            raise ValueError("Primary OCR result is required.")

        control = ocr_results["control"]

        expected_identity = (
            control["document_id"],
            control["page_number"],
            control["image_width"],
            control["image_height"],
        )

        candidates = []

        for source, result in ocr_results.items():
            identity = (
                result["document_id"],
                result["page_number"],
                result["image_width"],
                result["image_height"],
            )

            if identity != expected_identity:
                raise ValueError(
                    "OCR source identity mismatch."
                )

            candidates.extend(
                self.generate(
                    result,
                    ocr_source=source,
                )
            )

        return deduplicate_candidates(candidates)


def serialize_candidate(item: SpatialCandidate) -> dict:
    candidate = item.candidate

    return {
        "field_name": candidate.field_name,
        "raw_text": candidate.raw_text,
        "normalized_text": candidate.normalized_text,
        "bbox": candidate.bbox,
        "confidence": candidate.confidence,
        "baseline_score": candidate.score,
        "token_ids": list(candidate.token_ids),
        "label": candidate.label,
        "relation": candidate.relation,
        "ocr_source": item.ocr_source,
        "layout_sources": list(item.layout_sources),
    }


def load_experiment_result(
    path: Path,
    document_id: str,
    source: str,
) -> dict:
    record = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    if record["variant"] != source:
        raise ValueError("OCR variant mismatch.")

    result = record["result"]

    if result["document_id"] != document_id:
        raise ValueError("OCR document mismatch.")

    if result["dataset_split"] != "development":
        raise ValueError("Non-development OCR result.")

    return result


def inspect_document(
    document_id: str,
    run_id: str,
) -> dict:
    import re

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError("Invalid run ID.")

    if document_id not in load_development_ids():
        raise ValueError(
            "Only development documents are permitted."
        )

    input_dir = (
        ROOT
        / "artifacts"
        / "enhanced_ocr"
        / "development"
        / run_id
        / document_id
    )

    sources = (
        "control",
        "contrast",
        "sparse_text",
    )

    results = {
        source: load_experiment_result(
            input_dir / f"{source}.json",
            document_id,
            source,
        )
        for source in sources
    }

    generator = SpatialCandidateGenerator()

    candidates = generator.generate_multiple(
        results
    )

    source_statistics = {}

    for source, result in results.items():
        source_candidates = [
            item
            for item in candidates
            if item.ocr_source == source
        ]

        original_count = len(
            generator.baseline.extract_candidates(
                result
            )
        )

        visual_lines = reconstruct_visual_lines(
            result["words"],
            result["image_width"],
            result["image_height"],
            generator.config,
        )

        source_statistics[source] = {
            "ocr_words": len(result["words"]),
            "visual_line_count": len(visual_lines),
            "baseline_candidates": original_count,
            "combined_unique_candidates": len(
                source_candidates
            ),
            "visual_only_candidates": sum(
                item.layout_sources == ("visual_rows",)
                for item in source_candidates
            ),
            "supported_by_both_layouts": sum(
                len(item.layout_sources) == 2
                for item in source_candidates
            ),
        }

    summary = {
        "version": VERSION,
        "document_id": document_id,
        "dataset_split": "development",
        "ocr_experiment_run_id": run_id,
        "ocr_sources": list(sources),
        "candidate_count": len(candidates),
        "source_statistics": source_statistics,
        "candidates": [
            serialize_candidate(item)
            for item in candidates
        ],
        "final_selection_performed": False,
        "ground_truth_used": False,
    }

    output_dir = (
        ROOT
        / "artifacts"
        / "spatial_candidates"
        / "development"
        / run_id
        / document_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / "summary.json"

    output_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nSPATIAL CANDIDATE SUMMARY")
    print("=" * 50)
    print("Document:", document_id)
    print("OCR sources:", len(sources))
    print("Total candidates:", len(candidates))

    for source, stats in source_statistics.items():
        print(
            f"{source:14s} "
            f"baseline={stats['baseline_candidates']:4d} "
            f"combined="
            f"{stats['combined_unique_candidates']:4d} "
            f"visual_only="
            f"{stats['visual_only_candidates']:4d} "
            f"both="
            f"{stats['supported_by_both_layouts']:4d}"
        )

    print("Output:", output_path)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Inspect layout-aware spatial candidates "
            "on development OCR results."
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
