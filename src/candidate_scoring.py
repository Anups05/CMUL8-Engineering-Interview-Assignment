
from __future__ import annotations

import argparse
import json
import math
import re

from dataclasses import dataclass
from pathlib import Path

from image_preprocessing import load_development_ids
from normalize_fields import normalize_field


ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

FIELD_NAMES = {
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
}

OCR_SOURCES = {
    "control",
    "contrast",
    "sparse_text",
    "otsu",
    "adaptive",
    "sharpen",
    "uniform_text",
}

RELATION_SCORES = {
    "same_line": 1.0,
    "right": 0.90,
    "below": 0.65,
    "left": 0.35,
    "above": 0.30,
}

WEAK_LABELS = {
    "date",
    "invoice",
    "total",
    "totals",
    "po",
    "p o",
    "inv",
    "amount",
}

IDENTIFIER_FIELDS = {
    "invoice_number",
    "purchase_order",
}

AMOUNT_FIELDS = {
    "total_amount",
    "amount_due",
}


@dataclass(frozen=True)
class ScoringConfig:
    baseline_weight: float = 0.40
    confidence_weight: float = 0.20
    label_weight: float = 0.15
    relation_weight: float = 0.15
    agreement_weight: float = 0.05
    layout_weight: float = 0.05

    baseline_score_scale: float = 8.0

    minimum_confidence: float = 0.20
    minimum_score: float = 0.50

    overlap_threshold: float = 0.50
    alternative_margin: float = 0.08

    def __post_init__(self):
        weights = (
            self.baseline_weight,
            self.confidence_weight,
            self.label_weight,
            self.relation_weight,
            self.agreement_weight,
            self.layout_weight,
        )

        if not all(
            math.isfinite(w) and w >= 0
            for w in weights
        ):
            raise ValueError("Invalid scoring weights.")

        if not math.isclose(
            sum(weights),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError("Weights must sum to one.")

        if (
            not math.isfinite(self.baseline_score_scale)
            or self.baseline_score_scale <= 0
        ):
            raise ValueError("Invalid baseline score scale.")

        for value in (
            self.minimum_confidence,
            self.minimum_score,
            self.overlap_threshold,
            self.alternative_margin,
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid scoring threshold.")

        if self.overlap_threshold == 0:
            raise ValueError("Overlap threshold must be positive.")


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def canonical_text(value: str) -> str:
    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            value.lower(),
        ).split()
    )


def box_area(box: dict) -> float:
    return max(
        0,
        box["xmax"] - box["xmin"],
    ) * max(
        0,
        box["ymax"] - box["ymin"],
    )


def intersection_area(first: dict, second: dict) -> float:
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
    intersection = intersection_area(first, second)

    union = (
        box_area(first)
        + box_area(second)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


def containment_overlap(
    first: dict,
    second: dict,
) -> float:
    smaller_area = min(
        box_area(first),
        box_area(second),
    )

    if smaller_area <= 0:
        return 0.0

    return (
        intersection_area(first, second)
        / smaller_area
    )


def same_location(
    first: dict,
    second: dict,
    threshold: float = 0.50,
) -> bool:
    return (
        bbox_iou(first, second) >= threshold
        or containment_overlap(first, second) >= 0.80
    )


def validate_candidate(candidate: dict) -> None:
    required = {
        "field_name",
        "raw_text",
        "normalized_text",
        "bbox",
        "confidence",
        "baseline_score",
        "token_ids",
        "label",
        "relation",
        "ocr_source",
        "layout_sources",
    }

    if not required.issubset(candidate):
        raise ValueError("Missing candidate properties.")

    if candidate["field_name"] not in FIELD_NAMES:
        raise ValueError("Unsupported field.")

    if candidate["ocr_source"] not in OCR_SOURCES:
        raise ValueError("Unsupported OCR source.")

    for name in (
        "raw_text",
        "normalized_text",
        "label",
        "relation",
    ):
        if (
            not isinstance(candidate[name], str)
            or not candidate[name].strip()
        ):
            raise ValueError(f"Invalid {name}.")

    confidence = float(candidate["confidence"])
    score = float(candidate["baseline_score"])

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid candidate confidence.")

    if not math.isfinite(score):
        raise ValueError("Invalid baseline score.")

    box = candidate["bbox"]

    for key in ("xmin", "ymin", "xmax", "ymax"):
        if (
            not isinstance(box[key], (int, float))
            or not math.isfinite(box[key])
        ):
            raise ValueError("Invalid bounding-box coordinate.")

    if not (
        0 <= box["xmin"] < box["xmax"]
        and 0 <= box["ymin"] < box["ymax"]
    ):
        raise ValueError("Invalid candidate bounding box.")

    if not candidate["token_ids"]:
        raise ValueError("Candidate has no OCR tokens.")

    layouts = set(candidate["layout_sources"])

    if not layouts or not layouts.issubset({
        "original_lines",
        "visual_rows",
    }):
        raise ValueError("Invalid layout provenance.")


def label_specificity_score(label: str) -> float:
    normalized = canonical_text(label)

    if normalized in WEAK_LABELS:
        return 0.45

    word_count = len(normalized.split())

    if word_count >= 3:
        return 1.0

    if word_count == 2:
        return 0.90

    return 0.60


def relation_score(relation: str) -> float:
    return RELATION_SCORES.get(
        relation,
        0.40,
    )


def recognition_family(source: str) -> str:
    """
    Original and contrast OCR are conservatively treated
    as one family, not two independent recognition votes.
    """
    if source in {"control", "contrast"}:
        return "primary"

    return source


def supporting_candidates(
    candidate: dict,
    candidates: list[dict],
    config: ScoringConfig,
) -> list[dict]:
    return [
        other
        for other in candidates
        if (
            other["field_name"] == candidate["field_name"]
            and other["normalized_text"]
            == candidate["normalized_text"]
            and same_location(
                candidate["bbox"],
                other["bbox"],
                config.overlap_threshold,
            )
        )
    ]


def agreement_score(
    candidate: dict,
    candidates: list[dict],
    config: ScoringConfig,
) -> tuple[float, list[str], list[str]]:
    supporting = supporting_candidates(
        candidate,
        candidates,
        config,
    )

    sources = sorted({
        item["ocr_source"]
        for item in supporting
    })

    families = sorted({
        recognition_family(source)
        for source in sources
    })

    score = min(
        1.0,
        max(0, len(families) - 1),
    )

    return score, sources, families


def value_penalties(
    candidate: dict,
) -> tuple[float, list[str]]:
    field = candidate["field_name"]
    raw = candidate["raw_text"].strip()
    normalized = candidate["normalized_text"].strip()

    penalty = 0.0
    reasons = []

    if field in IDENTIFIER_FIELDS:
        compact = re.sub(
            r"[^A-Za-z0-9]",
            "",
            normalized,
        )

        if len(compact) == 1:
            penalty += 0.25
            reasons.append("single_character_identifier")

        elif len(compact) == 2:
            penalty += 0.08
            reasons.append("very_short_identifier")

        if "__" in raw:
            penalty += 0.18
            reasons.append("suspicious_underscore_sequence")

        if not any(char.isdigit() for char in compact):
            penalty += 0.10
            reasons.append("identifier_without_digits")

        if canonical_text(raw) in {
            "terms",
            "net",
            "invoice",
            "date",
            "total",
            "cash",
            "credit",
        }:
            penalty += 0.30
            reasons.append("identifier_is_common_label")

    if field in AMOUNT_FIELDS:
        try:
            amount = float(normalized)
        except ValueError:
            return 1.0, ["invalid_monetary_value"]

        if not math.isfinite(amount):
            return 1.0, ["invalid_monetary_value"]

        digits = re.sub(r"\D", "", raw)

        if (
            len(digits) == 1
            and not re.search(r"[.,$£€]", raw)
        ):
            penalty += 0.20
            reasons.append("isolated_single_digit_amount")

    return penalty, reasons


def rejection_reasons(
    candidate: dict,
    config: ScoringConfig,
) -> list[str]:
    reasons = []

    if candidate["confidence"] < config.minimum_confidence:
        reasons.append("confidence_below_minimum")

    recomputed = normalize_field(
        candidate["field_name"],
        candidate["raw_text"],
    )

    if not recomputed:
        reasons.append("normalization_failed")

    elif recomputed != candidate["normalized_text"]:
        reasons.append("normalization_mismatch")

    label = canonical_text(candidate["label"])

    if label in {
        "po box",
        "p o box",
        "post office box",
        "terms",
        "payment terms",
        "subtotal",
        "sub total",
        "due date",
        "total tax",
        "tax total",
    }:
        reasons.append("blocked_label")

    return reasons


def score_candidate(
    candidate: dict,
    candidates: list[dict],
    config: ScoringConfig | None = None,
) -> dict:
    config = config or ScoringConfig()

    validate_candidate(candidate)

    agreement, sources, families = agreement_score(
        candidate,
        candidates,
        config,
    )

    features = {
        "baseline": clamp(
            candidate["baseline_score"]
            / config.baseline_score_scale
        ),
        "confidence": candidate["confidence"],
        "label": label_specificity_score(
            candidate["label"]
        ),
        "relation": relation_score(
            candidate["relation"]
        ),
        "agreement": agreement,
        "layout": (
            1.0
            if len(set(candidate["layout_sources"])) == 2
            else 0.5
        ),
    }

    weighted_score = (
        config.baseline_weight * features["baseline"]
        + config.confidence_weight * features["confidence"]
        + config.label_weight * features["label"]
        + config.relation_weight * features["relation"]
        + config.agreement_weight * features["agreement"]
        + config.layout_weight * features["layout"]
    )

    penalty, penalty_reasons = value_penalties(
        candidate
    )

    score = clamp(weighted_score - penalty)

    rejected = rejection_reasons(
        candidate,
        config,
    )

    if score < config.minimum_score:
        rejected.append("score_below_minimum")

    return {
        **candidate,
        "improved_score": round(score, 8),
        "score_features": features,
        "penalty": round(penalty, 8),
        "penalty_reasons": penalty_reasons,
        "supporting_ocr_sources": sources,
        "supporting_recognition_families": families,
        "rejection_reasons": rejected,
        "eligible": not rejected,
    }


def ranking_key(candidate: dict) -> tuple:
    return (
        -candidate["improved_score"],
        -candidate["baseline_score"],
        -candidate["confidence"],
        candidate["field_name"],
        candidate["bbox"]["ymin"],
        candidate["bbox"]["xmin"],
        candidate["normalized_text"],
        candidate["ocr_source"],
        candidate["raw_text"],
    )


def score_candidates(
    candidates: list[dict],
    config: ScoringConfig | None = None,
) -> list[dict]:
    config = config or ScoringConfig()

    for candidate in candidates:
        validate_candidate(candidate)

    scored = [
        score_candidate(
            candidate,
            candidates,
            config,
        )
        for candidate in candidates
    ]

    return sorted(
        scored,
        key=ranking_key,
    )


def conflict_type(
    first: dict,
    second: dict,
    config: ScoringConfig,
) -> str | None:
    if not same_location(
        first["bbox"],
        second["bbox"],
        config.overlap_threshold,
    ):
        return None

    if first["field_name"] == second["field_name"]:
        if (
            first["normalized_text"]
            == second["normalized_text"]
        ):
            return "duplicate_occurrence"

        return "recognition_conflict"

    return "cross_field_conflict"


def resolve_candidates(
    scored_candidates: list[dict],
    config: ScoringConfig | None = None,
) -> dict:
    config = config or ScoringConfig()

    selected = []
    rejected = []
    alternatives = []

    for candidate in sorted(
        scored_candidates,
        key=ranking_key,
    ):
        if not candidate["eligible"]:
            rejected.append({
                **candidate,
                "selection_status": "rejected",
            })

            continue

        conflicts = []

        for previous in selected:
            conflict = conflict_type(
                candidate,
                previous,
                config,
            )

            if conflict is not None:
                conflicts.append((previous, conflict))

        if not conflicts:
            selected.append({
                **candidate,
                "selection_status": "selected",
            })

            continue

        previous, conflict = conflicts[0]

        margin = round(
            previous["improved_score"]
            - candidate["improved_score"],
            8,
        )

        record = {
            **candidate,
            "selection_status": "suppressed",
            "conflict_type": conflict,
            "conflicting_selected_field": previous["field_name"],
            "conflicting_selected_value": previous["normalized_text"],
            "conflicting_selected_bbox": previous["bbox"],
            "score_margin": margin,
        }

        rejected.append(record)

        if (
            conflict != "duplicate_occurrence"
            and margin <= config.alternative_margin
        ):
            alternatives.append({
                **record,
                "requires_additional_evidence": True,
            })

    selected.sort(
        key=lambda item: (
            item["field_name"],
            item["bbox"]["ymin"],
            item["bbox"]["xmin"],
        )
    )

    if (
        len(selected) + len(rejected)
        != len(scored_candidates)
    ):
        raise RuntimeError(
            "Candidate accounting mismatch."
        )

    return {
        "selected": selected,
        "rejected": rejected,
        "ambiguous_alternatives": alternatives,
    }


def rank_and_select(
    candidates: list[dict],
    config: ScoringConfig | None = None,
) -> dict:
    config = config or ScoringConfig()

    scored = score_candidates(
        candidates,
        config,
    )

    return resolve_candidates(
        scored,
        config,
    )


def to_prediction_fields(
    selected: list[dict],
) -> list[dict]:
    """
    Preserve observed OCR values and confidence.

    The improved ranking score is not a calibrated
    probability and is not used as prediction confidence.
    """
    return [
        {
            "field_name": item["field_name"],
            "raw_text": item["raw_text"],
            "normalized_text": item["normalized_text"],
            "page_number": 1,
            "bbox": dict(item["bbox"]),
            "confidence": item["confidence"],
        }
        for item in selected
    ]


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

    source_path = (
        ROOT
        / "artifacts"
        / "spatial_candidates"
        / "development"
        / run_id
        / document_id
        / "summary.json"
    )

    source = json.loads(
        source_path.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["document_id"] != document_id:
        raise ValueError("Document identity mismatch.")

    if source["dataset_split"] != "development":
        raise ValueError("Non-development candidate data.")

    candidates = source["candidates"]

    if len(candidates) != source["candidate_count"]:
        raise ValueError("Candidate count mismatch.")

    config = ScoringConfig()

    result = rank_and_select(
        candidates,
        config,
    )

    prediction_fields = to_prediction_fields(
        result["selected"]
    )

    summary = {
        "version": VERSION,
        "document_id": document_id,
        "dataset_split": "development",
        "source_run_id": run_id,
        "candidate_count": len(candidates),
        "selected_count": len(result["selected"]),
        "rejected_count": len(result["rejected"]),
        "ambiguous_alternative_count": len(
            result["ambiguous_alternatives"]
        ),
        "scoring_config": vars(config),
        **result,
        "prediction_fields": prediction_fields,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
    }

    output_path = (
        ROOT
        / "artifacts"
        / "candidate_scoring"
        / "development"
        / run_id
        / document_id
        / "summary.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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

    print("\nCANDIDATE SCORING SUMMARY")
    print("=" * 55)
    print("Document:", document_id)
    print("Input candidates:", len(candidates))
    print("Selected:", summary["selected_count"])
    print("Rejected:", summary["rejected_count"])
    print(
        "Ambiguous alternatives:",
        summary["ambiguous_alternative_count"],
    )

    print("\nSELECTED FIELDS")

    for item in result["selected"]:
        print(
            f"{item['field_name']:16s} "
            f"{item['normalized_text']:20s} "
            f"score={item['improved_score']:.4f} "
            f"source={item['ocr_source']}"
        )

    print("\nOutput:", output_path)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Rank and resolve development "
            "spatial extraction candidates."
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
