import argparse
import json
import re
import sys
import time

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from normalize_fields import clean_text, normalize_field


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "schemas" / "field_config.json"

FIELD_NAMES = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

IDENTIFIER_FIELDS = {
    "invoice_number",
    "purchase_order",
}

AMOUNT_FIELDS = {
    "total_amount",
    "amount_due",
}

EXTRA_ALIASES = {
    "invoice_date": (
        "invoice dated",
        "inv dated",
    ),
    "invoice_number": (
        "invoice nbr",
        "inv number",
        "inv num",
        "invoice id",
    ),
    "total_amount": (
        "total invoice",
        "invoice grand total",
    ),
    "amount_due": (
        "balance payable",
        "payment due",
        "net due",
    ),
    "purchase_order": (
        "po #",
        "po",
        "p o no",
        "p o number",
        "customer order number",
    ),
}

WEAK_ALIASES = {
    "date",
    "invoice",
    "total",
    "totals",
    "po",
}

BLOCKING_LABELS = (
    "due date",
    "payment due date",
    "order date",
    "purchase date",
    "shipping date",
    "ship date",
    "delivery date",
    "statement date",
    "customer number",
    "customer no",
    "customer id",
    "account number",
    "account no",
    "reference number",
    "reference no",
    "tracking number",
    "subtotal",
    "sub total",
    "total tax",
    "sales tax",
    "tax total",
    "total quantity",
    "total items",
    "total weight",
    "total discount",
    "total shipping",
    "unit price",
    "quantity",
    "tax",
    "discount",
    "freight",
    "shipping",
    "previous balance",
    "amount paid",
)

IDENTIFIER_PATTERN = re.compile(
    r"[A-Z0-9][A-Z0-9./_-]{0,39}",
    flags=re.IGNORECASE,
)

CURRENCY_PATTERN = re.compile(
    r"[$\u00A3\u20AC\u20B9]|"
    r"\b(?:USD|GBP|EUR|INR)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class OCRLine:
    key: tuple
    words: tuple
    bbox: dict


@dataclass(frozen=True)
class Label:
    field_name: str
    alias: str
    line_index: int
    start: int
    end: int
    bbox: dict
    specificity: float


@dataclass(frozen=True)
class Candidate:
    field_name: str
    raw_text: str
    normalized_text: str
    bbox: dict
    confidence: float
    score: float
    token_ids: tuple
    label: str
    relation: str


def load_field_config(path=CONFIG_PATH):
    with path.open(encoding="utf-8-sig") as file:
        config = json.load(file)

    if config.get("selection_status") != "finalized":
        raise ValueError("Field configuration is not finalized")

    if set(config["selected_fields"]) != set(FIELD_NAMES):
        raise ValueError("Unexpected selected extraction fields")

    return config


def union_bbox(words):
    if not words:
        raise ValueError("Cannot construct an empty bounding box")

    return {
        "xmin": min(word["bbox"]["xmin"] for word in words),
        "ymin": min(word["bbox"]["ymin"] for word in words),
        "xmax": max(word["bbox"]["xmax"] for word in words),
        "ymax": max(word["bbox"]["ymax"] for word in words),
    }


def box_width(box):
    return box["xmax"] - box["xmin"]


def box_height(box):
    return box["ymax"] - box["ymin"]


def horizontal_overlap(first, second):
    return max(
        0,
        min(first["xmax"], second["xmax"])
        - max(first["xmin"], second["xmin"]),
    )


def vertical_overlap(first, second):
    return max(
        0,
        min(first["ymax"], second["ymax"])
        - max(first["ymin"], second["ymin"]),
    )


def canonical_label(text):
    text = clean_text(text).casefold()

    text = text.replace("#", " number ")

    text = re.sub(
        r"\bp\s*\.\s*o\s*\.?",
        "po",
        text,
    )

    text = re.sub(r"[^a-z0-9]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def group_ocr_lines(words):
    groups = defaultdict(list)

    for word in words:
        key = (
            word["page_number"],
            word["block_number"],
            word["paragraph_number"],
            word["line_number"],
        )

        groups[key].append(word)

    lines = []

    for key, line_words in groups.items():
        ordered = tuple(
            sorted(
                line_words,
                key=lambda word: (
                    word["bbox"]["xmin"],
                    word["word_number"],
                    word["token_id"],
                ),
            )
        )

        lines.append(
            OCRLine(
                key=key,
                words=ordered,
                bbox=union_bbox(ordered),
            )
        )

    return sorted(
        lines,
        key=lambda line: (
            line.key[0],
            line.bbox["ymin"],
            line.bbox["xmin"],
            line.key,
        ),
    )


def build_alias_index(config):
    aliases = {}

    for field_name in FIELD_NAMES:
        configured = config["fields"][field_name]["key_aliases"]

        combined = (
            list(configured)
            + list(EXTRA_ALIASES.get(field_name, ()))
        )

        for alias in combined:
            canonical = canonical_label(alias)

            if not canonical:
                continue

            previous = aliases.get(canonical)

            if previous and previous != field_name:
                raise ValueError(
                    f"Conflicting field alias: {canonical}"
                )

            aliases[canonical] = field_name

    for alias in BLOCKING_LABELS:
        aliases.setdefault(
            canonical_label(alias),
            "__blocked__",
        )

    return aliases


def label_specificity(alias):
    if alias in WEAK_ALIASES:
        return 0.55

    return min(
        1.0,
        0.80 + 0.05 * len(alias.split()),
    )


def detect_labels(lines, aliases):
    labels = []

    max_tokens = max(
        len(alias.split())
        for alias in aliases
    ) + 2

    for line_index, line in enumerate(lines):
        words = line.words
        position = 0

        while position < len(words):
            best = None

            limit = min(
                len(words),
                position + max_tokens,
            )

            for end in range(limit, position, -1):
                segment = words[position:end]

                text = " ".join(
                    word["text"] for word in segment
                )

                alias = canonical_label(text)

                if alias not in aliases:
                    continue

                best = Label(
                    field_name=aliases[alias],
                    alias=alias,
                    line_index=line_index,
                    start=position,
                    end=end,
                    bbox=union_bbox(segment),
                    specificity=label_specificity(alias),
                )

                break

            if best is None:
                position += 1
                continue

            labels.append(best)

            position = best.end

    return labels


def clean_value(text):
    text = clean_text(text)

    text = text.strip(" \t:;|=")

    return text


def validate_identifier(text):
    if not text:
        return None

    compact = re.sub(
        r"\s*([./_-])\s*",
        r"\1",
        text,
    )

    if not IDENTIFIER_PATTERN.fullmatch(compact):
        return None

    if not any(character.isdigit() for character in compact):
        return None

    if normalize_field("invoice_date", compact) is not None:
        return None

    if re.fullmatch(r"\d+\.\d{2}", compact):
        return None

    return compact


def validate_value(field_name, raw_text):
    text = clean_value(raw_text)

    if not text:
        return None

    if field_name in IDENTIFIER_FIELDS:
        identifier = validate_identifier(text)

        if identifier is None:
            return None

        return normalize_field(
            field_name,
            identifier,
        )

    if field_name == "invoice_date":
        return normalize_field(
            field_name,
            text,
        )

    if field_name in AMOUNT_FIELDS:
        return normalize_field(
            field_name,
            text,
        )

    raise ValueError(
        f"Unsupported extraction field: {field_name}"
    )


def tokens_are_contiguous(words):
    if len(words) < 2:
        return True

    heights = [
        box_height(word["bbox"])
        for word in words
    ]

    allowed_gap = max(
        12.0,
        2.0 * mean(heights),
    )

    for first, second in zip(words, words[1:]):
        gap = (
            second["bbox"]["xmin"]
            - first["bbox"]["xmax"]
        )

        if gap > allowed_gap:
            return False

    return True


def is_separator(word):
    return bool(
        re.fullmatch(
            r"[:;|=#]+",
            word["text"].strip(),
        )
    )


def candidate_windows(words, field_name):
    maximum = {
        "invoice_number": 4,
        "purchase_order": 4,
        "invoice_date": 5,
        "total_amount": 4,
        "amount_due": 4,
    }[field_name]

    for start in range(min(len(words), 8)):
        if is_separator(words[start]):
            continue

        for end in range(
            start + 1,
            min(len(words), start + maximum) + 1,
        ):
            segment = words[start:end]

            if not tokens_are_contiguous(segment):
                break

            if is_separator(segment[-1]):
                continue

            raw_text = " ".join(
                word["text"] for word in segment
            )

            normalized = validate_value(
                field_name,
                raw_text,
            )

            if normalized is None:
                continue

            yield segment, raw_text, normalized, start


def same_line_region(label, lines, labels_by_line):
    line = lines[label.line_index]

    stop = len(line.words)

    for other in labels_by_line[label.line_index]:
        if other.start >= label.end:
            stop = min(stop, other.start)

    return line.words[label.end:stop]


def unlabelled_regions(line, labels):
    start = 0

    for label in sorted(
        labels,
        key=lambda item: item.start,
    ):
        if start < label.start:
            yield line.words[start:label.start]

        start = max(start, label.end)

    if start < len(line.words):
        yield line.words[start:]


def spatial_relation(label_box, value_box, width, height):
    label_height = max(
        1,
        box_height(label_box),
    )

    overlap = vertical_overlap(
        label_box,
        value_box,
    )

    minimum_height = max(
        1,
        min(
            box_height(label_box),
            box_height(value_box),
        ),
    )

    horizontal_gap = (
        value_box["xmin"]
        - label_box["xmax"]
    )

    if (
        overlap / minimum_height >= 0.45
        and horizontal_gap >= -0.25 * label_height
        and horizontal_gap <= 0.60 * width
    ):
        distance = max(
            0.0,
            horizontal_gap / width,
        )

        return "right", distance

    vertical_gap = (
        value_box["ymin"]
        - label_box["ymax"]
    )

    x_overlap = horizontal_overlap(
        label_box,
        value_box,
    )

    x_difference = abs(
        value_box["xmin"]
        - label_box["xmin"]
    )

    maximum_vertical_gap = min(
        0.07 * height,
        max(20, 3.5 * label_height),
    )

    if (
        -0.15 * label_height
        <= vertical_gap
        <= maximum_vertical_gap
        and (
            x_overlap > 0
            or x_difference <= 2 * label_height
        )
    ):
        distance = (
            max(0.0, vertical_gap / height)
            + x_difference / width
        )

        return "below", distance

    return None


def has_intervening_label(
    label,
    candidate_box,
    other_labels,
    relation,
):
    for other in other_labels:
        if other == label:
            continue

        box = other.bbox

        if relation in {"right", "same_line"}:
            if (
                label.bbox["xmax"]
                <= box["xmin"]
                < candidate_box["xmin"]
                and vertical_overlap(
                    box,
                    candidate_box,
                ) > 0
            ):
                return True

        elif relation == "below":
            if (
                label.bbox["ymax"]
                <= box["ymin"]
                < candidate_box["ymin"]
                and horizontal_overlap(
                    box,
                    candidate_box,
                ) > 0
            ):
                return True

    return False


def rank_candidate(
    label,
    words,
    raw_text,
    relation,
    distance,
    skipped_tokens,
):
    confidence = mean(
        word["confidence"]
        for word in words
    ) / 100.0

    relation_score = {
        "same_line": 1.0,
        "right": 0.85,
        "below": 0.70,
    }[relation]

    score = (
        4.0 * label.specificity
        + 2.0 * relation_score
        + confidence
        - 3.0 * distance
        - 0.18 * skipped_tokens
    )

    if label.field_name in AMOUNT_FIELDS:
        if re.search(r"\.\d{2}(?!\d)", raw_text):
            score += 0.65

        if CURRENCY_PATTERN.search(raw_text):
            score += 0.35

    if label.field_name == "invoice_date":
        if re.search(r"\b\d{4}\b", raw_text):
            score += 0.15

    if label.field_name in IDENTIFIER_FIELDS:
        if re.search(r"[A-Za-z]", raw_text):
            score += 0.10

    return round(score, 8), round(confidence, 6)


def build_candidates(
    label,
    lines,
    all_labels,
    labels_by_line,
    width,
    height,
):
    candidates = []

    def add_region(region, same_line=False):
        for (
            words,
            raw_text,
            normalized,
            skipped,
        ) in candidate_windows(
            region,
            label.field_name,
        ):
            bbox = union_bbox(words)

            spatial = spatial_relation(
                label.bbox,
                bbox,
                width,
                height,
            )

            if spatial is None:
                continue

            relation, distance = spatial

            if same_line:
                if relation != "right":
                    continue

                relation = "same_line"

            if has_intervening_label(
                label,
                bbox,
                all_labels,
                relation,
            ):
                continue

            if label.alias in WEAK_ALIASES:
                if skipped > 1:
                    continue

                if distance > 0.20:
                    continue

            score, confidence = rank_candidate(
                label,
                words,
                raw_text,
                relation,
                distance,
                skipped,
            )

            candidates.append(
                Candidate(
                    field_name=label.field_name,
                    raw_text=raw_text,
                    normalized_text=normalized,
                    bbox=bbox,
                    confidence=confidence,
                    score=score,
                    token_ids=tuple(
                        word["token_id"]
                        for word in words
                    ),
                    label=label.alias,
                    relation=relation,
                )
            )

    region = same_line_region(
        label,
        lines,
        labels_by_line,
    )

    add_region(
        region,
        same_line=True,
    )

    for index, line in enumerate(lines):
        if index == label.line_index:
            continue

        if spatial_relation(
            label.bbox,
            line.bbox,
            width,
            height,
        ) is None:
            continue

        other_labels = labels_by_line[index]

        if other_labels:
            continue

        for region in unlabelled_regions(
            line,
            other_labels,
        ):
            add_region(region)

    return candidates


def candidate_sort_key(candidate):
    return (
        -candidate.score,
        -candidate.confidence,
        candidate.bbox["ymin"],
        candidate.bbox["xmin"],
        candidate.token_ids,
    )


def select_candidates(candidates):
    by_field = defaultdict(list)

    for candidate in candidates:
        by_field[candidate.field_name].append(candidate)

    selected = {}
    used_tokens = set()

    ordered_fields = sorted(
        by_field,
        key=lambda field: (
            candidate_sort_key(
                min(
                    by_field[field],
                    key=candidate_sort_key,
                )
            ),
            field,
        ),
    )

    for field_name in ordered_fields:
        ranked = sorted(
            by_field[field_name],
            key=candidate_sort_key,
        )

        for candidate in ranked:
            if used_tokens.intersection(
                candidate.token_ids
            ):
                continue

            selected[field_name] = candidate

            used_tokens.update(
                candidate.token_ids
            )

            break

    return [
        selected[field_name]
        for field_name in FIELD_NAMES
        if field_name in selected
    ]


class BaselineExtractor:
    def __init__(self, config=None):
        self.config = (
            load_field_config()
            if config is None
            else config
        )

        self.aliases = build_alias_index(
            self.config
        )

    def extract_candidates(self, ocr_result):
        if ocr_result.get("dataset_split") != "development":
            raise ValueError(
                "Only development OCR results are permitted"
            )

        if ocr_result.get("page_number") != 1:
            raise ValueError(
                "Only original PDF page 1 is permitted"
            )

        if ocr_result.get("ocr_completed") is not True:
            raise ValueError("OCR was not completed")

        if ocr_result.get("status") not in {
            "completed",
            "completed_with_warnings",
            "no_valid_words",
        }:
            raise ValueError("Unsupported OCR status")

        words = ocr_result["words"]

        if not words:
            return []

        width = ocr_result["image_width"]
        height = ocr_result["image_height"]

        if width <= 0 or height <= 0:
            raise ValueError("Invalid image dimensions")

        lines = group_ocr_lines(words)

        labels = detect_labels(
            lines,
            self.aliases,
        )

        labels_by_line = defaultdict(list)

        for label in labels:
            labels_by_line[label.line_index].append(
                label
            )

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

    def extract(self, ocr_result):
        candidates = self.extract_candidates(
            ocr_result
        )

        selected = select_candidates(candidates)

        return [
            {
                "field_name": candidate.field_name,
                "raw_text": candidate.raw_text,
                "normalized_text": (
                    candidate.normalized_text
                ),
                "page_number": 1,
                "bbox": candidate.bbox,
                "confidence": candidate.confidence,
            }
            for candidate in selected
        ]

    def predict(self, ocr_result):
        started = time.perf_counter()

        fields = self.extract(ocr_result)

        errors = []

        status = "success"

        if ocr_result["status"] == "no_valid_words":
            status = "partial"
            errors.append(
                "OCR completed without valid words"
            )

        elif (
            ocr_result["status"]
            == "completed_with_warnings"
        ):
            status = "partial"
            errors.append(
                "OCR completed with invalid or malformed rows"
            )

        return {
            "schema_version": "1.0",
            "document_id": ocr_result["document_id"],
            "dataset_split": "development",
            "method": "baseline",
            "status": status,
            "processing_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "pages_processed": [1],
            "fields": fields,
            "errors": errors,
        }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Development-only rule-based invoice extraction"
        )
    )

    parser.add_argument(
        "--document-id",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--show-values",
        action="store_true",
    )

    args = parser.parse_args()

    from ocr_engine import OCREngine
    from validate_predictions import PredictionValidator

    document_ids = list(
        dict.fromkeys(args.document_id)
    )

    try:
        engine = OCREngine()
        extractor = BaselineExtractor()
        validator = PredictionValidator()

        for document_id in document_ids:
            engine.validate_document(
                document_id,
                1,
            )

    except Exception as error:
        print(
            f"INITIALIZATION FAILED: {error}",
            file=sys.stderr,
        )
        return 1

    completed = 0
    failed = 0
    partial = 0
    total_fields = 0

    field_counts = {
        field_name: 0
        for field_name in FIELD_NAMES
    }

    print("\nBASELINE EXTRACTION")
    print("=" * 75)
    print("Dataset split: development")
    print("Page scope: 1")
    print("Documents requested:", len(document_ids))
    print("Ground-truth annotations required: False")

    for document_id in document_ids:
        try:
            ocr_result = engine.recognize(
                document_id,
                page_number=1,
            )

            prediction = extractor.predict(
                ocr_result
            )

            validator.validate_or_raise(
                prediction
            )

            completed += 1

            partial += int(
                prediction["status"] == "partial"
            )

            fields = prediction["fields"]

            total_fields += len(fields)

            print(
                f"\n{document_id} | "
                f"status={prediction['status']} | "
                f"cache={ocr_result['cache_status']} | "
                f"fields={len(fields)}"
            )

            for field in fields:
                field_counts[
                    field["field_name"]
                ] += 1

                print(
                    f"  {field['field_name']} | "
                    f"confidence={field['confidence']:.4f}"
                )

                if args.show_values:
                    print(
                        "    Raw:",
                        field["raw_text"],
                    )

                    print(
                        "    Normalized:",
                        field["normalized_text"],
                    )

                    print(
                        "    Bounding box:",
                        field["bbox"],
                    )

        except Exception as error:
            failed += 1

            print(
                f"{document_id} | FAILED | {error}",
                file=sys.stderr,
            )

    print("\nBASELINE EXTRACTION SUMMARY")
    print("=" * 75)
    print("Documents requested:", len(document_ids))
    print("Documents processed:", completed)
    print("Partial documents:", partial)
    print("Failed documents:", failed)
    print("Total extracted fields:", total_fields)

    for field_name, count in field_counts.items():
        print(f"{field_name}: {count}")

    print("Test documents processed: False")
    print("Annotation files accessed: False")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())