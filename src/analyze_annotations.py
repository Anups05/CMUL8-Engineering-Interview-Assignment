
import ast
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIR = ROOT / "data" / "annotations"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

SPLIT_PATH = ARTIFACT_DIR / "dataset_split.json"
METADATA_PATH = ARTIFACT_DIR / "image_metadata.json"
SPLIT_REPORT_PATH = REPORT_DIR / "split_validation.json"

OUTPUT_PATH = REPORT_DIR / "development_annotation_analysis.json"

EXPECTED_DEVELOPMENT_COUNT = 200
EXPECTED_TEST_COUNT = 150
MINIMUM_TARGET_FIELDS = 5

FROZEN_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879"
)

TARGET_FIELDS = [
    "invoice_number",
    "invoice_date",
    "due_date",
    "purchase_order",
    "total_amount",
    "total_tax",
    "amount_due",
]

FIELD_ALIASES = {
    "invoice_number": "invoice_number",
    "invoice_no": "invoice_number",
    "invoice_date": "invoice_date",
    "due_date": "due_date",
    "purchase_order": "purchase_order",
    "purchase_order_number": "purchase_order",
    "po_number": "purchase_order",
    "total_amount": "total_amount",
    "total_tax": "total_tax",
    "total_tax_amount": "total_tax",
    "amount_due": "amount_due",
}


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def calculate_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development_ids():
    split = load_json(SPLIT_PATH)
    validation = load_json(SPLIT_REPORT_PATH)

    actual_checksum = calculate_sha256(SPLIT_PATH)

    if actual_checksum != FROZEN_SPLIT_SHA256:
        raise ValueError(
            "Frozen dataset split checksum mismatch"
        )

    if actual_checksum != validation.get("split_sha256"):
        raise ValueError(
            "Split checksum does not match validation report"
        )

    development = split["development"]
    test = split["test"]

    if not isinstance(development, list):
        raise ValueError("Development IDs must be a list")

    if not isinstance(test, list):
        raise ValueError("Test IDs must be a list")

    if len(development) != EXPECTED_DEVELOPMENT_COUNT:
        raise ValueError("Unexpected development split size")

    if len(test) != EXPECTED_TEST_COUNT:
        raise ValueError("Unexpected test split size")

    if not all(
        isinstance(document_id, str)
        and re.fullmatch(r"[A-Za-z0-9_-]+", document_id)
        for document_id in development + test
    ):
        raise ValueError("Invalid document IDs")

    if len(set(development)) != len(development):
        raise ValueError("Repeated development IDs")

    if len(set(test)) != len(test):
        raise ValueError("Repeated test IDs")

    if set(development) & set(test):
        raise ValueError("Development and test overlap")

    return development


def normalize_label(label):
    if not isinstance(label, str):
        return None

    normalized = re.sub(
        r"[\s_-]+",
        "_",
        label.strip().lower(),
    ).strip("_")

    return FIELD_ALIASES.get(normalized)


def parse_image_dimensions(raw_dimensions):
    if isinstance(raw_dimensions, str):
        dimensions = ast.literal_eval(raw_dimensions)
    else:
        dimensions = raw_dimensions

    if not isinstance(dimensions, (list, tuple)):
        raise ValueError("Invalid image_dims structure")

    if len(dimensions) < 2:
        raise ValueError("Incomplete image dimensions")

    height, width = dimensions[:2]

    for dimension in (height, width):
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, (int, float))
            or not math.isfinite(dimension)
            or dimension <= 0
            or int(dimension) != dimension
        ):
            raise ValueError("Invalid image dimension value")

    return int(width), int(height)


def validate_bbox(bbox, width, height):
    if not isinstance(bbox, dict):
        return "missing_or_invalid_bbox"

    required_keys = [
        "xmin",
        "ymin",
        "xmax",
        "ymax",
    ]

    if not all(key in bbox for key in required_keys):
        return "missing_coordinates"

    coordinates = [
        bbox[key]
        for key in required_keys
    ]

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in coordinates
    ):
        return "non_numeric_coordinates"

    xmin, ymin, xmax, ymax = coordinates

    if xmin >= xmax or ymin >= ymax:
        return "invalid_bbox_geometry"

    if (
        xmin < 0
        or ymin < 0
        or xmax > width
        or ymax > height
    ):
        return "bbox_out_of_bounds"

    return None


def load_image_metadata():
    documents = load_json(METADATA_PATH)

    if not isinstance(documents, list):
        raise ValueError("Invalid image metadata structure")

    metadata = {}

    for document in documents:
        document_id = document["document_id"]

        if document_id in metadata:
            raise ValueError(
                f"Duplicate metadata ID: {document_id}"
            )

        metadata[document_id] = document

    return metadata


def analyze_document(document_id, metadata):
    annotation_path = (
        ANNOTATION_DIR / f"{document_id}.json"
    )

    annotation = load_json(annotation_path)

    if not isinstance(annotation, dict):
        raise ValueError("Annotation must be a JSON object")

    width, height = parse_image_dimensions(
        annotation["image_dims"]
    )

    if document_id not in metadata:
        raise ValueError("Document metadata not found")

    document_metadata = metadata[document_id]

    first_page = next(
        (
            page
            for page in document_metadata["pages"]
            if page["page_number"] == 1
        ),
        None,
    )

    if first_page is None:
        raise ValueError("First-page metadata not found")

    actual_width = first_page["image_width"]
    actual_height = first_page["image_height"]

    dimensions_match = (
        width == actual_width
        and height == actual_height
    )

    fields = annotation["Fields"]

    if not isinstance(fields, list):
        raise ValueError("Fields must be a list")

    if not all(isinstance(item, dict) for item in fields):
        raise ValueError("Invalid field entry")

    result = {
        "document_id": document_id,
        "total_annotations": len(fields),
        "raw_label_counts": Counter(),
        "unknown_label_counts": Counter(),
        "unknown_valid_label_counts": Counter(),
        "field_counts": Counter(),
        "valid_field_counts": Counter(),
        "empty_values": [],
        "invalid_bboxes": [],
        "dimension_mismatches": [],
        "repeated_fields": [],
        "missing_keys": 0,
        "empty_annotation": len(fields) == 0,
        "dimensions_match": dimensions_match,
    }

    if not dimensions_match:
        result["dimension_mismatches"].append({
            "document_id": document_id,
            "annotation_width": width,
            "annotation_height": height,
            "rendered_width": actual_width,
            "rendered_height": actual_height,
        })

    for index, item in enumerate(fields):
        key = item.get("key")
        value = item.get("value")

        if not isinstance(key, dict):
            result["missing_keys"] += 1

        if not isinstance(value, dict):
            result["empty_values"].append({
                "document_id": document_id,
                "annotation_index": index,
                "reason": "missing_value_object",
            })

            continue

        raw_label = value.get("label")

        label_display = (
            raw_label
            if isinstance(raw_label, str)
            else str(raw_label)
        )

        result["raw_label_counts"][label_display] += 1

        field_name = normalize_label(raw_label)

        if field_name is None:
            result["unknown_label_counts"][
                label_display
            ] += 1

        text = value.get("tag")

        text_valid = (
            isinstance(text, str)
            and bool(text.strip())
        )

        if not text_valid:
            result["empty_values"].append({
                "document_id": document_id,
                "annotation_index": index,
                "field_name": label_display,
                "reason": "empty_or_invalid_text",
            })

        bbox_error = validate_bbox(
            value.get("bbox"),
            width,
            height,
        )

        if bbox_error:
            result["invalid_bboxes"].append({
                "document_id": document_id,
                "annotation_index": index,
                "field_name": label_display,
                "component": "value",
                "reason": bbox_error,
            })

        if isinstance(key, dict):
            key_error = validate_bbox(
                key.get("bbox"),
                width,
                height,
            )

            if key_error:
                result["invalid_bboxes"].append({
                    "document_id": document_id,
                    "annotation_index": index,
                    "field_name": label_display,
                    "component": "key",
                    "reason": key_error,
                })

        annotation_valid = (
            text_valid
            and bbox_error is None
        )

        if field_name is None:
            if annotation_valid:
                result["unknown_valid_label_counts"][
                    label_display
                ] += 1

            continue

        result["field_counts"][field_name] += 1

        if annotation_valid:
            result["valid_field_counts"][field_name] += 1

    for field_name, count in result["field_counts"].items():
        if count > 1:
            result["repeated_fields"].append({
                "document_id": document_id,
                "field_name": field_name,
                "annotation_count": count,
            })

    return result


def main():
    development_ids = load_development_ids()
    metadata = load_image_metadata()

    raw_label_counts = Counter()
    unknown_label_counts = Counter()
    unknown_valid_label_counts = Counter()

    field_counts = Counter()
    valid_field_counts = Counter()

    raw_label_documents = defaultdict(set)
    unknown_label_documents = defaultdict(set)
    unknown_valid_label_documents = defaultdict(set)

    field_documents = defaultdict(set)
    valid_field_documents = defaultdict(set)
    matching_dimension_field_documents = defaultdict(set)

    empty_values = []
    invalid_bboxes = []
    dimension_mismatches = []
    repeated_fields = []
    missing_annotations = []
    parsing_errors = []
    empty_annotation_documents = []
    documents_without_valid_fields = []

    successful_documents = 0
    total_annotations = 0
    missing_keys = 0

    for document_id in tqdm(
        development_ids,
        desc="Analyzing development annotations",
    ):
        annotation_path = (
            ANNOTATION_DIR / f"{document_id}.json"
        )

        if not annotation_path.is_file():
            missing_annotations.append(document_id)
            continue

        try:
            result = analyze_document(
                document_id,
                metadata,
            )

        except Exception as error:
            parsing_errors.append({
                "document_id": document_id,
                "error_type": type(error).__name__,
                "error": str(error),
            })

            continue

        successful_documents += 1

        total_annotations += result["total_annotations"]
        missing_keys += result["missing_keys"]

        raw_label_counts.update(
            result["raw_label_counts"]
        )

        unknown_label_counts.update(
            result["unknown_label_counts"]
        )

        unknown_valid_label_counts.update(
            result["unknown_valid_label_counts"]
        )

        field_counts.update(
            result["field_counts"]
        )

        valid_field_counts.update(
            result["valid_field_counts"]
        )

        empty_values.extend(
            result["empty_values"]
        )

        invalid_bboxes.extend(
            result["invalid_bboxes"]
        )

        dimension_mismatches.extend(
            result["dimension_mismatches"]
        )

        repeated_fields.extend(
            result["repeated_fields"]
        )

        if result["empty_annotation"]:
            empty_annotation_documents.append(
                document_id
            )

        if not result["valid_field_counts"]:
            documents_without_valid_fields.append(
                document_id
            )

        for label in result["raw_label_counts"]:
            raw_label_documents[label].add(
                document_id
            )

        for label in result["unknown_label_counts"]:
            unknown_label_documents[label].add(
                document_id
            )

        for label in result["unknown_valid_label_counts"]:
            unknown_valid_label_documents[label].add(
                document_id
            )

        for field_name in result["field_counts"]:
            field_documents[field_name].add(
                document_id
            )

        for field_name in result["valid_field_counts"]:
            valid_field_documents[field_name].add(
                document_id
            )

            if result["dimensions_match"]:
                matching_dimension_field_documents[
                    field_name
                ].add(document_id)

    total_documents = len(development_ids)

    field_statistics = []

    for field_name in TARGET_FIELDS:
        documents = len(
            field_documents[field_name]
        )

        valid_documents = len(
            valid_field_documents[field_name]
        )

        matching_dimension_documents = len(
            matching_dimension_field_documents[field_name]
        )

        field_statistics.append({
            "field_name": field_name,
            "annotation_count": field_counts[field_name],
            "valid_annotation_count": (
                valid_field_counts[field_name]
            ),
            "documents_with_field": documents,
            "documents_with_valid_field": valid_documents,
            "documents_without_field": (
                total_documents - documents
            ),
            "documents_without_valid_field": (
                total_documents - valid_documents
            ),
            "documents_with_valid_field_and_matching_dimensions": (
                matching_dimension_documents
            ),
            "coverage_percentage": round(
                documents / total_documents * 100,
                2,
            ),
            "valid_coverage_percentage": round(
                valid_documents / total_documents * 100,
                2,
            ),
        })

    field_statistics.sort(
        key=lambda item: (
            -item["documents_with_valid_field"],
            item["field_name"],
        )
    )

    unknown_label_statistics = []

    for label, count in unknown_label_counts.most_common():
        document_count = len(
            unknown_label_documents[label]
        )

        valid_document_count = len(
            unknown_valid_label_documents[label]
        )

        unknown_label_statistics.append({
            "raw_label": label,
            "annotation_count": count,
            "valid_annotation_count": (
                unknown_valid_label_counts[label]
            ),
            "document_count": document_count,
            "valid_document_count": valid_document_count,
            "coverage_percentage": round(
                document_count / total_documents * 100,
                2,
            ),
            "valid_coverage_percentage": round(
                valid_document_count / total_documents * 100,
                2,
            ),
        })

    recommended_fields = [
        item["field_name"]
        for item in field_statistics
        if item["documents_with_valid_field"] > 0
    ][:MINIMUM_TARGET_FIELDS]

    minimum_field_requirement_met = (
        len(recommended_fields) >= MINIMUM_TARGET_FIELDS
    )

    analysis_successful = (
        successful_documents == EXPECTED_DEVELOPMENT_COUNT
        and not missing_annotations
        and not parsing_errors
    )

    data_quality_issues_found = any([
        empty_values,
        invalid_bboxes,
        dimension_mismatches,
        repeated_fields,
        missing_keys,
        unknown_label_counts,
        missing_annotations,
        parsing_errors,
        empty_annotation_documents,
        documents_without_valid_fields,
    ])

    report = {
        "analysis_version": "2.0",
        "dataset_split": "development",
        "expected_documents": EXPECTED_DEVELOPMENT_COUNT,
        "documents_analyzed": successful_documents,
        "test_annotations_accessed": False,
        "split_sha256": calculate_sha256(SPLIT_PATH),
        "image_metadata_sha256": calculate_sha256(
            METADATA_PATH
        ),
        "bbox_validation_coordinate_space": (
            "original_annotation"
        ),
        "annotation_coordinate_alignment_verified": False,
        "assumed_annotation_page": 1,
        "total_annotations": total_annotations,
        "raw_label_counts": dict(raw_label_counts),
        "raw_label_document_counts": {
            label: len(documents)
            for label, documents
            in raw_label_documents.items()
        },
        "unknown_label_counts": dict(
            unknown_label_counts
        ),
        "unknown_label_statistics": (
            unknown_label_statistics
        ),
        "field_aliases": FIELD_ALIASES,
        "field_statistics": field_statistics,
        "recommended_fields": recommended_fields,
        "recommended_field_count": len(
            recommended_fields
        ),
        "minimum_field_requirement_met": (
            minimum_field_requirement_met
        ),
        "recommendation_finalized": False,
        "missing_key_count": missing_keys,
        "empty_value_count": len(empty_values),
        "invalid_bbox_count": len(invalid_bboxes),
        "dimension_mismatch_count": len(
            dimension_mismatches
        ),
        "repeated_field_count": len(repeated_fields),
        "missing_annotation_count": len(
            missing_annotations
        ),
        "parsing_error_count": len(parsing_errors),
        "empty_annotation_document_count": len(
            empty_annotation_documents
        ),
        "documents_without_valid_fields_count": len(
            documents_without_valid_fields
        ),
        "empty_values": empty_values,
        "invalid_bboxes": invalid_bboxes,
        "dimension_mismatches": dimension_mismatches,
        "repeated_fields": repeated_fields,
        "missing_annotations": missing_annotations,
        "parsing_errors": parsing_errors,
        "empty_annotation_documents": (
            empty_annotation_documents
        ),
        "documents_without_valid_fields": (
            documents_without_valid_fields
        ),
        "data_quality_issues_found": (
            data_quality_issues_found
        ),
        "analysis_successful": analysis_successful,
    }

    save_json(OUTPUT_PATH, report)

    print("\nDEVELOPMENT ANNOTATION ANALYSIS")
    print("=" * 80)

    print(f"Expected documents: {total_documents}")
    print(f"Documents analyzed: {successful_documents}")
    print(f"Total annotations: {total_annotations}")
    print("Frozen split checksum verified: True")
    print("Test annotations accessed: False")

    print("\nORIGINAL DATASET LABELS")
    print("-" * 80)

    for label, count in raw_label_counts.most_common():
        print(
            f"{label:<30}"
            f"Annotations: {count:<6}"
            f"Documents: {len(raw_label_documents[label])}"
        )

    print("\nFIELD COVERAGE")
    print("-" * 80)

    print(
        f"{'Field':<22}"
        f"{'Documents':>12}"
        f"{'Valid':>12}"
        f"{'Dim Match':>12}"
        f"{'Valid %':>12}"
    )

    print("-" * 80)

    for item in field_statistics:
        print(
            f"{item['field_name']:<22}"
            f"{item['documents_with_field']:>12}"
            f"{item['documents_with_valid_field']:>12}"
            f"{item['documents_with_valid_field_and_matching_dimensions']:>12}"
            f"{item['valid_coverage_percentage']:>11.2f}%"
        )

    print("\nUNKNOWN LABELS")
    print("-" * 80)

    if unknown_label_statistics:
        for item in unknown_label_statistics:
            print(
                f"{item['raw_label']:<30}"
                f"Annotations: {item['annotation_count']:<6}"
                f"Valid documents: {item['valid_document_count']}"
            )
    else:
        print("No unknown labels found")

    print("\nDATA QUALITY SUMMARY")
    print("-" * 80)

    print(f"Missing annotations: {len(missing_annotations)}")
    print(f"Parsing errors: {len(parsing_errors)}")
    print(f"Empty values: {len(empty_values)}")
    print(f"Invalid bounding boxes: {len(invalid_bboxes)}")
    print(f"Dimension mismatches: {len(dimension_mismatches)}")
    print(f"Repeated fields: {len(repeated_fields)}")
    print(f"Missing keys: {missing_keys}")

    print(
        "Empty annotation documents: "
        f"{len(empty_annotation_documents)}"
    )

    print(
        "Documents without valid target fields: "
        f"{len(documents_without_valid_fields)}"
    )

    print(
        "Data quality issues found: "
        f"{data_quality_issues_found}"
    )

    print("\nPROVISIONAL RECOMMENDED FIELDS")
    print("-" * 80)

    for index, field_name in enumerate(
        recommended_fields,
        1,
    ):
        print(f"{index}. {field_name}")

    print(
        "\nMinimum field requirement met: "
        f"{minimum_field_requirement_met}"
    )

    print("Field selection finalized: False")
    print("Visual alignment verified: False")

    if unknown_label_counts:
        print(
            "\nWARNING: Review unknown labels "
            "before finalizing field selection."
        )

    if dimension_mismatches:
        print(
            "\nWARNING: Investigate dimension "
            "mismatches in Step 5.5."
        )

    if not minimum_field_requirement_met:
        print(
            "\nWARNING: Fewer than five recognized "
            "fields have valid annotations."
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")

    print(
        f"Analysis successful: {analysis_successful}"
    )

    if not analysis_successful:
        raise SystemExit(
            "Annotation analysis requires investigation"
        )

    print(
        "\nDevelopment annotation analysis "
        "completed successfully"
    )


if __name__ == "__main__":
    main()
