
import hashlib
import json
from collections import Counter
from pathlib import Path

from analyze_annotations import (
    normalize_label,
    parse_image_dimensions,
    validate_bbox,
)


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
METADATA_PATH = ROOT / "artifacts" / "image_metadata.json"
FIELD_CONFIG_PATH = ROOT / "schemas" / "field_config.json"
ANNOTATION_DIR = ROOT / "data" / "annotations"

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_FIELD_SHA256 = (
    "3df82ae63c0a85697bd962898953b0475b33a5e38f2df24489e82afded972a37"
)

EXPECTED_FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)


def load_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_frozen_context():
    split_hash = sha256_file(SPLIT_PATH)
    field_hash = sha256_file(FIELD_CONFIG_PATH)

    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError("Frozen dataset split checksum mismatch")

    if field_hash != EXPECTED_FIELD_SHA256:
        raise ValueError("Frozen field configuration checksum mismatch")

    split = load_json(SPLIT_PATH)
    field_config = load_json(FIELD_CONFIG_PATH)

    development = split["development"]
    test = split["test"]

    if len(development) != 200 or len(set(development)) != 200:
        raise ValueError("Invalid development split")

    if len(test) != 150 or len(set(test)) != 150:
        raise ValueError("Invalid test split")

    if set(development) & set(test):
        raise ValueError("Dataset split overlap detected")

    selected_fields = tuple(field_config["selected_fields"])

    if set(selected_fields) != set(EXPECTED_FIELDS):
        raise ValueError("Unexpected selected fields")

    metadata = load_json(METADATA_PATH)

    metadata_by_id = {
        document["document_id"]: document
        for document in metadata
    }

    if len(metadata_by_id) != len(metadata):
        raise ValueError("Duplicate metadata document IDs")

    if set(metadata_by_id) != set(development) | set(test):
        raise ValueError("Metadata coverage mismatch")

    return {
        "split": split,
        "split_sha256": split_hash,
        "field_config_sha256": field_hash,
        "selected_fields": selected_fields,
        "metadata": metadata_by_id,
    }


def get_first_page(document_metadata):
    pages = [
        page
        for page in document_metadata["pages"]
        if page["page_number"] == 1
    ]

    if len(pages) != 1:
        raise ValueError("Expected exactly one first-page metadata record")

    page = pages[0]

    width = page["image_width"]
    height = page["image_height"]

    if type(width) is not int or type(height) is not int:
        raise ValueError("Invalid rendered image dimensions")

    if width <= 0 or height <= 0:
        raise ValueError("Non-positive rendered image dimensions")

    return page


def parse_annotation(
    document_id,
    annotation,
    page_metadata,
    selected_fields,
):
    annotation_width, annotation_height = parse_image_dimensions(
        annotation["image_dims"]
    )

    rendered_width = page_metadata["image_width"]
    rendered_height = page_metadata["image_height"]

    dimensions_match = (
        annotation_width == rendered_width
        and annotation_height == rendered_height
    )

    fields = annotation["Fields"]

    if not isinstance(fields, list):
        raise ValueError("Annotation Fields must be a list")

    occurrences = []
    field_counts = Counter()
    invalid_bbox_counts = Counter()
    excluded_groups = {}
    ignored_annotations = 0

    for index, entry in enumerate(fields):
        if not isinstance(entry, dict):
            raise ValueError("Malformed annotation entry")

        value = entry.get("value")

        if not isinstance(value, dict):
            raise ValueError("Malformed annotation value")

        field_name = normalize_label(value.get("label"))

        if field_name not in selected_fields:
            ignored_annotations += 1
            continue

        raw_text = value.get("tag")

        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError(
                f"Missing selected-field annotation text: "
                f"{document_id}, annotation {index}"
            )

        bbox = value.get("bbox")

        bbox_error = validate_bbox(
            bbox,
            annotation_width,
            annotation_height,
        )

        reasons = []

        if bbox_error is not None:
            reasons.append("invalid_ground_truth_bbox")
            invalid_bbox_counts[field_name] += 1

        if not dimensions_match:
            reasons.append("unresolved_coordinate_mismatch")

        if reasons:
            group_reasons = excluded_groups.setdefault(
                field_name,
                set(),
            )
            group_reasons.update(reasons)

        occurrences.append({
            "occurrence_id": f"{document_id}:gt:{index}",
            "document_id": document_id,
            "field_name": field_name,
            "original_label": value.get("label"),
            "raw_text": raw_text,
            "page_number": 1,
            "bbox": bbox,
            "bbox_valid": bbox_error is None,
            "bbox_error": bbox_error,
            "dimensions_match": dimensions_match,
        })

        field_counts[field_name] += 1

    return {
        "document_id": document_id,
        "annotation_dimensions": {
            "width": annotation_width,
            "height": annotation_height,
        },
        "rendered_dimensions": {
            "width": rendered_width,
            "height": rendered_height,
        },
        "dimensions_match": dimensions_match,
        "occurrences": occurrences,
        "field_counts": dict(field_counts),
        "invalid_bbox_counts": dict(invalid_bbox_counts),
        "excluded_groups": {
            field_name: sorted(reasons)
            for field_name, reasons in excluded_groups.items()
        },
        "ignored_annotations": ignored_annotations,
    }


class GroundTruthLoader:
    def __init__(self):
        self.context = load_frozen_context()

    def load(self, dataset_split="development"):
        if dataset_split != "development":
            raise ValueError(
                "Held-out annotation access is disabled during development"
            )

        document_ids = self.context["split"]["development"]

        documents = {}
        annotation_hashes = {}
        field_counts = Counter()
        invalid_bbox_counts = Counter()

        for document_id in document_ids:
            annotation_path = ANNOTATION_DIR / f"{document_id}.json"

            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Missing annotation for {document_id}"
                )

            source_hash = sha256_file(annotation_path)

            annotation = load_json(annotation_path)

            page_metadata = get_first_page(
                self.context["metadata"][document_id]
            )

            document = parse_annotation(
                document_id,
                annotation,
                page_metadata,
                self.context["selected_fields"],
            )

            if sha256_file(annotation_path) != source_hash:
                raise RuntimeError("Annotation changed during loading")

            documents[document_id] = document
            annotation_hashes[document_id] = source_hash

            field_counts.update(document["field_counts"])
            invalid_bbox_counts.update(
                document["invalid_bbox_counts"]
            )

        if len(documents) != 200:
            raise RuntimeError("Incomplete development ground truth")

        return {
            "dataset_split": dataset_split,
            "documents": documents,
            "annotation_sha256": annotation_hashes,
            "selected_fields": list(
                self.context["selected_fields"]
            ),
            "split_sha256": self.context["split_sha256"],
            "field_config_sha256": (
                self.context["field_config_sha256"]
            ),
            "documents_loaded": len(documents),
            "total_occurrences": sum(field_counts.values()),
            "field_counts": dict(field_counts),
            "invalid_bbox_counts": dict(invalid_bbox_counts),
            "dimension_mismatch_documents": sum(
                not document["dimensions_match"]
                for document in documents.values()
            ),
            "excluded_document_field_groups": sum(
                len(document["excluded_groups"])
                for document in documents.values()
            ),
            "test_annotations_accessed": False,
        }


def main():
    loader = GroundTruthLoader()
    ground_truth = loader.load()

    print("\nDEVELOPMENT GROUND TRUTH")
    print("=" * 70)

    print("Documents loaded:", ground_truth["documents_loaded"])
    print("Selected occurrences:", ground_truth["total_occurrences"])

    for field_name in ground_truth["selected_fields"]:
        print(
            f"{field_name}: "
            f"{ground_truth['field_counts'].get(field_name, 0)}"
        )

    print(
        "Invalid selected-field bounding boxes:",
        sum(ground_truth["invalid_bbox_counts"].values()),
    )

    print(
        "Dimension mismatch documents:",
        ground_truth["dimension_mismatch_documents"],
    )

    print(
        "Excluded document-field groups:",
        ground_truth["excluded_document_field_groups"],
    )

    print("Test annotations accessed: False")


if __name__ == "__main__":
    main()
