
import argparse
import hashlib
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]

SCHEMA_PATH = ROOT / "schemas" / "prediction.schema.json"
CONFIG_PATH = ROOT / "schemas" / "field_config.json"
SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
SPLIT_REPORT_PATH = ROOT / "reports" / "split_validation.json"
METADATA_PATH = ROOT / "artifacts" / "image_metadata.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class PredictionValidator:
    def __init__(self):
        self.schema = load_json(SCHEMA_PATH)
        self.config = load_json(CONFIG_PATH)
        self.split = load_json(SPLIT_PATH)
        split_report = load_json(SPLIT_REPORT_PATH)

        checksum = hashlib.sha256(
            SPLIT_PATH.read_bytes()
        ).hexdigest()

        if checksum != split_report["split_sha256"]:
            raise RuntimeError("Frozen split checksum mismatch.")

        Draft202012Validator.check_schema(self.schema)

        self.validator = Draft202012Validator(self.schema)

        self.selected_fields = set(
            self.config["selected_fields"]
        )

        schema_fields = set(
            self.schema["$defs"]["field"]["properties"]
            ["field_name"]["enum"]
        )

        if schema_fields != self.selected_fields:
            raise RuntimeError(
                "Schema and field configuration disagree."
            )

        development = self.split["development"]
        test = self.split["test"]

        if len(development) != 200 or len(set(development)) != 200:
            raise RuntimeError("Invalid development split.")

        if len(test) != 150 or len(set(test)) != 150:
            raise RuntimeError("Invalid test split.")

        if set(development) & set(test):
            raise RuntimeError("Split overlap detected.")

        self.split_ids = {
            "development": set(development),
            "test": set(test),
        }

        metadata = load_json(METADATA_PATH)

        self.metadata = {
            item["document_id"]: item
            for item in metadata
        }

        if len(metadata) != len(self.metadata):
            raise RuntimeError("Duplicate image metadata IDs.")

        expected_ids = set(development) | set(test)

        if set(self.metadata) != expected_ids:
            raise RuntimeError("Image metadata coverage mismatch.")

    def validate(self, prediction):
        errors = []

        for error in self.validator.iter_errors(prediction):
            location = ".".join(
                str(part) for part in error.absolute_path
            )

            errors.append(
                f"{location or 'root'}: {error.message}"
            )

        if errors:
            return errors

        document_id = prediction["document_id"]
        split_name = prediction["dataset_split"]

        if document_id not in self.split_ids[split_name]:
            errors.append(
                f"{document_id} does not belong to {split_name}."
            )

        metadata = self.metadata.get(document_id)

        if metadata is None:
            errors.append("Document metadata missing.")
            return errors

        page_metadata = {
            page["page_number"]: page
            for page in metadata["pages"]
        }

        processed_pages = set(
            prediction["pages_processed"]
        )

        if not processed_pages.issubset(page_metadata):
            errors.append("Invalid processed page number.")

        elapsed = prediction["processing_time_seconds"]

        if not math.isfinite(elapsed):
            errors.append("Non-finite processing time.")

        seen = set()

        for index, field in enumerate(prediction["fields"]):
            prefix = f"fields[{index}]"

            if not field["raw_text"].strip():
                errors.append(f"{prefix}: Empty raw text.")

            normalized = field["normalized_text"]

            if normalized is not None and not normalized.strip():
                errors.append(f"{prefix}: Empty normalized text.")

            if field["field_name"] not in self.selected_fields:
                errors.append(f"{prefix}: Unselected field.")

            page_number = field["page_number"]

            if page_number not in processed_pages:
                errors.append(
                    f"{prefix}: Field page was not processed."
                )

            page = page_metadata.get(page_number)

            if page is None:
                errors.append(f"{prefix}: Unknown page.")
                continue

            bbox = field["bbox"]

            xmin = bbox["xmin"]
            ymin = bbox["ymin"]
            xmax = bbox["xmax"]
            ymax = bbox["ymax"]

            coordinates = (xmin, ymin, xmax, ymax)

            if not all(math.isfinite(v) for v in coordinates):
                errors.append(
                    f"{prefix}: Non-finite bounding box."
                )
                continue

            width = page["image_width"]
            height = page["image_height"]

            if not (0 <= xmin < xmax <= width):
                errors.append(
                    f"{prefix}: Invalid horizontal coordinates."
                )

            if not (0 <= ymin < ymax <= height):
                errors.append(
                    f"{prefix}: Invalid vertical coordinates."
                )

            confidence = field["confidence"]

            if confidence is not None:
                if not math.isfinite(confidence):
                    errors.append(
                        f"{prefix}: Non-finite confidence."
                    )

            signature = (
                field["field_name"],
                field["raw_text"],
                page_number,
                coordinates,
            )

            if signature in seen:
                errors.append(
                    f"{prefix}: Exact duplicate field prediction."
                )

            seen.add(signature)

        return errors

    def validate_or_raise(self, prediction):
        errors = self.validate(prediction)

        if errors:
            raise ValueError("\n".join(errors))

    def validate_batch(
        self,
        predictions,
        expected_split,
        expected_method=None,
        require_complete=False,
    ):
        errors = []
        seen_ids = set()

        for index, prediction in enumerate(predictions):
            record_errors = self.validate(prediction)

            if record_errors:
                errors.extend(
                    f"Record {index}: {error}"
                    for error in record_errors
                )
                continue

            document_id = prediction["document_id"]

            if document_id in seen_ids:
                errors.append(
                    f"Duplicate prediction record: {document_id}"
                )

            seen_ids.add(document_id)

            if prediction["dataset_split"] != expected_split:
                errors.append(
                    f"Unexpected split: {document_id}"
                )

            if (
                expected_method
                and prediction["method"] != expected_method
            ):
                errors.append(
                    f"Unexpected method: {document_id}"
                )

        if require_complete:
            expected_ids = self.split_ids[expected_split]

            missing = expected_ids - seen_ids
            unexpected = seen_ids - expected_ids

            if missing:
                errors.append(
                    f"Missing documents: {sorted(missing)}"
                )

            if unexpected:
                errors.append(
                    f"Unexpected documents: {sorted(unexpected)}"
                )

        return errors


def load_predictions(path):
    if path.suffix.lower() == ".jsonl":
        records = []

        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                if line.strip():
                    records.append(json.loads(line))

        return records

    data = load_json(path)

    if isinstance(data, list):
        return data

    return [data]


def main():
    parser = argparse.ArgumentParser(
        description="Validate invoice prediction records"
    )

    parser.add_argument("path", type=Path)

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        required=True,
    )

    parser.add_argument(
        "--method",
        choices=["baseline", "improved", "human_reviewed"],
    )

    parser.add_argument(
        "--require-complete",
        action="store_true",
    )

    args = parser.parse_args()

    validator = PredictionValidator()

    predictions = load_predictions(args.path)

    errors = validator.validate_batch(
        predictions,
        expected_split=args.split,
        expected_method=args.method,
        require_complete=args.require_complete,
    )

    print("\nPREDICTION VALIDATION")
    print("=" * 70)
    print(f"Records: {len(predictions)}")
    print(f"Expected split: {args.split}")
    print(f"Complete split required: {args.require_complete}")
    print(f"Validation errors: {len(errors)}")
    print("Ground-truth annotations accessed: False")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")

        raise SystemExit(1)

    print("Prediction validation passed: True")


if __name__ == "__main__":
    main()
