import argparse
import copy
import hashlib
import json
import math
import re
import sys

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from baseline_extractor import (
    BaselineExtractor,
    validate_value,
)

from normalize_fields import normalize_field
from ocr_engine import OCREngine
from validate_predictions import PredictionValidator


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"

FIELD_CONFIG_PATH = ROOT / "schemas" / "field_config.json"

SCHEMA_PATH = ROOT / "schemas" / "prediction.schema.json"

SAMPLE_PATH = (
    ROOT
    / "reports"
    / "ocr_verification"
    / "baseline_sample_v1"
    / "summary.json"
)

OUTPUT_ROOT = (
    ROOT
    / "artifacts"
    / "predictions"
    / "integration"
)

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_FIELD_SHA256 = (
    "3df82ae63c0a85697bd962898953b0475"
    "b33a5e38f2df24489e82afded972a37"
)

EXPECTED_FIELDS = (
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
)

SOURCE_PATHS = (
    SPLIT_PATH,
    FIELD_CONFIG_PATH,
    SCHEMA_PATH,
    SAMPLE_PATH,
    ROOT / "src" / "normalize_fields.py",
    ROOT / "src" / "validate_predictions.py",
    ROOT / "src" / "baseline_extractor.py",
    ROOT / "src" / "ocr_engine.py",
    ROOT / "src" / "verify_ocr.py",
    ROOT / "src" / "verify_baseline_integration.py",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")


def source_fingerprints():
    return {
        path.relative_to(ROOT).as_posix():
            sha256_file(path)
        for path in SOURCE_PATHS
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_run_id(run_id):
    require(
        re.fullmatch(
            r"[A-Za-z0-9_-]{1,80}",
            run_id,
        ) is not None,
        "Invalid run ID.",
    )


def load_context():
    for path in SOURCE_PATHS:
        require(
            path.is_file(),
            f"Required file missing: "
            f"{path.relative_to(ROOT)}",
        )

    split_hash = sha256_file(SPLIT_PATH)
    field_hash = sha256_file(FIELD_CONFIG_PATH)

    require(
        split_hash == EXPECTED_SPLIT_SHA256,
        "Frozen dataset split checksum mismatch.",
    )

    require(
        field_hash == EXPECTED_FIELD_SHA256,
        "Frozen field configuration checksum mismatch.",
    )

    split = load_json(SPLIT_PATH)
    config = load_json(FIELD_CONFIG_PATH)

    development = set(split["development"])
    test = set(split["test"])

    require(
        len(split["development"]) == 200
        and len(development) == 200,
        "Expected 200 unique development documents.",
    )

    require(
        len(split["test"]) == 150
        and len(test) == 150,
        "Expected 150 unique test documents.",
    )

    require(
        not development.intersection(test),
        "Development and test splits overlap.",
    )

    require(
        tuple(config["selected_fields"])
        == EXPECTED_FIELDS,
        "Selected fields do not match "
        "frozen configuration.",
    )

    sample = load_json(SAMPLE_PATH)

    require(
        sample.get("run_id") == "baseline_sample_v1",
        "Unexpected source OCR verification run.",
    )

    require(
        sample.get("dataset_split") == "development",
        "Source OCR sample is not development-only.",
    )

    require(
        sample.get("verification_passed") is True,
        "Source OCR verification did not pass.",
    )

    require(
        sample.get("test_documents_processed") is False,
        "Source OCR report indicates test processing.",
    )

    require(
        sample.get("annotation_files_accessed") is False,
        "Source OCR report indicates annotation access.",
    )

    require(
        sample.get("requested_page_number") == 1,
        "Source OCR sample is not first-page-only.",
    )

    provenance = sample.get("provenance", {})

    require(
        isinstance(provenance, dict),
        "Invalid source sample provenance.",
    )

    sample_split_hash = provenance.get("split_sha256")

    require(
        isinstance(sample_split_hash, str)
        and bool(sample_split_hash.strip()),
        "Source sample split checksum missing.",
    )

    require(
        sample_split_hash == split_hash,
        "Source sample split checksum mismatch.",
    )

    top_level_hash = sample.get("split_sha256")

    if top_level_hash is not None:
        require(
            top_level_hash == sample_split_hash,
            "Conflicting source sample split checksums.",
        )

    require(
        provenance.get("development_count") == 200,
        "Source sample development count mismatch.",
    )

    require(
        provenance.get("test_count") == 150,
        "Source sample test count mismatch.",
    )

    require(
        provenance.get("source_ids_verified") is True,
        "Source dataset IDs were not verified.",
    )

    documents = sample.get("documents")

    require(
        isinstance(documents, list),
        "Invalid source sample document records.",
    )

    document_ids = [
        document["document_id"]
        for document in documents
    ]

    require(
        len(document_ids) == 5
        and len(set(document_ids)) == 5,
        "Expected five unique sample documents.",
    )

    require(
        set(document_ids).issubset(development),
        "Sample contains non-development documents.",
    )

    require(
        not set(document_ids).intersection(test),
        "Sample contains held-out documents.",
    )

    for document in documents:
        document_id = document["document_id"]

        require(
            document.get("verification_passed") is True,
            f"Source verification failed for "
            f"{document_id}.",
        )

        pages = document.get("pages", [])

        require(
            len(pages) == 1,
            f"Expected one verified page for "
            f"{document_id}.",
        )

        page = pages[0]

        require(
            page.get("page_number") == 1,
            f"Unexpected source page for "
            f"{document_id}.",
        )

        require(
            page.get("verification_passed") is True,
            f"Source page verification failed for "
            f"{document_id}.",
        )

        require(
            page.get("split_sha256") == split_hash,
            f"Source page split checksum mismatch for "
            f"{document_id}.",
        )

    return {
        "split": split,
        "split_sha256": split_hash,
        "field_config_sha256": field_hash,
        "source_sample_sha256":
            sha256_file(SAMPLE_PATH),
        "source_sample_split_sha256":
            sample_split_hash,
        "document_ids": document_ids,
        "selected_fields": list(EXPECTED_FIELDS),
    }


def validate_field_integration(field, ocr_result):
    field_name = field["field_name"]

    require(
        field_name in EXPECTED_FIELDS,
        f"Unexpected field: {field_name}",
    )

    raw_text = field["raw_text"]
    normalized_text = field["normalized_text"]

    require(
        isinstance(raw_text, str)
        and bool(raw_text.strip()),
        f"Empty raw value for {field_name}.",
    )

    require(
        isinstance(normalized_text, str)
        and bool(normalized_text.strip()),
        f"Empty normalized value for {field_name}.",
    )

    direct_normalized = normalize_field(
        field_name,
        raw_text,
    )

    expected_normalized = validate_value(
        field_name,
        raw_text,
    )

    require(
        expected_normalized is not None,
        f"Candidate validation failed for {field_name}.",
    )

    require(
        normalized_text == expected_normalized,
        f"Candidate normalization mismatch "
        f"for {field_name}.",
    )

    normalized_again = normalize_field(
        field_name,
        normalized_text,
    )

    require(
        normalized_again == normalized_text,
        f"Stored normalized value is not stable "
        f"for {field_name}.",
    )

    confidence = field["confidence"]

    require(
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and math.isfinite(confidence)
        and 0 <= confidence <= 1,
        f"Invalid confidence for {field_name}.",
    )

    require(
        field["page_number"] == 1,
        f"Unexpected page for {field_name}.",
    )

    bbox = field["bbox"]

    xmin = bbox["xmin"]
    ymin = bbox["ymin"]
    xmax = bbox["xmax"]
    ymax = bbox["ymax"]

    require(
        all(
            isinstance(value, int)
            and not isinstance(value, bool)
            for value in (xmin, ymin, xmax, ymax)
        ),
        f"Non-integer bounding box for {field_name}.",
    )

    require(
        0 <= xmin < xmax <= ocr_result["image_width"],
        f"Invalid horizontal geometry for {field_name}.",
    )

    require(
        0 <= ymin < ymax <= ocr_result["image_height"],
        f"Invalid vertical geometry for {field_name}.",
    )

    return {
        "field_name": field_name,
        "candidate_normalization_matches": True,
        "direct_normalization_matches": (
            direct_normalized == normalized_text
        ),
        "candidate_transformation_applied": (
            direct_normalized != normalized_text
        ),
        "normalized_value_stable": True,
        "confidence_valid": True,
        "geometry_valid": True,
    }


def stable_prediction(prediction):
    result = copy.deepcopy(prediction)

    result.pop(
        "processing_time_seconds",
        None,
    )

    return result


def run_negative_checks(
    validator,
    predictions,
):
    source = next(
        (
            prediction
            for prediction in predictions
            if prediction["fields"]
        ),
        None,
    )

    require(
        source is not None,
        "No extracted fields available "
        "for negative validation checks.",
    )

    cases = []

    def add_record_case(name, modified):
        errors = validator.validate(modified)

        cases.append({
            "name": name,
            "invalid_prediction_rejected": bool(errors),
            "validation_error_count": len(errors),
        })

    modified = copy.deepcopy(source)
    modified["fields"][0]["confidence"] = 1.5

    add_record_case(
        "confidence_above_one",
        modified,
    )

    modified = copy.deepcopy(source)
    modified["fields"][0]["confidence"] = -0.1

    add_record_case(
        "negative_confidence",
        modified,
    )

    modified = copy.deepcopy(source)
    modified["fields"][0]["bbox"]["xmin"] = -1

    add_record_case(
        "negative_bbox_coordinate",
        modified,
    )

    modified = copy.deepcopy(source)

    modified["fields"][0]["bbox"]["xmax"] = (
        modified["fields"][0]["bbox"]["xmin"]
    )

    add_record_case(
        "zero_width_bbox",
        modified,
    )

    modified = copy.deepcopy(source)

    modified["fields"][0]["bbox"]["xmax"] = (
        1000000000
    )

    add_record_case(
        "out_of_bounds_bbox",
        modified,
    )

    modified = copy.deepcopy(source)

    modified["fields"][0]["field_name"] = (
        "unsupported_field"
    )

    add_record_case(
        "unselected_field",
        modified,
    )

    modified = copy.deepcopy(source)

    modified["fields"].append(
        copy.deepcopy(
            modified["fields"][0]
        )
    )

    add_record_case(
        "duplicate_field_prediction",
        modified,
    )

    modified = copy.deepcopy(source)
    modified["dataset_split"] = "test"

    add_record_case(
        "incorrect_dataset_split",
        modified,
    )

    modified = copy.deepcopy(source)
    modified.pop("schema_version")

    add_record_case(
        "missing_required_property",
        modified,
    )

    modified = copy.deepcopy(source)
    modified["status"] = "failed"
    modified["fields"] = []
    modified["errors"] = []

    add_record_case(
        "failure_without_error",
        modified,
    )

    duplicated = copy.deepcopy(predictions)

    duplicated.append(
        copy.deepcopy(predictions[0])
    )

    errors = validator.validate_batch(
        duplicated,
        expected_split="development",
        expected_method="baseline",
        require_complete=False,
    )

    cases.append({
        "name": "duplicate_document_record",
        "invalid_prediction_rejected": bool(errors),
        "validation_error_count": len(errors),
    })

    errors = validator.validate_batch(
        predictions,
        expected_split="development",
        expected_method="baseline",
        require_complete=True,
    )

    cases.append({
        "name": "incomplete_development_batch",
        "invalid_prediction_rejected": bool(errors),
        "validation_error_count": len(errors),
    })

    modified_batch = copy.deepcopy(predictions)

    modified_batch[0]["method"] = "improved"

    errors = validator.validate_batch(
        modified_batch,
        expected_split="development",
        expected_method="baseline",
        require_complete=False,
    )

    cases.append({
        "name": "incorrect_extraction_method",
        "invalid_prediction_rejected": bool(errors),
        "validation_error_count": len(errors),
    })

    return cases


def verify_integration(run_id):
    validate_run_id(run_id)

    output_dir = OUTPUT_ROOT / run_id

    require(
        not output_dir.exists(),
        f"Run '{run_id}' already exists; "
        "use a new run ID.",
    )

    started_at = timestamp()

    context = load_context()

    fingerprints_before = source_fingerprints()

    engine = OCREngine()
    extractor = BaselineExtractor()
    validator = PredictionValidator()

    require(
        engine.context["provenance"]["split_sha256"]
        == context["split_sha256"],
        "OCR engine split checksum mismatch.",
    )

    document_ids = context["document_ids"]

    for document_id in document_ids:
        engine.validate_document(document_id, 1)

    predictions = []
    document_reports = []
    normalization_checks = []

    field_counts = Counter({
        field: 0
        for field in EXPECTED_FIELDS
    })

    candidate_transformation_counts = Counter({
        field: 0
        for field in EXPECTED_FIELDS
    })

    print("\nBASELINE INTEGRATION VERIFICATION")
    print("=" * 75)
    print(f"Run ID: {run_id}")
    print("Dataset split: development")
    print(f"Documents selected: {len(document_ids)}")
    print("Page scope: 1")
    print("Frozen split checksum verified: True")
    print("Source sample provenance verified: True")
    print("Field configuration checksum verified: True")
    print("Ground-truth annotations required: False")
    print("=" * 75)

    for document_id in document_ids:
        ocr_result = engine.recognize(
            document_id,
            page_number=1,
        )

        require(
            ocr_result["document_id"] == document_id,
            "OCR document identity mismatch.",
        )

        require(
            ocr_result["dataset_split"] == "development",
            "OCR result belongs to unexpected split.",
        )

        require(
            ocr_result["page_number"] == 1,
            "Unexpected OCR page.",
        )

        require(
            ocr_result["ocr_completed"] is True,
            f"OCR incomplete for {document_id}.",
        )

        require(
            ocr_result.get("cache_status") == "hit",
            f"Expected existing OCR cache hit "
            f"for {document_id}.",
        )

        prediction = extractor.predict(
            ocr_result
        )

        validator.validate_or_raise(
            prediction
        )

        require(
            prediction["document_id"] == document_id,
            "Prediction document identity mismatch.",
        )

        require(
            prediction["dataset_split"] == "development",
            "Prediction split mismatch.",
        )

        require(
            prediction["method"] == "baseline",
            "Unexpected extraction method.",
        )

        require(
            prediction["status"] == "success",
            f"Unexpected prediction status "
            f"for {document_id}.",
        )

        require(
            prediction["pages_processed"] == [1],
            "Unexpected processed page scope.",
        )

        seen_fields = set()
        document_transformations = 0

        for field in prediction["fields"]:
            normalization_check = (
                validate_field_integration(
                    field,
                    ocr_result,
                )
            )

            normalization_check["document_id"] = (
                document_id
            )

            normalization_checks.append(
                normalization_check
            )

            field_name = field["field_name"]

            require(
                field_name not in seen_fields,
                f"Repeated baseline field: {field_name}",
            )

            seen_fields.add(field_name)
            field_counts[field_name] += 1

            if normalization_check[
                "candidate_transformation_applied"
            ]:
                candidate_transformation_counts[
                    field_name
                ] += 1

                document_transformations += 1

        repeated_prediction = extractor.predict(
            ocr_result
        )

        validator.validate_or_raise(
            repeated_prediction
        )

        deterministic = (
            stable_prediction(prediction)
            == stable_prediction(repeated_prediction)
        )

        require(
            deterministic,
            f"Non-deterministic prediction "
            f"for {document_id}.",
        )

        predictions.append(prediction)

        document_reports.append({
            "document_id": document_id,
            "status": prediction["status"],
            "cache_status": ocr_result["cache_status"],
            "field_count": len(prediction["fields"]),
            "field_names": [
                field["field_name"]
                for field in prediction["fields"]
            ],
            "schema_validation_passed": True,
            "normalization_validation_passed": True,
            "geometry_validation_passed": True,
            "candidate_transformations_applied":
                document_transformations,
            "deterministic_prediction": deterministic,
        })

        print(
            f"{document_id} | "
            f"fields={len(prediction['fields'])} | "
            f"cache={ocr_result['cache_status']} | "
            f"validation=PASS | "
            f"transformations={document_transformations} | "
            f"deterministic={deterministic}"
        )

    batch_errors = validator.validate_batch(
        predictions,
        expected_split="development",
        expected_method="baseline",
        require_complete=False,
    )

    require(
        not batch_errors,
        f"Integration batch validation failed "
        f"with {len(batch_errors)} errors.",
    )

    prediction_ids = [
        prediction["document_id"]
        for prediction in predictions
    ]

    require(
        len(prediction_ids) == len(document_ids)
        and set(prediction_ids) == set(document_ids),
        "Integration prediction coverage mismatch.",
    )

    require(
        len(normalization_checks)
        == sum(field_counts.values()),
        "Normalization check accounting mismatch.",
    )

    predictions_before_negative_checks = (
        copy.deepcopy(predictions)
    )

    negative_checks = run_negative_checks(
        validator,
        predictions,
    )

    require(
        predictions == predictions_before_negative_checks,
        "Original predictions changed during "
        "negative validation checks.",
    )

    require(
        len(negative_checks) == 13,
        "Unexpected negative validation check count.",
    )

    negative_passed = sum(
        case["invalid_prediction_rejected"]
        for case in negative_checks
    )

    fingerprints_after = source_fingerprints()

    require(
        fingerprints_before == fingerprints_after,
        "Source files changed during integration.",
    )

    total_fields = sum(
        field_counts.values()
    )

    candidate_matches = sum(
        check["candidate_normalization_matches"]
        for check in normalization_checks
    )

    direct_matches = sum(
        check["direct_normalization_matches"]
        for check in normalization_checks
    )

    stable_values = sum(
        check["normalized_value_stable"]
        for check in normalization_checks
    )

    total_transformations = sum(
        candidate_transformation_counts.values()
    )

    require(
        direct_matches + total_transformations
        == total_fields,
        "Normalization transformation "
        "accounting mismatch.",
    )

    cache_hits = sum(
        document["cache_status"] == "hit"
        for document in document_reports
    )

    deterministic_documents = sum(
        document["deterministic_prediction"]
        for document in document_reports
    )

    integration_passed = (
        len(predictions) == len(document_ids)
        and cache_hits == len(document_ids)
        and deterministic_documents == len(document_ids)
        and not batch_errors
        and total_fields > 0
        and candidate_matches == total_fields
        and stable_values == total_fields
        and negative_passed == len(negative_checks)
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    prediction_path = (
        output_dir / "predictions.json"
    )

    save_json(
        prediction_path,
        predictions,
    )

    summary = {
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": timestamp(),
        "dataset_split": "development",
        "method": "baseline",
        "page_scope": [1],

        "split_sha256":
            context["split_sha256"],

        "field_config_sha256":
            context["field_config_sha256"],

        "source_sample_run_id":
            "baseline_sample_v1",

        "source_sample_sha256":
            context["source_sample_sha256"],

        "source_sample_split_sha256":
            context["source_sample_split_sha256"],

        "source_sample_provenance_verified":
            True,

        "selected_fields":
            context["selected_fields"],

        "documents_requested":
            len(document_ids),

        "documents_validated":
            len(predictions),

        "cache_hits":
            cache_hits,

        "total_extracted_fields":
            total_fields,

        "field_prediction_counts":
            dict(field_counts),

        "normalization_checks_total":
            len(normalization_checks),

        "candidate_normalization_matches":
            candidate_matches,

        "direct_normalization_matches":
            direct_matches,

        "candidate_transformations_applied":
            total_transformations,

        "candidate_transformation_counts":
            dict(candidate_transformation_counts),

        "normalized_values_stable":
            stable_values,

        "normalization_checks":
            normalization_checks,

        "batch_validation_errors":
            len(batch_errors),

        "deterministic_documents":
            deterministic_documents,

        "negative_checks_total":
            len(negative_checks),

        "negative_checks_passed":
            negative_passed,

        "negative_checks_failed":
            len(negative_checks) - negative_passed,

        "negative_checks":
            negative_checks,

        "original_predictions_unchanged":
            True,

        "documents":
            document_reports,

        "source_fingerprints":
            fingerprints_before,

        "source_files_unchanged":
            True,

        "prediction_file":
            prediction_path.relative_to(ROOT).as_posix(),

        "prediction_sha256":
            sha256_file(prediction_path),

        "annotation_files_accessed":
            False,

        "test_documents_processed":
            False,

        "recognition_accuracy_measured":
            False,

        "extraction_accuracy_measured":
            False,

        "integration_passed":
            integration_passed,
    }

    summary_path = (
        output_dir / "summary.json"
    )

    save_json(
        summary_path,
        summary,
    )

    print("\nINTEGRATION SUMMARY")
    print("=" * 75)

    print(
        "Documents requested:",
        summary["documents_requested"],
    )

    print(
        "Documents validated:",
        summary["documents_validated"],
    )

    print(
        "Cache hits:",
        summary["cache_hits"],
    )

    print(
        "Total extracted fields:",
        summary["total_extracted_fields"],
    )

    for field_name in EXPECTED_FIELDS:
        print(
            f"{field_name}: "
            f"{field_counts[field_name]}"
        )

    print(
        "Normalization checks:",
        summary["normalization_checks_total"],
    )

    print(
        "Candidate normalization matches:",
        summary["candidate_normalization_matches"],
    )

    print(
        "Direct normalization matches:",
        summary["direct_normalization_matches"],
    )

    print(
        "Candidate transformations applied:",
        summary["candidate_transformations_applied"],
    )

    print(
        "Normalized values stable:",
        summary["normalized_values_stable"],
    )

    print(
        "Batch validation errors:",
        summary["batch_validation_errors"],
    )

    print(
        "Deterministic documents:",
        summary["deterministic_documents"],
    )

    print(
        "Negative validation checks:",
        f"{negative_passed}/{len(negative_checks)}",
    )

    if negative_passed != len(negative_checks):
        print("\nFAILED NEGATIVE CHECKS")

        for case in negative_checks:
            if not case["invalid_prediction_rejected"]:
                print(
                    f"- {case['name']}"
                )

    print(
        "Source sample provenance verified:",
        summary["source_sample_provenance_verified"],
    )

    print(
        "Original predictions unchanged:",
        summary["original_predictions_unchanged"],
    )

    print(
        "Source files unchanged:",
        summary["source_files_unchanged"],
    )

    print("Test documents processed: False")
    print("Annotation files accessed: False")

    print(
        "Integration passed:",
        integration_passed,
    )

    print(
        "Report:",
        summary_path.relative_to(ROOT),
    )

    return 0 if integration_passed else 1


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Verify development baseline extraction, "
            "normalization and prediction validation."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        return verify_integration(
            args.run_id
        )

    except KeyboardInterrupt:
        print("\nIntegration interrupted.")
        return 130

    except Exception as error:
        print(
            f"INTEGRATION FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())