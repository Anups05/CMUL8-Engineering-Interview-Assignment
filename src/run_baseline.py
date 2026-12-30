import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from baseline_extractor import BaselineExtractor
from ocr_engine import OCREngine
from validate_predictions import PredictionValidator


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"

METADATA_PATH = ROOT / "artifacts" / "image_metadata.json"

FIELD_CONFIG_PATH = ROOT / "schemas" / "field_config.json"

SCHEMA_PATH = ROOT / "schemas" / "prediction.schema.json"

EVALUATION_CONFIG_PATH = (
    ROOT / "schemas" / "evaluation_config.json"
)

INTEGRATION_DIR = (
    ROOT
    / "artifacts"
    / "predictions"
    / "integration"
    / "baseline_integration_v1"
)

INTEGRATION_SUMMARY_PATH = (
    INTEGRATION_DIR / "summary.json"
)

INTEGRATION_PREDICTIONS_PATH = (
    INTEGRATION_DIR / "predictions.json"
)

OUTPUT_ROOT = (
    ROOT
    / "artifacts"
    / "predictions"
    / "baseline"
    / "development"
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
    METADATA_PATH,
    FIELD_CONFIG_PATH,
    SCHEMA_PATH,
    EVALUATION_CONFIG_PATH,
    INTEGRATION_SUMMARY_PATH,
    INTEGRATION_PREDICTIONS_PATH,
    ROOT / "src" / "ocr_engine.py",
    ROOT / "src" / "verify_ocr.py",
    ROOT / "src" / "baseline_extractor.py",
    ROOT / "src" / "normalize_fields.py",
    ROOT / "src" / "validate_predictions.py",
    ROOT / "src" / "verify_baseline_integration.py",
    ROOT / "src" / "run_baseline.py",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as file:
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
    with path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")


def validate_run_id(run_id):
    require(
        isinstance(run_id, str)
        and re.fullmatch(
            r"[A-Za-z0-9_-]{1,80}",
            run_id,
        ) is not None,
        "Invalid run ID.",
    )


def source_fingerprints():
    fingerprints = {}

    for path in SOURCE_PATHS:
        require(
            path.is_file(),
            f"Required file missing: "
            f"{path.relative_to(ROOT)}",
        )

        fingerprints[
            path.relative_to(ROOT).as_posix()
        ] = sha256_file(path)

    return fingerprints


def validate_split(split):
    development = split["development"]
    test = split["test"]

    require(
        isinstance(development, list)
        and isinstance(test, list),
        "Invalid dataset split structure.",
    )

    require(
        all(
            isinstance(document_id, str)
            and bool(document_id.strip())
            for document_id in development + test
        ),
        "Invalid document ID in dataset split.",
    )

    require(
        len(development) == 200,
        "Expected 200 development documents.",
    )

    require(
        len(test) == 150,
        "Expected 150 test documents.",
    )

    require(
        len(set(development)) == 200,
        "Duplicate development document IDs.",
    )

    require(
        len(set(test)) == 150,
        "Duplicate test document IDs.",
    )

    require(
        not set(development).intersection(test),
        "Development and test splits overlap.",
    )

    return sorted(development)


def load_context():
    fingerprints = source_fingerprints()

    split_hash = sha256_file(SPLIT_PATH)

    field_hash = sha256_file(
        FIELD_CONFIG_PATH
    )

    require(
        split_hash == EXPECTED_SPLIT_SHA256,
        "Frozen dataset split checksum mismatch.",
    )

    require(
        field_hash == EXPECTED_FIELD_SHA256,
        "Frozen field configuration checksum mismatch.",
    )

    split = load_json(SPLIT_PATH)

    document_ids = validate_split(split)

    field_config = load_json(
        FIELD_CONFIG_PATH
    )

    require(
        field_config.get("selection_status")
        == "finalized",
        "Field selection is not finalized.",
    )

    require(
        tuple(field_config["selected_fields"])
        == EXPECTED_FIELDS,
        "Unexpected selected fields.",
    )

    integration = load_json(
        INTEGRATION_SUMMARY_PATH
    )

    require(
        integration.get("run_id")
        == "baseline_integration_v1",
        "Unexpected integration run.",
    )

    require(
        integration.get("integration_passed")
        is True,
        "Baseline integration has not passed.",
    )

    require(
        integration.get("dataset_split")
        == "development",
        "Integration split mismatch.",
    )

    require(
        integration.get("method")
        == "baseline",
        "Integration method mismatch.",
    )

    require(
        integration.get("page_scope") == [1],
        "Integration page scope mismatch.",
    )

    require(
        integration.get("documents_validated") == 5,
        "Unexpected integration document count.",
    )

    require(
        integration.get("negative_checks_total") == 13
        and integration.get("negative_checks_passed") == 13
        and integration.get("negative_checks_failed") == 0,
        "Integration negative checks did not pass.",
    )

    require(
        integration.get("batch_validation_errors") == 0,
        "Integration batch validation errors detected.",
    )

    require(
        integration.get("split_sha256")
        == split_hash,
        "Integration split checksum mismatch.",
    )

    require(
        integration.get("field_config_sha256")
        == field_hash,
        "Integration field checksum mismatch.",
    )

    require(
        integration.get("test_documents_processed")
        is False,
        "Integration report indicates test processing.",
    )

    require(
        integration.get("annotation_files_accessed")
        is False,
        "Integration report indicates annotation access.",
    )

    require(
        integration.get("source_files_unchanged")
        is True,
        "Integration source integrity check failed.",
    )

    require(
        integration.get("original_predictions_unchanged")
        is True,
        "Integration prediction integrity check failed.",
    )

    require(
        sha256_file(INTEGRATION_PREDICTIONS_PATH)
        == integration.get("prediction_sha256"),
        "Integration prediction checksum mismatch.",
    )

    integration_fingerprints = integration.get(
        "source_fingerprints",
        {},
    )

    require(
        isinstance(integration_fingerprints, dict),
        "Invalid integration source fingerprints.",
    )

    required_integrated_sources = (
        "src/ocr_engine.py",
        "src/verify_ocr.py",
        "src/baseline_extractor.py",
        "src/normalize_fields.py",
        "src/validate_predictions.py",
        "src/verify_baseline_integration.py",
        "schemas/prediction.schema.json",
    )

    for relative_path in required_integrated_sources:
        require(
            relative_path in integration_fingerprints,
            f"Integration fingerprint missing: "
            f"{relative_path}",
        )

        require(
            fingerprints[relative_path]
            == integration_fingerprints[relative_path],
            f"Previously integrated source changed: "
            f"{relative_path}",
        )

    integration_predictions = load_json(
        INTEGRATION_PREDICTIONS_PATH
    )

    require(
        isinstance(integration_predictions, list)
        and len(integration_predictions) == 5,
        "Invalid integration prediction structure.",
    )

    integration_ids = [
        prediction["document_id"]
        for prediction in integration_predictions
    ]

    require(
        len(set(integration_ids)) == 5
        and set(integration_ids).issubset(document_ids),
        "Invalid integration document coverage.",
    )

    return {
        "document_ids": document_ids,
        "test_ids": set(split["test"]),
        "split_sha256": split_hash,
        "field_config_sha256": field_hash,
        "image_metadata_sha256":
            sha256_file(METADATA_PATH),
        "schema_sha256":
            sha256_file(SCHEMA_PATH),
        "evaluation_config_sha256":
            sha256_file(EVALUATION_CONFIG_PATH),
        "integration_summary_sha256":
            sha256_file(INTEGRATION_SUMMARY_PATH),
        "integration_prediction_sha256":
            sha256_file(INTEGRATION_PREDICTIONS_PATH),
        "integration_predictions":
            integration_predictions,
        "source_fingerprints":
            fingerprints,
    }


def create_failure_prediction(
    document_id,
    elapsed_seconds,
    error_message,
    pages_processed=None,
):
    require(
        isinstance(elapsed_seconds, (int, float))
        and not isinstance(elapsed_seconds, bool)
        and math.isfinite(elapsed_seconds)
        and elapsed_seconds >= 0,
        "Invalid failure processing time.",
    )

    require(
        isinstance(error_message, str)
        and bool(error_message.strip()),
        "Failure record requires an error message.",
    )

    if pages_processed is None:
        pages_processed = []

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "development",
        "method": "baseline",
        "status": "failed",
        "processing_time_seconds": round(
            elapsed_seconds,
            6,
        ),
        "pages_processed": list(pages_processed),
        "fields": [],
        "errors": [error_message],
    }


def validate_prediction_identity(
    prediction,
    document_id,
):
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
        "Prediction method mismatch.",
    )

    require(
        prediction["status"] in (
            "success",
            "partial",
            "failed",
        ),
        "Unexpected prediction status.",
    )

    require(
        all(
            page == 1
            for page in prediction["pages_processed"]
        ),
        "Unexpected prediction page.",
    )

    if prediction["status"] != "failed":
        require(
            prediction["pages_processed"] == [1],
            "Expected first-page processing.",
        )

    field_names = [
        field["field_name"]
        for field in prediction["fields"]
    ]

    require(
        set(field_names).issubset(EXPECTED_FIELDS),
        "Unexpected predicted field.",
    )

    require(
        len(field_names) == len(set(field_names)),
        "Baseline produced repeated field predictions.",
    )


def process_document(
    document_id,
    engine,
    extractor,
    validator,
):
    started = time.perf_counter()

    ocr_elapsed = 0.0
    extraction_elapsed = 0.0

    cache_status = "unavailable"
    ocr_status = "unavailable"

    recognized_words = 0

    pages_processed = []

    error_stage = None
    error_type = None

    try:
        engine.validate_document(
            document_id,
            1,
        )

    except Exception:
        raise

    try:
        error_stage = "ocr"

        ocr_started = time.perf_counter()

        try:
            ocr_result = engine.recognize(
                document_id,
                page_number=1,
            )

        finally:
            ocr_elapsed = (
                time.perf_counter() - ocr_started
            )

        require(
            ocr_result["document_id"] == document_id,
            "OCR document identity mismatch.",
        )

        require(
            ocr_result["dataset_split"] == "development",
            "OCR split mismatch.",
        )

        require(
            ocr_result["page_number"] == 1,
            "OCR page mismatch.",
        )

        require(
            ocr_result["ocr_completed"] is True,
            "OCR did not complete.",
        )

        pages_processed = [1]

        cache_status = str(
            ocr_result.get(
                "cache_status",
                "unknown",
            )
        )

        ocr_status = str(
            ocr_result.get(
                "status",
                "unknown",
            )
        )

        recognized_words = len(
            ocr_result.get("words", [])
        )

        error_stage = "extraction"

        extraction_started = time.perf_counter()

        try:
            prediction = extractor.predict(
                ocr_result
            )

        finally:
            extraction_elapsed = (
                time.perf_counter()
                - extraction_started
            )

    except Exception as error:
        error_type = type(error).__name__

        prediction = create_failure_prediction(
            document_id=document_id,
            elapsed_seconds=(
                time.perf_counter() - started
            ),
            error_message=(
                f"{error_stage}_failed: "
                f"{error_type}"
            ),
            pages_processed=pages_processed,
        )

    else:
        error_stage = None

    validate_prediction_identity(
        prediction,
        document_id,
    )

    validator.validate_or_raise(
        prediction
    )

    elapsed_seconds = (
        time.perf_counter() - started
    )

    document_report = {
        "document_id": document_id,
        "status": prediction["status"],
        "field_count": len(
            prediction["fields"]
        ),
        "field_names": [
            field["field_name"]
            for field in prediction["fields"]
        ],
        "cache_status": cache_status,
        "ocr_status": ocr_status,
        "recognized_words": recognized_words,
        "ocr_retrieval_seconds": round(
            ocr_elapsed,
            6,
        ),
        "extraction_wall_seconds": round(
            extraction_elapsed,
            6,
        ),
        "prediction_processing_seconds":
            prediction["processing_time_seconds"],
        "pipeline_wall_seconds": round(
            elapsed_seconds,
            6,
        ),
        "error_stage": error_stage,
        "error_type": error_type,
    }

    return prediction, document_report


def stable_prediction(prediction):
    return {
        key: value
        for key, value in prediction.items()
        if key != "processing_time_seconds"
    }


def compare_integration_predictions(
    predictions,
    integration_predictions,
):
    prediction_index = {
        prediction["document_id"]: prediction
        for prediction in predictions
    }

    results = []

    for expected in integration_predictions:
        document_id = expected["document_id"]

        actual = prediction_index.get(
            document_id
        )

        matches = (
            actual is not None
            and stable_prediction(actual)
            == stable_prediction(expected)
        )

        results.append({
            "document_id": document_id,
            "prediction_matches": matches,
        })

    return results


def validate_batch_coverage(
    predictions,
    expected_ids,
    test_ids,
):
    prediction_ids = [
        prediction["document_id"]
        for prediction in predictions
    ]

    require(
        len(prediction_ids) == len(expected_ids),
        "Unexpected prediction record count.",
    )

    require(
        len(prediction_ids)
        == len(set(prediction_ids)),
        "Duplicate prediction document IDs.",
    )

    require(
        set(prediction_ids) == set(expected_ids),
        "Prediction document coverage mismatch.",
    )

    require(
        not set(prediction_ids).intersection(
            test_ids
        ),
        "Held-out prediction detected.",
    )

    require(
        prediction_ids == sorted(prediction_ids),
        "Prediction ordering is not deterministic.",
    )


def summarize_predictions(
    predictions,
    document_reports,
):
    require(
        len(predictions) == len(document_reports),
        "Prediction and report counts differ.",
    )

    require(
        [
            prediction["document_id"]
            for prediction in predictions
        ]
        == [
            report["document_id"]
            for report in document_reports
        ],
        "Prediction and report identities differ.",
    )

    status_counts = Counter({
        "success": 0,
        "partial": 0,
        "failed": 0,
    })

    field_counts = Counter({
        field: 0
        for field in EXPECTED_FIELDS
    })

    field_document_counts = Counter({
        field: 0
        for field in EXPECTED_FIELDS
    })

    confidence_values = {
        field: []
        for field in EXPECTED_FIELDS
    }

    cache_counts = Counter()
    ocr_status_counts = Counter()
    error_counts = Counter()

    documents_with_fields = 0
    documents_without_fields = 0

    successful_without_fields = 0

    for prediction, report in zip(
        predictions,
        document_reports,
    ):
        status = prediction["status"]

        status_counts[status] += 1

        cache_counts[
            report["cache_status"]
        ] += 1

        ocr_status_counts[
            report["ocr_status"]
        ] += 1

        if report.get("error_type"):
            error_key = (
                f"{report['error_stage']}:"
                f"{report['error_type']}"
            )

            error_counts[error_key] += 1

        fields = prediction["fields"]

        if fields:
            documents_with_fields += 1

        else:
            documents_without_fields += 1

            if status == "success":
                successful_without_fields += 1

        seen_fields = set()

        for field in fields:
            field_name = field["field_name"]

            field_counts[field_name] += 1

            seen_fields.add(field_name)

            confidence_values[field_name].append(
                field["confidence"]
            )

        for field_name in seen_fields:
            field_document_counts[
                field_name
            ] += 1

    total_documents = len(predictions)

    total_fields = sum(
        field_counts.values()
    )

    require(
        sum(status_counts.values())
        == total_documents,
        "Status accounting mismatch.",
    )

    require(
        documents_with_fields
        + documents_without_fields
        == total_documents,
        "Document coverage accounting mismatch.",
    )

    require(
        total_fields
        == sum(
            report["field_count"]
            for report in document_reports
        ),
        "Field accounting mismatch.",
    )

    all_confidences = [
        confidence
        for values in confidence_values.values()
        for confidence in values
    ]

    per_field_statistics = {}

    for field_name in EXPECTED_FIELDS:
        values = confidence_values[field_name]

        per_field_statistics[field_name] = {
            "predicted_occurrences":
                field_counts[field_name],
            "documents_with_prediction":
                field_document_counts[field_name],
            "document_prediction_rate_percent": (
                round(
                    100
                    * field_document_counts[field_name]
                    / total_documents,
                    4,
                )
                if total_documents
                else 0.0
            ),
            "mean_confidence": (
                round(
                    sum(values) / len(values),
                    6,
                )
                if values
                else None
            ),
            "minimum_confidence": (
                min(values)
                if values
                else None
            ),
            "maximum_confidence": (
                max(values)
                if values
                else None
            ),
            "low_confidence_predictions": sum(
                value < 0.5
                for value in values
            ),
        }

    pipeline_seconds = sum(
        report["pipeline_wall_seconds"]
        for report in document_reports
    )

    return {
        "total_documents":
            total_documents,
        "status_counts":
            dict(status_counts),
        "documents_with_fields":
            documents_with_fields,
        "documents_without_fields":
            documents_without_fields,
        "successful_documents_without_fields":
            successful_without_fields,
        "total_extracted_fields":
            total_fields,
        "field_prediction_counts":
            dict(field_counts),
        "field_document_counts":
            dict(field_document_counts),
        "per_field_statistics":
            per_field_statistics,
        "mean_fields_per_document": (
            round(
                total_fields / total_documents,
                6,
            )
            if total_documents
            else 0.0
        ),
        "mean_prediction_confidence": (
            round(
                sum(all_confidences)
                / len(all_confidences),
                6,
            )
            if all_confidences
            else None
        ),
        "low_confidence_threshold":
            0.5,
        "low_confidence_predictions": sum(
            value < 0.5
            for value in all_confidences
        ),
        "cache_status_counts":
            dict(cache_counts),
        "ocr_status_counts":
            dict(ocr_status_counts),
        "total_recognized_words": sum(
            report["recognized_words"]
            for report in document_reports
        ),
        "error_counts":
            dict(error_counts),
        "total_ocr_retrieval_seconds": round(
            sum(
                report["ocr_retrieval_seconds"]
                for report in document_reports
            ),
            6,
        ),
        "total_extraction_wall_seconds": round(
            sum(
                report["extraction_wall_seconds"]
                for report in document_reports
            ),
            6,
        ),
        "total_pipeline_wall_seconds":
            round(pipeline_seconds, 6),
        "mean_pipeline_seconds_per_document": (
            round(
                pipeline_seconds
                / total_documents,
                6,
            )
            if total_documents
            else 0.0
        ),
    }


def publish_artifacts(
    output_dir,
    predictions,
    summary,
):
    require(
        not output_dir.exists(),
        f"Run '{output_dir.name}' already exists.",
    )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_",
            dir=output_dir.parent,
        )
    )

    try:
        prediction_path = (
            temporary_dir / "predictions.json"
        )

        save_json(
            prediction_path,
            predictions,
        )

        summary["prediction_file"] = (
            output_dir / "predictions.json"
        ).relative_to(ROOT).as_posix()

        summary["prediction_sha256"] = (
            sha256_file(prediction_path)
        )

        summary["finished_at_utc"] = timestamp()

        save_json(
            temporary_dir / "summary.json",
            summary,
        )

        require(
            not output_dir.exists(),
            "Output run appeared during processing.",
        )

        temporary_dir.rename(
            output_dir
        )

    finally:
        if temporary_dir.exists():
            shutil.rmtree(
                temporary_dir
            )


def run_baseline(run_id):
    validate_run_id(run_id)

    output_dir = OUTPUT_ROOT / run_id

    require(
        not output_dir.exists(),
        f"Run '{run_id}' already exists; "
        "use a new run ID.",
    )

    started_at = timestamp()

    batch_started = time.perf_counter()

    context = load_context()

    document_ids = context["document_ids"]

    engine = OCREngine()
    extractor = BaselineExtractor()
    validator = PredictionValidator()

    require(
        engine.context["provenance"]["split_sha256"]
        == context["split_sha256"],
        "OCR engine split checksum mismatch.",
    )

    for document_id in document_ids:
        engine.validate_document(
            document_id,
            1,
        )

    integration_errors = validator.validate_batch(
        context["integration_predictions"],
        expected_split="development",
        expected_method="baseline",
        require_complete=False,
    )

    require(
        not integration_errors,
        "Saved integration predictions are invalid.",
    )

    print("\nBASELINE DEVELOPMENT BATCH")
    print("=" * 75)
    print(f"Run ID: {run_id}")
    print("Dataset split: development")
    print("Method: baseline")
    print(f"Documents requested: {len(document_ids)}")
    print("Page scope: 1")
    print("Frozen split verified: True")
    print("Frozen field configuration verified: True")
    print("Integration provenance verified: True")
    print("Previously integrated sources unchanged: True")
    print("Ground-truth annotations required: False")
    print("=" * 75)

    predictions = []
    document_reports = []

    for document_id in tqdm(
        document_ids,
        desc="Generating baseline predictions",
        unit="document",
    ):
        prediction, document_report = (
            process_document(
                document_id,
                engine,
                extractor,
                validator,
            )
        )

        predictions.append(
            prediction
        )

        document_reports.append(
            document_report
        )

    validate_batch_coverage(
        predictions,
        document_ids,
        context["test_ids"],
    )

    batch_errors = validator.validate_batch(
        predictions,
        expected_split="development",
        expected_method="baseline",
        require_complete=True,
    )

    require(
        not batch_errors,
        f"Complete batch validation failed "
        f"with {len(batch_errors)} errors.",
    )

    integration_comparison = (
        compare_integration_predictions(
            predictions,
            context["integration_predictions"],
        )
    )

    integration_matches = sum(
        result["prediction_matches"]
        for result in integration_comparison
    )

    require(
        integration_matches
        == len(context["integration_predictions"]),
        "Batch predictions differ from "
        "verified integration predictions.",
    )

    statistics = summarize_predictions(
        predictions,
        document_reports,
    )

    fingerprints_after = (
        source_fingerprints()
    )

    require(
        fingerprints_after
        == context["source_fingerprints"],
        "Source files changed during batch processing.",
    )

    failed_documents = (
        statistics["status_counts"]["failed"]
    )

    summary = {
        "run_id": run_id,
        "started_at_utc": started_at,
        "dataset_split": "development",
        "method": "baseline",
        "page_scope": [1],
        "selected_fields":
            list(EXPECTED_FIELDS),
        "documents_requested":
            len(document_ids),
        "documents_processed":
            len(predictions),
        "documents_validated":
            len(predictions),
        "complete_document_coverage":
            True,
        "batch_validation_errors":
            len(batch_errors),
        "batch_validation_passed":
            True,
        "split_sha256":
            context["split_sha256"],
        "field_config_sha256":
            context["field_config_sha256"],
        "image_metadata_sha256":
            context["image_metadata_sha256"],
        "schema_sha256":
            context["schema_sha256"],
        "evaluation_config_sha256":
            context["evaluation_config_sha256"],
        "integration_summary_sha256":
            context["integration_summary_sha256"],
        "integration_prediction_sha256":
            context["integration_prediction_sha256"],
        "integration_provenance_verified":
            True,
        "integration_comparison_documents":
            len(integration_comparison),
        "integration_comparison_matches":
            integration_matches,
        "integration_comparison":
            integration_comparison,
        "source_fingerprints":
            context["source_fingerprints"],
        "source_files_unchanged":
            True,
        "annotation_files_accessed":
            False,
        "test_documents_processed":
            False,
        "recognition_accuracy_measured":
            False,
        "extraction_accuracy_measured":
            False,
        "statistics":
            statistics,
        "documents":
            document_reports,
        "batch_wall_seconds": round(
            time.perf_counter() - batch_started,
            6,
        ),
        "batch_completed":
            True,
        "all_documents_nonfailed":
            failed_documents == 0,
    }

    publish_artifacts(
        output_dir,
        predictions,
        summary,
    )

    print("\nBASELINE BATCH SUMMARY")
    print("=" * 75)

    print(
        "Documents requested:",
        len(document_ids),
    )

    print(
        "Documents processed:",
        len(predictions),
    )

    print(
        "Documents validated:",
        len(predictions),
    )

    for status in (
        "success",
        "partial",
        "failed",
    ):
        print(
            f"{status.capitalize()} documents:",
            statistics["status_counts"][status],
        )

    print(
        "Documents with fields:",
        statistics["documents_with_fields"],
    )

    print(
        "Documents without fields:",
        statistics["documents_without_fields"],
    )

    print(
        "Total extracted fields:",
        statistics["total_extracted_fields"],
    )

    print("\nFIELD PREDICTION COUNTS")

    for field_name in EXPECTED_FIELDS:
        print(
            f"{field_name}: "
            f"{statistics['field_prediction_counts'][field_name]}"
        )

    print("\nOCR CACHE STATISTICS")

    for status, count in sorted(
        statistics["cache_status_counts"].items()
    ):
        print(
            f"{status}: {count}"
        )

    print(
        "\nMean fields per document:",
        statistics["mean_fields_per_document"],
    )

    print(
        "Mean prediction confidence:",
        statistics["mean_prediction_confidence"],
    )

    print(
        "Low-confidence predictions:",
        statistics["low_confidence_predictions"],
    )

    print(
        "Total recognized words:",
        statistics["total_recognized_words"],
    )

    print(
        "Integration prediction matches:",
        f"{integration_matches}/"
        f"{len(integration_comparison)}",
    )

    print(
        "Batch validation errors:",
        len(batch_errors),
    )

    print(
        "Complete document coverage: True"
    )

    print(
        "Source files unchanged: True"
    )

    print(
        "Annotation files accessed: False"
    )

    print(
        "Test documents processed: False"
    )

    print(
        "Batch wall seconds:",
        summary["batch_wall_seconds"],
    )

    print(
        "Batch completed: True"
    )

    print(
        "All documents nonfailed:",
        summary["all_documents_nonfailed"],
    )

    print(
        "Predictions:",
        (output_dir / "predictions.json")
        .relative_to(ROOT),
    )

    print(
        "Summary:",
        (output_dir / "summary.json")
        .relative_to(ROOT),
    )

    if failed_documents:
        print(
            "\nBatch contains failed document records. "
            "Review the summary before continuing."
        )

        return 2

    return 0


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate baseline predictions for "
            "the complete development dataset."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        return run_baseline(
            args.run_id
        )

    except KeyboardInterrupt:
        print(
            "\nBaseline batch interrupted.",
            file=sys.stderr,
        )

        return 130

    except Exception as error:
        print(
            f"BASELINE BATCH FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())