
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from ocr_engine import OCREngine


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
METADATA_PATH = ROOT / "artifacts" / "image_metadata.json"
REPORT_DIR = ROOT / "reports" / "ocr_batch"

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_DEVELOPMENT_COUNT = 200
EXPECTED_TEST_COUNT = 150


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(path, payload):
    temporary_path = path.with_suffix(".tmp")

    try:
        with temporary_path.open(
            "x",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {path}"
            )

        temporary_path.rename(path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def validate_run_id(run_id):
    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}",
        run_id,
    ):
        raise ValueError("Invalid run ID")

    return run_id


def validate_split():
    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    split_hash = sha256_file(SPLIT_PATH)

    if split_hash != EXPECTED_SPLIT_SHA256:
        raise ValueError(
            "Frozen dataset split checksum mismatch"
        )

    split = load_json(SPLIT_PATH)

    development = split["development"]
    test = split["test"]

    if not isinstance(development, list):
        raise ValueError("Invalid development split")

    if not isinstance(test, list):
        raise ValueError("Invalid test split")

    for document_id in development + test:
        if not isinstance(document_id, str):
            raise ValueError("Invalid document identifier")

        if not re.fullmatch(
            r"[A-Za-z0-9_-]+",
            document_id,
        ):
            raise ValueError("Unsafe document identifier")

    if len(development) != EXPECTED_DEVELOPMENT_COUNT:
        raise ValueError(
            "Expected 200 development documents"
        )

    if len(test) != EXPECTED_TEST_COUNT:
        raise ValueError(
            "Expected 150 test documents"
        )

    if len(set(development)) != len(development):
        raise ValueError(
            "Duplicate development document IDs"
        )

    if len(set(test)) != len(test):
        raise ValueError(
            "Duplicate test document IDs"
        )

    if set(development) & set(test):
        raise ValueError(
            "Development/test overlap detected"
        )

    return development, set(test), split_hash


def select_documents(development, test, requested):
    if requested is None:
        selected = list(development)
    else:
        selected = list(requested)

    if not selected:
        raise ValueError("No documents selected")

    if len(selected) != len(set(selected)):
        raise ValueError(
            "Duplicate requested document IDs"
        )

    development_set = set(development)

    invalid = [
        document_id
        for document_id in selected
        if document_id not in development_set
        or document_id in test
    ]

    if invalid:
        raise ValueError(
            f"Non-development documents requested: {invalid}"
        )

    return selected


def validate_images(document_ids):
    missing = []

    for document_id in document_ids:
        image_path = (
            ROOT
            / "data"
            / "images"
            / document_id
            / "page_001.png"
        )

        if not image_path.is_file():
            missing.append(document_id)

    if missing:
        raise FileNotFoundError(
            f"Missing first-page images: {missing}"
        )


def finite_number(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {name}")

    if not isinstance(value, (int, float)):
        raise ValueError(f"Invalid numeric value: {name}")

    value = float(value)

    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid numeric value: {name}")

    return value


def nonnegative_integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(
            f"Invalid integer value: {name}"
        )

    return value


def failed_record(document_id, error, elapsed):
    return {
        "document_id": document_id,
        "page_number": 1,
        "dataset_split": "development",
        "status": "failed",
        "engine_status": None,
        "cache_status": "unknown",
        "word_count": 0,
        "character_count": 0,
        "confidence_sum": 0.0,
        "mean_word_confidence": None,
        "median_word_confidence": None,
        "minimum_word_confidence": None,
        "maximum_word_confidence": None,
        "high_confidence_word_count": 0,
        "medium_confidence_word_count": 0,
        "low_confidence_word_count": 0,
        "low_confidence_percentage": None,
        "source_ocr_runtime_seconds": None,
        "elapsed_seconds": round(elapsed, 6),
        "has_warnings": False,
        "error": str(error),
    }


def summarize_result(document_id, result, elapsed):
    if result["document_id"] != document_id:
        raise ValueError(
            "OCR result document identity mismatch"
        )

    if result["dataset_split"] != "development":
        raise ValueError(
            "Unexpected OCR result dataset split"
        )

    if result["page_number"] != 1:
        raise ValueError(
            "Unexpected OCR result page"
        )

    engine_status = result["status"]

    if engine_status == "failed":
        record = failed_record(
            document_id,
            result.get("error") or "OCR engine failed",
            elapsed,
        )

        record["engine_status"] = engine_status
        record["cache_status"] = result.get(
            "cache_status",
            "unknown",
        )

        return record

    words = result["words"]

    if not isinstance(words, list):
        raise ValueError("Invalid OCR words collection")

    word_count = nonnegative_integer(
        result["word_count"],
        "word_count",
    )

    if word_count != len(words):
        raise ValueError("OCR word count mismatch")

    character_count = nonnegative_integer(
        result["character_count"],
        "character_count",
    )

    if word_count == 0:
        status = "empty"
    elif engine_status in {
        "completed",
        "completed_with_warnings",
    }:
        status = "completed"
    else:
        raise ValueError(
            f"Unexpected OCR status: {engine_status}"
        )

    confidence = result.get(
        "confidence_statistics",
        {},
    )

    if word_count:
        confidence_sum = finite_number(
            confidence["confidence_sum"],
            "confidence_sum",
        )

        mean_confidence = finite_number(
            confidence["mean_word_confidence"],
            "mean_word_confidence",
        )

        median_confidence = finite_number(
            confidence["median_word_confidence"],
            "median_word_confidence",
        )

        minimum_confidence = finite_number(
            confidence["minimum_word_confidence"],
            "minimum_word_confidence",
        )

        maximum_confidence = finite_number(
            confidence["maximum_word_confidence"],
            "maximum_word_confidence",
        )

        high_count = nonnegative_integer(
            confidence["high_confidence_word_count"],
            "high_confidence_word_count",
        )

        medium_count = nonnegative_integer(
            confidence["medium_confidence_word_count"],
            "medium_confidence_word_count",
        )

        low_count = nonnegative_integer(
            confidence["low_confidence_word_count"],
            "low_confidence_word_count",
        )

        if high_count + medium_count + low_count != word_count:
            raise ValueError(
                "OCR confidence category count mismatch"
            )

        if confidence_sum > word_count * 100 + 0.001:
            raise ValueError(
                "OCR confidence sum exceeds valid range"
            )

        if not (
            0 <= minimum_confidence
            <= mean_confidence
            <= maximum_confidence
            <= 100
        ):
            raise ValueError(
                "Invalid OCR confidence range"
            )

        if not (
            minimum_confidence
            <= median_confidence
            <= maximum_confidence
        ):
            raise ValueError(
                "Invalid median OCR confidence"
            )

        low_percentage = round(
            low_count / word_count * 100,
            4,
        )

    else:
        confidence_sum = 0.0
        mean_confidence = None
        median_confidence = None
        minimum_confidence = None
        maximum_confidence = None
        high_count = 0
        medium_count = 0
        low_count = 0
        low_percentage = None

    token_statistics = result.get(
        "token_statistics",
        {},
    )

    row_issues = result.get("row_issues", [])

    has_warnings = bool(
        engine_status == "completed_with_warnings"
        or result.get("warnings")
        or row_issues
    )

    runtime = finite_number(
        result["ocr_runtime_seconds"],
        "ocr_runtime_seconds",
    )

    return {
        "document_id": document_id,
        "page_number": 1,
        "dataset_split": "development",
        "status": status,
        "engine_status": engine_status,
        "cache_status": result.get(
            "cache_status",
            "unknown",
        ),
        "word_count": word_count,
        "character_count": character_count,
        "confidence_sum": confidence_sum,
        "mean_word_confidence": mean_confidence,
        "median_word_confidence": median_confidence,
        "minimum_word_confidence": minimum_confidence,
        "maximum_word_confidence": maximum_confidence,
        "high_confidence_word_count": high_count,
        "medium_confidence_word_count": medium_count,
        "low_confidence_word_count": low_count,
        "low_confidence_percentage": low_percentage,
        "source_ocr_runtime_seconds": round(runtime, 6),
        "elapsed_seconds": round(elapsed, 6),
        "has_warnings": has_warnings,
        "token_statistics": token_statistics,
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "image_sha256": result["image_sha256"],
        "raw_tsv_sha256": result["raw_tsv_sha256"],
        "error": None,
    }


def percentile(values, fraction):
    if not values:
        return None

    ordered = sorted(values)

    position = (len(ordered) - 1) * fraction

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return round(ordered[lower], 4)

    weight = position - lower

    return round(
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight,
        4,
    )


def distribution(values):
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "maximum": None,
        }

    return {
        "count": len(values),
        "minimum": round(min(values), 4),
        "p25": percentile(values, 0.25),
        "median": round(
            statistics.median(values),
            4,
        ),
        "mean": round(
            statistics.mean(values),
            4,
        ),
        "p75": percentile(values, 0.75),
        "maximum": round(max(values), 4),
    }


def aggregate_results(records):
    completed = [
        record
        for record in records
        if record["status"] == "completed"
    ]

    empty = [
        record
        for record in records
        if record["status"] == "empty"
    ]

    failed = [
        record
        for record in records
        if record["status"] == "failed"
    ]

    cache_counts = Counter(
        record["cache_status"]
        for record in records
    )

    total_words = sum(
        record["word_count"]
        for record in completed
    )

    total_characters = sum(
        record["character_count"]
        for record in completed
    )

    confidence_sum = math.fsum(
        record["confidence_sum"]
        for record in completed
    )

    high_count = sum(
        record["high_confidence_word_count"]
        for record in completed
    )

    medium_count = sum(
        record["medium_confidence_word_count"]
        for record in completed
    )

    low_count = sum(
        record["low_confidence_word_count"]
        for record in completed
    )

    document_confidences = [
        record["mean_word_confidence"]
        for record in completed
    ]

    word_counts = [
        record["word_count"]
        for record in completed
    ]

    confidence_bands = {
        "0_to_below_25": 0,
        "25_to_below_50": 0,
        "50_to_below_75": 0,
        "75_to_100": 0,
    }

    for confidence in document_confidences:
        if confidence < 25:
            confidence_bands["0_to_below_25"] += 1
        elif confidence < 50:
            confidence_bands["25_to_below_50"] += 1
        elif confidence < 75:
            confidence_bands["50_to_below_75"] += 1
        else:
            confidence_bands["75_to_100"] += 1

    lowest_confidence_documents = sorted(
        completed,
        key=lambda record: (
            record["mean_word_confidence"],
            record["document_id"],
        ),
    )[:10]

    return {
        "documents_attempted": len(records),
        "documents_completed": len(completed),
        "documents_empty": len(empty),
        "documents_failed": len(failed),
        "documents_with_warnings": sum(
            record["has_warnings"]
            for record in records
        ),
        "successful_document_percentage": round(
            len(completed) / len(records) * 100,
            4,
        ) if records else 0.0,
        "cache_status_counts": dict(cache_counts),
        "cache_hits": cache_counts.get("hit", 0),
        "total_recognized_words": total_words,
        "total_recognized_characters": total_characters,
        "weighted_mean_word_confidence": round(
            confidence_sum / total_words,
            4,
        ) if total_words else None,
        "high_confidence_word_count": high_count,
        "medium_confidence_word_count": medium_count,
        "low_confidence_word_count": low_count,
        "low_confidence_percentage": round(
            low_count / total_words * 100,
            4,
        ) if total_words else None,
        "document_mean_confidence_distribution": (
            distribution(document_confidences)
        ),
        "document_mean_confidence_bands": confidence_bands,
        "word_count_distribution": distribution(word_counts),
        "document_elapsed_seconds_distribution": distribution([
            record["elapsed_seconds"]
            for record in records
        ]),
        "total_document_elapsed_seconds": round(
            math.fsum(
                record["elapsed_seconds"]
                for record in records
            ),
            6,
        ),
        "failed_document_ids": [
            record["document_id"]
            for record in failed
        ],
        "empty_document_ids": [
            record["document_id"]
            for record in empty
        ],
        "lowest_confidence_documents": [
            {
                "document_id": record["document_id"],
                "word_count": record["word_count"],
                "mean_word_confidence": record[
                    "mean_word_confidence"
                ],
                "low_confidence_percentage": record[
                    "low_confidence_percentage"
                ],
            }
            for record in lowest_confidence_documents
        ],
    }


def print_summary(report, report_path):
    aggregate = report["aggregate"]

    print("\nBATCH OCR SUMMARY")
    print("=" * 75)

    print("Run ID:", report["run_id"])
    print("Dataset split:", report["dataset_split"])
    print("Requested documents:", report["documents_requested"])
    print("Documents attempted:", aggregate["documents_attempted"])
    print("Documents completed:", aggregate["documents_completed"])
    print("Documents empty:", aggregate["documents_empty"])
    print("Documents failed:", aggregate["documents_failed"])
    print("Documents with warnings:", aggregate["documents_with_warnings"])
    print("Cache hits:", aggregate["cache_hits"])
    print("Cache status counts:", aggregate["cache_status_counts"])
    print("Total recognized words:", aggregate["total_recognized_words"])
    print(
        "Weighted mean word confidence:",
        aggregate["weighted_mean_word_confidence"],
    )
    print(
        "Low confidence percentage:",
        aggregate["low_confidence_percentage"],
    )
    print(
        "Successful document percentage:",
        aggregate["successful_document_percentage"],
    )
    print("Batch elapsed seconds:", report["batch_elapsed_seconds"])
    print("Full development coverage:", report["full_development_coverage"])
    print("Frozen split unchanged:", report["frozen_split_unchanged"])
    print("Test documents processed:", report["test_documents_processed"])
    print("Annotation files accessed:", report["annotation_files_accessed"])
    print("Batch passed:", report["batch_passed"])
    print("Report:", report_path.relative_to(ROOT))

    if aggregate["failed_document_ids"]:
        print(
            "Failed documents:",
            aggregate["failed_document_ids"],
        )

    if aggregate["empty_document_ids"]:
        print(
            "Empty OCR documents:",
            aggregate["empty_document_ids"],
        )


def run_batch(run_id, requested=None):
    validate_run_id(run_id)

    development, test, split_hash = validate_split()

    selected = select_documents(
        development,
        test,
        requested,
    )

    validate_images(selected)

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(METADATA_PATH)

    metadata_hash = sha256_file(METADATA_PATH)

    run_dir = REPORT_DIR / run_id
    report_path = run_dir / "summary.json"

    if run_dir.exists():
        raise FileExistsError(
            f"Run '{run_id}' already exists. "
            "Use a new run ID."
        )

    started_at = utc_now()
    batch_start = time.perf_counter()

    engine = OCREngine()

    engine_split_hash = engine.context[
        "provenance"
    ]["split_sha256"]

    if engine_split_hash != split_hash:
        raise ValueError(
            "OCR engine split checksum mismatch"
        )

    for document_id in selected:
        engine.validate_document(document_id, 1)

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    print("\nDEVELOPMENT BATCH OCR")
    print("=" * 75)
    print("Run ID:", run_id)
    print("Documents selected:", len(selected))
    print("Dataset scope: development")
    print("Page scope: 1")
    print("Cache reuse: enabled")
    print("Ground-truth annotations: not required")
    print("=" * 75)

    interrupted = False

    try:
        for document_id in tqdm(
            selected,
            desc="Processing development OCR",
            unit="document",
        ):
            document_start = time.perf_counter()

            try:
                result = engine.recognize(document_id)

                elapsed = (
                    time.perf_counter() - document_start
                )

                record = summarize_result(
                    document_id,
                    result,
                    elapsed,
                )

            except Exception as error:
                elapsed = (
                    time.perf_counter() - document_start
                )

                record = failed_record(
                    document_id,
                    error,
                    elapsed,
                )

            records.append(record)

            if record["status"] != "completed":
                tqdm.write(
                    f"{document_id}: "
                    f"{record['status']} | "
                    f"{record['error'] or 'No valid OCR words'}"
                )

    except KeyboardInterrupt:
        interrupted = True

        print(
            "\nBatch interrupted. Saving partial report.",
            file=sys.stderr,
        )

    aggregate = aggregate_results(records)

    attempted_ids = [
        record["document_id"]
        for record in records
    ]

    all_requested_attempted = (
        len(attempted_ids) == len(selected)
        and set(attempted_ids) == set(selected)
        and len(attempted_ids) == len(set(attempted_ids))
    )

    full_development_coverage = (
        all_requested_attempted
        and set(attempted_ids) == set(development)
    )

    frozen_split_unchanged = (
        sha256_file(SPLIT_PATH) == split_hash
    )

    metadata_unchanged = (
        sha256_file(METADATA_PATH) == metadata_hash
    )

    test_documents_processed = bool(
        set(attempted_ids) & test
    )

    batch_passed = (
        not interrupted
        and all_requested_attempted
        and aggregate["documents_failed"] == 0
        and aggregate["documents_empty"] == 0
        and frozen_split_unchanged
        and metadata_unchanged
        and not test_documents_processed
    )

    report = {
        "report_version": "1.0",
        "run_id": run_id,
        "dataset_split": "development",
        "page_number": 1,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "split_sha256": split_hash,
        "image_metadata_sha256": metadata_hash,
        "batch_script_sha256": sha256_file(
            Path(__file__).resolve()
        ),
        "ocr_engine_script_sha256": sha256_file(
            ROOT / "src" / "ocr_engine.py"
        ),
        "ocr_configuration": dict(
            engine.configuration
        ),
        "ocr_implementation": dict(
            engine.implementation
        ),
        "development_count": len(development),
        "test_count": len(test),
        "documents_requested": len(selected),
        "requested_document_ids": selected,
        "all_requested_documents_attempted": (
            all_requested_attempted
        ),
        "full_development_coverage": (
            full_development_coverage
        ),
        "frozen_split_unchanged": (
            frozen_split_unchanged
        ),
        "image_metadata_unchanged": metadata_unchanged,
        "test_documents_processed": (
            test_documents_processed
        ),
        "annotation_files_accessed": False,
        "recognition_accuracy_measured": False,
        "field_extraction_accuracy_measured": False,
        "interrupted": interrupted,
        "batch_passed": batch_passed,
        "batch_elapsed_seconds": round(
            time.perf_counter() - batch_start,
            6,
        ),
        "aggregate": aggregate,
        "documents": records,
    }

    save_json(report_path, report)

    print_summary(report, report_path)

    if interrupted:
        return 130

    return 0 if batch_passed else 1


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Process development invoices using "
            "the reusable OCR engine"
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Unique batch OCR run identifier",
    )

    selection = parser.add_mutually_exclusive_group(
        required=True
    )

    selection.add_argument(
        "--all-development",
        action="store_true",
        help="Process all 200 development documents",
    )

    selection.add_argument(
        "--document-id",
        nargs="+",
        help="Process selected development documents",
    )

    args = parser.parse_args()

    try:
        return run_batch(
            run_id=args.run_id,
            requested=args.document_id,
        )

    except KeyboardInterrupt:
        print(
            "\nBatch cancelled.",
            file=sys.stderr,
        )

        return 130

    except Exception as error:
        print(
            f"BATCH OCR FAILED: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
