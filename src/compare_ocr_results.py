
import argparse
import re
import sys

from datetime import datetime, timezone
from pathlib import Path

import verify_ocr as core
from ocr_engine import OCREngine


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "ocr_verification"
EVIDENCE_DIR = ROOT / "evidence" / "ocr_verification"


def compare_run(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("Invalid verification run ID")

    summary_path = REPORT_DIR / run_id / "summary.json"

    output_path = (
        REPORT_DIR
        / run_id
        / "reusable_engine_comparison.json"
    )

    if output_path.exists():
        raise FileExistsError(
            "Comparison report already exists; "
            "refusing to overwrite"
        )

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Verification summary not found: {summary_path}"
        )

    summary, summary_hash = core.load_json(summary_path)

    if summary.get("verification_passed") is not True:
        raise ValueError("Original OCR verification failed")

    if summary.get("dataset_split") != "development":
        raise ValueError("Development verification required")

    if summary.get("run_id") != run_id:
        raise ValueError("Verification run identity mismatch")

    engine = OCREngine()

    split_hash = engine.context["provenance"]["split_sha256"]

    if summary["provenance"]["split_sha256"] != split_hash:
        raise ValueError("Frozen split checksum mismatch")

    documents = summary["documents"]

    if not documents:
        raise ValueError("No verification documents found")

    document_ids = [
        document["document_id"]
        for document in documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate verification documents")

    for document_id in document_ids:
        engine.validate_document(document_id, 1)

    results = []
    evidence_hashes = {}

    print("\nOCR REGRESSION COMPARISON")
    print("=" * 80)
    print(f"Source verification run: {run_id}")
    print(f"Documents to compare: {len(documents)}")
    print("Dataset scope: development")
    print("Page scope: 1")
    print("=" * 80)

    for document in documents:
        document_id = document["document_id"]

        pages = document["pages"]

        if len(pages) != 1 or pages[0]["page_number"] != 1:
            raise ValueError(
                f"Expected first-page verification: {document_id}"
            )

        previous = pages[0]

        if previous.get("verification_passed") is not True:
            raise ValueError(
                f"Original page verification failed: {document_id}"
            )

        previous_words_path = (
            EVIDENCE_DIR
            / run_id
            / document_id
            / "page_001"
            / "ocr_words.json"
        )

        if not previous_words_path.is_file():
            raise FileNotFoundError(previous_words_path)

        previous_words, words_hash = core.load_json(
            previous_words_path
        )

        if words_hash != previous["outputs"]["words"]["sha256"]:
            raise ValueError(
                f"Original OCR evidence changed: {document_id}"
            )

        evidence_hashes[previous_words_path] = words_hash

        if previous_words["document_id"] != document_id:
            raise ValueError(
                f"Original word identity mismatch: {document_id}"
            )

        if previous_words["page_number"] != 1:
            raise ValueError(
                f"Original word page mismatch: {document_id}"
            )

        old_words = previous_words["words"]

        if len(old_words) != previous["word_count"]:
            raise ValueError(
                f"Original word count mismatch: {document_id}"
            )

        current = engine.recognize(document_id)

        new_words = current["words"]

        image_matches = (
            previous["image_sha256"]
            == current["image_sha256"]
        )

        dimensions_match = (
            previous["image_width"]
            == current["image_width"]
            and previous["image_height"]
            == current["image_height"]
        )

        word_count_matches = (
            previous["word_count"]
            == current["word_count"]
        )

        tokens_match = old_words == new_words

        word_text_matches = (
            [word["text"] for word in old_words]
            == [word["text"] for word in new_words]
        )

        bounding_boxes_match = (
            [word["bbox"] for word in old_words]
            == [word["bbox"] for word in new_words]
        )

        token_confidences_match = (
            [word["confidence"] for word in old_words]
            == [word["confidence"] for word in new_words]
        )

        text_matches = (
            core.reconstruct_text(old_words)
            == current["text"]
        )

        confidence_matches = (
            previous["mean_word_confidence"]
            == current["confidence_statistics"][
                "mean_word_confidence"
            ]
        )

        token_statistics_match = (
            previous["token_statistics"]
            == current["token_statistics"]
        )

        raw_tsv_matches = (
            previous["outputs"]["raw_tsv"]["sha256"]
            == current["raw_tsv_sha256"]
        )

        status_matches = (
            previous["status"] == current["status"]
        )

        checks = {
            "image_checksum_matches": image_matches,
            "image_dimensions_match": dimensions_match,
            "word_count_matches": word_count_matches,
            "all_token_records_match": tokens_match,
            "word_text_matches": word_text_matches,
            "bounding_boxes_match": bounding_boxes_match,
            "token_confidences_match": token_confidences_match,
            "reconstructed_text_matches": text_matches,
            "mean_confidence_matches": confidence_matches,
            "token_statistics_match": token_statistics_match,
            "raw_tsv_checksum_matches": raw_tsv_matches,
            "status_matches": status_matches,
        }

        passed = all(checks.values())

        failed_checks = [
            name
            for name, value in checks.items()
            if not value
        ]

        results.append({
            "document_id": document_id,
            "page_number": 1,
            "previous_word_count": previous["word_count"],
            "current_word_count": current["word_count"],
            "previous_mean_confidence": previous[
                "mean_word_confidence"
            ],
            "current_mean_confidence": current[
                "confidence_statistics"
            ]["mean_word_confidence"],
            "cache_status": current["cache_status"],
            "checks": checks,
            "checks_passed": sum(checks.values()),
            "checks_total": len(checks),
            "failed_checks": failed_checks,
            "comparison_passed": passed,
        })

        print(
            f"{document_id} | "
            f"previous={previous['word_count']} | "
            f"current={current['word_count']} | "
            f"checks={sum(checks.values())}/{len(checks)} | "
            f"cache={current['cache_status']} | "
            f"passed={passed}"
        )

        if failed_checks:
            print(
                "  Failed checks: "
                + ", ".join(failed_checks)
            )

    if core.sha256_file(summary_path) != summary_hash:
        raise ValueError(
            "Original verification summary changed"
        )

    for path, expected_hash in evidence_hashes.items():
        if core.sha256_file(path) != expected_hash:
            raise ValueError(
                f"Original OCR evidence changed: {path.name}"
            )

    if core.sha256_file(core.SPLIT_PATH) != split_hash:
        raise ValueError(
            "Frozen dataset split changed during comparison"
        )

    passed_count = sum(
        item["comparison_passed"]
        for item in results
    )

    total_checks = sum(
        item["checks_total"]
        for item in results
    )

    passed_checks = sum(
        item["checks_passed"]
        for item in results
    )

    previous_total_words = sum(
        item["previous_word_count"]
        for item in results
    )

    current_total_words = sum(
        item["current_word_count"]
        for item in results
    )

    report = {
        "source_run_id": run_id,
        "source_summary_sha256": summary_hash,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_split": "development",
        "split_sha256": split_hash,
        "comparison_scope": (
            "First-page reusable OCR regression comparison"
        ),
        "ocr_configuration": dict(engine.configuration),
        "ocr_implementation": dict(engine.implementation),
        "documents_compared": len(results),
        "documents_passed": passed_count,
        "documents_failed": len(results) - passed_count,
        "checks_total": total_checks,
        "checks_passed": passed_checks,
        "checks_failed": total_checks - passed_checks,
        "previous_total_words": previous_total_words,
        "current_total_words": current_total_words,
        "source_evidence_unchanged": True,
        "test_documents_processed": False,
        "annotation_files_accessed": False,
        "recognition_accuracy_measured": False,
        "comparison_passed": (
            passed_count == len(results)
        ),
        "results": results,
    }

    core.save_json(output_path, report)

    print("\nREGRESSION SUMMARY")
    print("=" * 80)
    print("Documents compared:", len(results))
    print("Documents passed:", passed_count)
    print("Documents failed:", len(results) - passed_count)
    print("Total checks:", total_checks)
    print("Checks passed:", passed_checks)
    print("Checks failed:", total_checks - passed_checks)
    print("Previous total words:", previous_total_words)
    print("Current total words:", current_total_words)
    print("Source evidence unchanged: True")
    print("Test documents processed: False")
    print("Annotation files accessed: False")
    print("Comparison passed:", report["comparison_passed"])
    print("Report:", output_path.relative_to(ROOT))

    return 0 if report["comparison_passed"] else 1


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare reusable OCR with verified OCR evidence"
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Existing OCR verification run identifier",
    )

    args = parser.parse_args()

    try:
        return compare_run(args.run_id)

    except KeyboardInterrupt:
        print(
            "\nComparison cancelled.",
            file=sys.stderr,
        )
        return 130

    except Exception as error:
        print(
            f"COMPARISON FAILED: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
