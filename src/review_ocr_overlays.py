
import argparse
import hashlib
import json
import os
import re
import sys

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "ocr_verification"
EVIDENCE_DIR = ROOT / "evidence" / "ocr_verification"
IMAGE_DIR = ROOT / "data" / "images"
SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b143"
    "ef08fd5f610a8b0fa296021c8879"
)

OBSERVATIONS = {
    "ffcy0002": (
        "Scan noise, false text detections, missed invoice "
        "date and imperfect identifier recognition."
    ),
    "ffpm0094": (
        "Punch-hole noise and archival identifier detections. "
        "Multiple subtotals and monetary candidates."
    ),
    "fgwd0023": (
        "Shaded table headings missed and horizontal "
        "border detected as text."
    ),
    "fflb0108": (
        "Circled amount due, shaded label and "
        "handwritten content largely missed."
    ),
    "fhkc0141": (
        "Fragmented identifiers and scan artifacts. "
        "Document is a purchase order."
    ),
}


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def open_image(path):
    if os.name == "nt":
        os.startfile(str(path))
    else:
        with Image.open(path) as image:
            image.show()


def get_decision():
    while True:
        decision = input(
            "Alignment decision (pass/fail/uncertain): "
        ).strip().lower()

        if decision in {"pass", "fail", "uncertain"}:
            return decision

        print("Enter pass, fail or uncertain.")


def validate_run_id(run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run identifier.")


def review_run(run_id):
    validate_run_id(run_id)

    summary_path = REPORT_DIR / run_id / "summary.json"
    review_path = REPORT_DIR / run_id / "manual_visual_review.json"

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing OCR summary: {summary_path}"
        )

    if review_path.exists():
        raise FileExistsError(
            "Manual review already exists. "
            "Refusing to overwrite."
        )

    split_hash = sha256_file(SPLIT_PATH)

    if split_hash != EXPECTED_SPLIT_HASH:
        raise ValueError("Frozen dataset split has changed.")

    split = load_json(SPLIT_PATH)

    development_ids = set(split["development"])
    test_ids = set(split["test"])

    if development_ids & test_ids:
        raise ValueError("Development/test overlap detected.")

    summary_hash = sha256_file(summary_path)
    summary = load_json(summary_path)

    if summary.get("verification_passed") is not True:
        raise ValueError("Automated OCR verification failed.")

    documents = summary["documents"]

    if not documents:
        raise ValueError("No documents available for review.")

    document_ids = [
        document["document_id"]
        for document in documents
    ]

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document IDs detected.")

    prepared_pages = []

    for document in documents:
        document_id = document["document_id"]

        if (
            document_id not in development_ids
            or document_id in test_ids
        ):
            raise ValueError(
                f"Non-development document: {document_id}"
            )

        pages = document["pages"]

        if len(pages) != 1:
            raise ValueError(
                f"Expected one processed page: {document_id}"
            )

        page = pages[0]

        if page["page_number"] != 1:
            raise ValueError("Only page 1 is permitted.")

        if page.get("verification_passed") is not True:
            raise ValueError(
                f"Page verification failed: {document_id}"
            )

        original_path = (
            IMAGE_DIR / document_id / "page_001.png"
        )

        overlay_path = (
            EVIDENCE_DIR
            / run_id
            / document_id
            / "page_001"
            / "ocr_overlay.png"
        )

        if not original_path.is_file():
            raise FileNotFoundError(original_path)

        if not overlay_path.is_file():
            raise FileNotFoundError(overlay_path)

        original_hash = sha256_file(original_path)
        overlay_hash = sha256_file(overlay_path)

        if original_hash != page["image_sha256"]:
            raise ValueError(
                f"Original image checksum mismatch: {document_id}"
            )

        if overlay_hash != page["outputs"]["overlay"]["sha256"]:
            raise ValueError(
                f"Overlay checksum mismatch: {document_id}"
            )

        with Image.open(original_path) as original:
            original_size = original.size

        with Image.open(overlay_path) as overlay:
            overlay_size = overlay.size

        if original_size != overlay_size:
            raise ValueError(
                f"Image dimension mismatch: {document_id}"
            )

        prepared_pages.append({
            "document_id": document_id,
            "original_path": original_path,
            "overlay_path": overlay_path,
            "original_sha256": original_hash,
            "overlay_sha256": overlay_hash,
            "image_width": original_size[0],
            "image_height": original_size[1],
        })

    reviews = []

    print("\nMANUAL OCR ALIGNMENT REVIEW")
    print(f"Run ID: {run_id}")
    print(f"Documents: {len(prepared_pages)}")

    for index, item in enumerate(prepared_pages, start=1):
        document_id = item["document_id"]

        print("\n" + "=" * 60)
        print(
            f"Document {index}/{len(prepared_pages)}: "
            f"{document_id}"
        )

        open_image(item["original_path"])
        open_image(item["overlay_path"])

        print(
            "Inspect scaling, orientation, coordinate "
            "alignment and systematic displacement."
        )

        suggested = (
            OBSERVATIONS.get(document_id, "")
            if run_id == "baseline_sample_v1"
            else ""
        )

        if suggested:
            print(f"AI-assisted observation: {suggested}")

        decision = get_decision()

        if suggested:
            notes = input(
                "Enter your observations or press Enter "
                "to accept the suggested observation: "
            ).strip()
            observations = notes or suggested
        else:
            observations = input(
                "Enter your observations: "
            ).strip()

        reviews.append({
            "document_id": document_id,
            "page_number": 1,
            "image_width": item["image_width"],
            "image_height": item["image_height"],
            "original_sha256": item["original_sha256"],
            "overlay_sha256": item["overlay_sha256"],
            "visual_alignment": decision,
            "observations": observations,
        })

    if sha256_file(summary_path) != summary_hash:
        raise ValueError("OCR summary changed during review.")

    if sha256_file(SPLIT_PATH) != split_hash:
        raise ValueError("Dataset split changed during review.")

    for item in prepared_pages:
        if (
            sha256_file(item["original_path"])
            != item["original_sha256"]
        ):
            raise ValueError("Original image changed during review.")

        if (
            sha256_file(item["overlay_path"])
            != item["overlay_sha256"]
        ):
            raise ValueError("Overlay changed during review.")

    passed = sum(
        item["visual_alignment"] == "pass"
        for item in reviews
    )

    failed = sum(
        item["visual_alignment"] == "fail"
        for item in reviews
    )

    uncertain = sum(
        item["visual_alignment"] == "uncertain"
        for item in reviews
    )

    report = {
        "run_id": run_id,
        "dataset_split": "development",
        "split_sha256": split_hash,
        "reviewed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "review_method": (
            "Human visual inspection with "
            "AI-assisted observations"
        ),
        "review_scope": (
            "Qualitative first-page OCR bounding-box alignment"
        ),
        "source_summary_sha256": summary_hash,
        "documents_reviewed": len(reviews),
        "pages_reviewed": len(reviews),
        "alignment_passed": passed,
        "alignment_failed": failed,
        "alignment_uncertain": uncertain,
        "visual_alignment_verified": (
            passed == len(reviews)
        ),
        "recognition_accuracy_measured": False,
        "localization_iou_measured": False,
        "reviews": reviews,
    }

    with review_path.open("x", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")

    print("\nMANUAL VISUAL REVIEW SUMMARY")
    print(f"Documents reviewed: {len(reviews)}")
    print(f"Alignment passed: {passed}")
    print(f"Alignment failed: {failed}")
    print(f"Alignment uncertain: {uncertain}")
    print(
        "Visual alignment verified: "
        f"{report['visual_alignment_verified']}"
    )
    print(f"Report: {review_path.relative_to(ROOT)}")

    return 0 if report["visual_alignment_verified"] else 1


def main():
    parser = argparse.ArgumentParser(
        description="Record development OCR alignment reviews."
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Existing OCR verification run identifier",
    )

    args = parser.parse_args()

    try:
        return review_run(args.run_id)
    except KeyboardInterrupt:
        print("\nReview cancelled.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Review failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
