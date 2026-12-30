
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import time

import pymupdf
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

PDF_DIR = ROOT / "data" / "pdfs"
ANNOTATION_DIR = ROOT / "data" / "annotations"
IMAGE_DIR = ROOT / "data" / "images"
REPORT_DIR = ROOT / "reports"
ARTIFACT_DIR = ROOT / "artifacts"

SOURCE_IDS_PATH = ARTIFACT_DIR / "source_ids.txt"

DPI = 200
EXPECTED_DOCUMENTS = 350

for directory in [IMAGE_DIR, REPORT_DIR, ARTIFACT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_source_ids():
    source_ids = [
        line.strip()
        for line in SOURCE_IDS_PATH.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    if len(source_ids) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENTS} IDs, "
            f"found {len(source_ids)}"
        )

    if len(set(source_ids)) != EXPECTED_DOCUMENTS:
        raise ValueError(
            "Duplicate IDs detected in source_ids.txt"
        )

    return source_ids


def prepare_document(doc_id):
    start_time = time.perf_counter()

    pdf_path = PDF_DIR / f"{doc_id}.pdf"

    document_hash = calculate_sha256(pdf_path)

    document_image_dir = IMAGE_DIR / doc_id
    document_image_dir.mkdir(parents=True, exist_ok=True)

    pages = []

    try:
        with pymupdf.open(pdf_path) as document:

            if not document.is_pdf:
                raise ValueError("File is not a valid PDF")

            if document.needs_pass:
                raise ValueError("PDF is password protected")

            if document.page_count == 0:
                raise ValueError("PDF contains no pages")

            page_count = document.page_count

            for old_image in document_image_dir.glob("page_*.png"):
                old_image.unlink()

            for page_number, page in enumerate(
                document, start=1
            ):

                image_path = (
                    document_image_dir /
                    f"page_{page_number:03d}.png"
                )

                pixmap = page.get_pixmap(
                    dpi=DPI,
                    colorspace=pymupdf.csRGB,
                    alpha=False
                )

                pixmap.save(str(image_path))

                pages.append({
                    "page_number": page_number,
                    "image_width": pixmap.width,
                    "image_height": pixmap.height,
                    "dpi": DPI,
                    "rotation": page.rotation,
                    "image_path": image_path.relative_to(
                        ROOT
                    ).as_posix()
                })

    except Exception:
        for incomplete_image in document_image_dir.glob(
            "page_*.png"
        ):
            incomplete_image.unlink()

        raise

    elapsed_time = time.perf_counter() - start_time

    return {
        "document_id": doc_id,
        "filename": pdf_path.name,
        "pdf_path": pdf_path.relative_to(ROOT).as_posix(),
        "sha256": document_hash,
        "file_size_bytes": pdf_path.stat().st_size,
        "page_count": page_count,
        "pages": pages,
        "processing_time_seconds": round(elapsed_time, 3)
    }


def main():
    start_time = time.perf_counter()

    source_ids = load_source_ids()
    expected_ids = set(source_ids)

    pdf_ids = {
        path.stem
        for path in PDF_DIR.glob("*.pdf")
    }

    annotation_ids = {
        path.stem
        for path in ANNOTATION_DIR.glob("*.json")
    }

    matched_ids = sorted(
        expected_ids & pdf_ids & annotation_ids
    )

    missing_pdfs = sorted(
        expected_ids - pdf_ids
    )

    missing_annotations = sorted(
        expected_ids - annotation_ids
    )

    unexpected_pdfs = sorted(
        pdf_ids - expected_ids
    )

    unexpected_annotations = sorted(
        annotation_ids - expected_ids
    )

    print("\nDATASET INVENTORY")
    print("Expected documents:", len(expected_ids))
    print("Available PDFs:", len(pdf_ids))
    print("Available annotations:", len(annotation_ids))
    print("Matched documents:", len(matched_ids))
    print("Missing PDFs:", len(missing_pdfs))
    print("Missing annotations:", len(missing_annotations))
    print("Unexpected PDFs:", len(unexpected_pdfs))
    print("Unexpected annotations:", len(unexpected_annotations))

    metadata = []
    failed_documents = []

    hash_groups = defaultdict(list)

    for doc_id in tqdm(
        matched_ids,
        desc="Preparing invoices",
        unit="document"
    ):

        try:
            document_metadata = prepare_document(doc_id)

            metadata.append(document_metadata)

            hash_groups[
                document_metadata["sha256"]
            ].append(doc_id)

        except Exception as error:
            failed_documents.append({
                "document_id": doc_id,
                "error_type": type(error).__name__,
                "error": str(error)
            })

    duplicate_groups = [
        {
            "sha256": file_hash,
            "document_ids": sorted(document_ids),
            "count": len(document_ids)
        }
        for file_hash, document_ids in hash_groups.items()
        if len(document_ids) > 1
    ]

    total_pages = sum(
        document["page_count"]
        for document in metadata
    )

    single_page_documents = sum(
        document["page_count"] == 1
        for document in metadata
    )

    multi_page_documents = sum(
        document["page_count"] > 1
        for document in metadata
    )

    elapsed_time = time.perf_counter() - start_time

    preparation_successful = (
        len(metadata) == EXPECTED_DOCUMENTS
        and not failed_documents
        and not missing_pdfs
        and not missing_annotations
        and not unexpected_pdfs
        and not unexpected_annotations
    )

    report = {
        "expected_documents": EXPECTED_DOCUMENTS,
        "pdf_count": len(pdf_ids),
        "annotation_count": len(annotation_ids),
        "matched_count": len(matched_ids),
        "successful_count": len(metadata),
        "failed_count": len(failed_documents),
        "total_pages_rendered": total_pages,
        "single_page_documents": single_page_documents,
        "multi_page_documents": multi_page_documents,
        "missing_pdfs": missing_pdfs,
        "missing_annotations": missing_annotations,
        "unexpected_pdfs": unexpected_pdfs,
        "unexpected_annotations": unexpected_annotations,
        "failed_documents": failed_documents,
        "exact_duplicate_group_count": len(duplicate_groups),
        "render_dpi": DPI,
        "rendered_pages": "all",
        "annotation_values_inspected": False,
        "annotation_content_validated": False,
        "annotation_coordinate_alignment_verified": False,
        "processing_time_seconds": round(elapsed_time, 3),
        "preparation_successful": preparation_successful
    }

    save_json(
        REPORT_DIR / "dataset_validation.json",
        report
    )

    save_json(
        ARTIFACT_DIR / "image_metadata.json",
        metadata
    )

    save_json(
        ARTIFACT_DIR / "exact_duplicate_groups.json",
        duplicate_groups
    )

    print("\nDATASET PREPARATION SUMMARY")
    print("Expected documents:", EXPECTED_DOCUMENTS)
    print("Successfully prepared:", len(metadata))
    print("Failed documents:", len(failed_documents))
    print("Total pages rendered:", total_pages)
    print("Single-page documents:", single_page_documents)
    print("Multi-page documents:", multi_page_documents)
    print("Exact duplicate groups:", len(duplicate_groups))
    print("Missing PDFs:", len(missing_pdfs))
    print("Missing annotations:", len(missing_annotations))
    print("Unexpected PDFs:", len(unexpected_pdfs))
    print("Unexpected annotations:", len(unexpected_annotations))
    print(f"Processing time: {elapsed_time:.2f} seconds")

    print("\nGenerated files:")
    print("1. reports/dataset_validation.json")
    print("2. artifacts/image_metadata.json")
    print("3. artifacts/exact_duplicate_groups.json")

    if not preparation_successful:
        raise SystemExit(
            "\nDataset preparation incomplete. "
            "Check the validation report."
        )

    print("\nDataset preparation completed successfully.")


if __name__ == "__main__":
    main()
