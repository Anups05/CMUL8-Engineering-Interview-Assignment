import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import PIL
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "images"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
EVIDENCE_DIR = ROOT / "evidence" / "ocr_verification"

SPLIT_PATH = ARTIFACT_DIR / "dataset_split.json"
METADATA_PATH = ARTIFACT_DIR / "image_metadata.json"
SPLIT_VALIDATION_PATH = REPORT_DIR / "split_validation.json"

DEVELOPMENT_COUNT = 200
TEST_COUNT = 150
FROZEN_SPLIT_SHA256 = "3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879"
LANGUAGE = "eng"
OEM = 3
DEFAULT_PSM = 3
DPI = 200
DEFAULT_TIMEOUT = 120
HIGH_CONFIDENCE = 80
LOW_CONFIDENCE = 50

TSV_COLUMNS = [
    "level", "page_num", "block_num", "par_num", "line_num",
    "word_num", "left", "top", "width", "height", "conf", "text",
]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), sha256_bytes(raw)


def save_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, data):
    save_bytes(
        path,
        json.dumps(
            data, indent=2, ensure_ascii=False, allow_nan=False
        ).encode("utf-8"),
    )


def relative_path(path):
    return path.relative_to(ROOT).as_posix()


def git_output(*args):
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True,
            text=True, check=True, timeout=10,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def validate_ids(ids, expected_count, name):
    if not isinstance(ids, list) or len(ids) != expected_count:
        raise ValueError(f"{name} must contain exactly {expected_count} IDs")

    if not all(
        isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_-]+", item)
        for item in ids
    ):
        raise ValueError(f"{name} contains invalid IDs")

    if len(set(ids)) != expected_count:
        raise ValueError(f"{name} contains duplicate IDs")

    return set(ids)


def load_dataset_context():
    split, split_hash = load_json(SPLIT_PATH)
    validation, _ = load_json(SPLIT_VALIDATION_PATH)

    if split_hash != FROZEN_SPLIT_SHA256 or validation.get("split_sha256") != split_hash:
        raise ValueError("Frozen dataset split checksum mismatch")

    if validation.get("validation_passed") is not True:
        raise ValueError("Dataset split validation did not pass")

    development = validate_ids(
        split["development"], DEVELOPMENT_COUNT, "Development split"
    )

    test = validate_ids(split["test"], TEST_COUNT, "Test split")

    if development & test:
        raise ValueError("Development and test IDs overlap")

    records, metadata_hash = load_json(METADATA_PATH)

    if not isinstance(records, list) or not all(
        isinstance(item, dict) for item in records
    ):
        raise ValueError("Invalid image metadata structure")

    metadata_ids = validate_ids(
        [item.get("document_id") for item in records],
        DEVELOPMENT_COUNT + TEST_COUNT,
        "Image metadata",
    )

    if metadata_ids != development | test:
        raise ValueError("Image metadata IDs do not match the frozen split")

    source_ids_path = ARTIFACT_DIR / "source_ids.txt"
    source_ids_verified = False

    if source_ids_path.is_file():
        source_ids = [
            line.strip()
            for line in source_ids_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]

        if validate_ids(
            source_ids, DEVELOPMENT_COUNT + TEST_COUNT, "Source IDs"
        ) != metadata_ids:
            raise ValueError("Source ID inventory does not match the frozen split")

        source_ids_verified = True

    split_status = git_output(
        "status", "--porcelain", "--", relative_path(SPLIT_PATH)
    )

    tracked = git_output("ls-files", "--", relative_path(SPLIT_PATH))
    return {
        "development_ids": development,
        "metadata": {item["document_id"]: item for item in records},
        "provenance": {
            "split_sha256": split_hash,
            "image_metadata_sha256": metadata_hash,
            "script_sha256": sha256_file(Path(__file__)),
            "development_count": len(development),
            "test_count": len(test),
            "source_ids_verified": source_ids_verified,
            "git_commit": git_output("rev-parse", "HEAD") or None,
            "split_git_commit": git_output(
                "log", "-1", "--format=%H", "--", relative_path(SPLIT_PATH)
            ) or None,
            "split_worktree_status": split_status,
            "split_tracked": bool(tracked) if tracked is not None else None,
            "split_worktree_clean": split_status == "" if tracked and split_status is not None else None,
        },
    }


def find_tesseract():
    explicit = os.environ.get("TESSERACT_CMD")

    if explicit:
        candidates = [shutil.which(explicit) or explicit]
    else:
        candidates = [shutil.which("tesseract")]

        if os.name == "nt":
            candidates.extend([
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ])

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()

    raise RuntimeError(
        "Tesseract executable not found. Install Tesseract or set TESSERACT_CMD."
    )


def engine_command(executable, *args):
    result = subprocess.run(
        [str(executable), *args], capture_output=True,
        check=True, timeout=20,
    )

    return (result.stdout + result.stderr).decode("utf-8", errors="replace")


def verify_environment(executable):
    version_output = engine_command(executable, "--version")
    language_output = engine_command(executable, "--list-langs")

    lines = language_output.splitlines()
    languages = sorted(
        line.strip() for line in lines
        if re.fullmatch(r"[A-Za-z0-9_+/-]+", line.strip())
    )

    if LANGUAGE not in languages:
        raise RuntimeError(f"Required Tesseract language '{LANGUAGE}' is missing")

    traineddata_hash = None
    directory_match = re.search(
        r'List of available languages in "([^"]+)"', language_output
    )

    candidates = []

    if directory_match:
        candidates.append(Path(directory_match.group(1)) / f"{LANGUAGE}.traineddata")

    if os.environ.get("TESSDATA_PREFIX"):
        data_dir = Path(os.environ["TESSDATA_PREFIX"])
        candidates.extend([
            data_dir / f"{LANGUAGE}.traineddata",
            data_dir / "tessdata" / f"{LANGUAGE}.traineddata",
        ])

    for path in candidates:
        if path.is_file():
            traineddata_hash = sha256_file(path)
            break

    return {
        "python_version": platform.python_version(),
        "pillow_version": PIL.__version__,
        "tesseract_version": version_output.splitlines()[0].strip(),
        "tesseract_version_details": version_output.strip(),
        "tesseract_executable_sha256": sha256_file(executable),
        "available_languages": languages,
        "required_language": LANGUAGE,
        "traineddata_sha256": traineddata_hash,
        "ocr_interface": "Tesseract command-line TSV",
    }


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")

    return value


def get_pages(document_id, context):
    if document_id not in context["development_ids"]:
        raise ValueError(f"Non-development document: {document_id}")

    metadata = context["metadata"][document_id]
    pages = metadata.get("pages")

    if not isinstance(pages, list) or not pages or not all(
        isinstance(page, dict) for page in pages
    ):
        raise ValueError("Missing or invalid page metadata")

    page_numbers = [
        positive_integer(page.get("page_number"), "page_number")
        for page in pages
    ]

    if sorted(page_numbers) != list(range(1, len(pages) + 1)):
        raise ValueError("Page numbers must be unique, consecutive and one-based")

    if "page_count" in metadata and metadata["page_count"] != len(pages):
        raise ValueError("Page count does not match page metadata")

    return {page["page_number"]: page for page in pages}


def get_image(document_id, page_number, page, context):
    if document_id not in context["development_ids"]:
        raise ValueError("Only development images may be opened")

    image_path = IMAGE_DIR / document_id / f"page_{page_number:03d}.png"

    metadata_path = ROOT / str(page["image_path"]).replace(chr(92), "/")

    expected_parent = IMAGE_DIR.resolve() / document_id
    actual_path = image_path.resolve()

    if actual_path != metadata_path.resolve():
        raise ValueError("Image path does not match metadata")

    if not actual_path.is_relative_to(expected_parent):
        raise ValueError("Image resolves outside its development document directory")

    if page.get("dpi") != DPI:
        raise ValueError(f"Expected rendered DPI {DPI}; found {page.get('dpi')}")

    expected_size = (
        positive_integer(page.get("image_width"), "image_width"),
        positive_integer(page.get("image_height"), "image_height"),
    )

    source_bytes = image_path.read_bytes()

    with Image.open(io.BytesIO(source_bytes)) as source:
        if source.format != "PNG":
            raise ValueError("Rendered image is not a PNG")

        if source.size != expected_size:
            raise ValueError(
                f"Image dimensions {source.size} differ from metadata {expected_size}"
            )

        image = source.convert("RGB")

    return image_path, image, sha256_bytes(source_bytes)


def extract_words(raw_tsv, document_id, page_number, width, height):
    lines = raw_tsv.decode("utf-8-sig").split("\n")

    if lines and lines[-1] == "":
        lines.pop()

    if not lines or lines[0].rstrip("\r").split("\t") != TSV_COLUMNS:
        raise ValueError("Missing or invalid Tesseract TSV header")

    counts = {
        "total_ocr_rows": len(lines) - 1,
        "malformed_rows": 0,
        "non_word_rows": 0,
        "word_level_rows": 0,
        "empty_word_rows": 0,
        "invalid_word_rows": 0,
        "valid_word_count": 0,
    }

    words = []
    issues = []
    seen_hierarchy = set()

    for row_number, line in enumerate(lines[1:], 2):
        parts = line.rstrip("\r").split("\t", len(TSV_COLUMNS) - 1)

        if len(parts) != len(TSV_COLUMNS):
            counts["malformed_rows"] += 1
            issues.append({"tsv_row": row_number, "reason": "wrong_column_count"})
            continue

        row = dict(zip(TSV_COLUMNS, parts))

        try:
            level = int(row["level"])

            if level not in (1, 2, 3, 4, 5):
                raise ValueError
        except ValueError:
            counts["malformed_rows"] += 1
            issues.append({"tsv_row": row_number, "reason": "invalid_level"})
            continue

        if level != 5:
            counts["non_word_rows"] += 1
            continue

        counts["word_level_rows"] += 1
        text = row["text"].strip()

        if not text:
            counts["empty_word_rows"] += 1
            continue

        try:
            confidence = float(row["conf"])
            left, top, box_width, box_height = (
                int(row[name]) for name in ("left", "top", "width", "height")
            )
            engine_page, block, paragraph, line_number, word_number = (
                int(row[name]) for name in (
                    "page_num", "block_num", "par_num", "line_num", "word_num"
                )
            )

            right = left + box_width
            bottom = top + box_height

            if not math.isfinite(confidence) or not 0 <= confidence <= 100:
                reason = "invalid_confidence"
            elif not (0 <= left < right <= width and 0 <= top < bottom <= height):
                reason = "invalid_bounding_box"
            elif engine_page != 1 or min(block, paragraph, line_number, word_number) < 1:
                reason = "invalid_word_hierarchy"
            else:
                reason = None

        except (ValueError, TypeError, OverflowError):
            reason = "invalid_numeric_value"

        if reason:
            counts["invalid_word_rows"] += 1
            issues.append({"tsv_row": row_number, "reason": reason})
            continue

        hierarchy = (engine_page, block, paragraph, line_number, word_number)
        if hierarchy in seen_hierarchy:
            counts["invalid_word_rows"] += 1
            issues.append({"tsv_row": row_number, "reason": "duplicate_word_hierarchy"})
            continue
        seen_hierarchy.add(hierarchy)

        token_id = len(words) + 1

        words.append({
            "token_id": token_id,
            "token_uid": f"{document_id}:p{page_number:03d}:t{token_id:06d}",
            "source_tsv_row": row_number,
            "text": text,
            "confidence": confidence,
            "page_number": page_number,
            "engine_page_number": engine_page,
            "bbox": {
                "xmin": left, "ymin": top,
                "xmax": right, "ymax": bottom,
            },
            "block_number": block,
            "paragraph_number": paragraph,
            "line_number": line_number,
            "word_number": word_number,
        })

    counts["valid_word_count"] = len(words)

    if counts["total_ocr_rows"] != (
        counts["malformed_rows"] + counts["non_word_rows"] + counts["word_level_rows"]
    ):
        raise RuntimeError("OCR row accounting mismatch")

    if counts["word_level_rows"] != (
        counts["empty_word_rows"] + counts["invalid_word_rows"] + len(words)
    ):
        raise RuntimeError("OCR word accounting mismatch")

    return words, counts, issues


def reconstruct_text(words):
    lines = defaultdict(list)

    for word in words:
        key = (
            word["page_number"], word["block_number"],
            word["paragraph_number"], word["line_number"],
        )
        lines[key].append(word)

    return "\n".join(
        " ".join(
            word["text"] for word in sorted(
                lines[key], key=lambda item: (
                    item["word_number"], item["source_tsv_row"]
                )
            )
        )
        for key in sorted(lines)
    )


def confidence_statistics(words):
    confidences = [word["confidence"] for word in words]
    count = len(confidences)

    high = sum(value >= HIGH_CONFIDENCE for value in confidences)
    medium = sum(LOW_CONFIDENCE <= value < HIGH_CONFIDENCE for value in confidences)
    low = sum(value < LOW_CONFIDENCE for value in confidences)

    return {
        "confidence_sum": math.fsum(confidences),
        "mean_word_confidence": round(statistics.mean(confidences), 4) if count else None,
        "median_word_confidence": round(statistics.median(confidences), 4) if count else None,
        "minimum_word_confidence": min(confidences) if count else None,
        "maximum_word_confidence": max(confidences) if count else None,
        "high_confidence_word_count": high,
        "medium_confidence_word_count": medium,
        "low_confidence_word_count": low,
        "low_confidence_percentage": round(low * 100 / count, 2) if count else None,
    }


def create_visualization(image, words, path):
    visualization = image.copy()

    try:
        draw = ImageDraw.Draw(visualization)

        for word in words:
            bbox = word["bbox"]
            confidence = word["confidence"]

            color = (
                "#16803b" if confidence >= HIGH_CONFIDENCE
                else "#d97706" if confidence >= LOW_CONFIDENCE
                else "#dc2626"
            )

            draw.rectangle(
                (
                    bbox["xmin"], bbox["ymin"],
                    bbox["xmax"] - 1, bbox["ymax"] - 1,
                ),
                outline=color, width=2,
            )

        buffer = io.BytesIO()
        visualization.save(buffer, format="PNG")
        save_bytes(path, buffer.getvalue())

    finally:
        visualization.close()


def record_output(report, name, path):
    report["outputs"][name] = {
        "path": relative_path(path),
        "sha256": sha256_file(path),
    }


def verify_page(document_id, page_number, page, context, executable, config, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "document_id": document_id,
        "dataset_split": "development",
        "page_number": page_number,
        "split_sha256": context["provenance"]["split_sha256"],
        "ocr_configuration": config,
        "status": "failed",
        "ocr_completed": False,
        "verification_passed": False,
        "retained_bounding_boxes_valid": None,
        "visual_alignment_verified": None,
        "annotation_values_used": False,
        "test_documents_processed": False,
        "word_count": 0,
        "outputs": {},
        "started_at_utc": timestamp(),
    }

    image = None
    start = time.perf_counter()

    try:
        image_path, image, image_hash = get_image(
            document_id, page_number, page, context
        )

        width, height = image.size
        input_buffer = io.BytesIO()
        image.save(input_buffer, format="PNG")
        input_bytes = input_buffer.getvalue()

        report.update({
            "image_path": relative_path(image_path),
            "image_sha256": image_hash,
            "ocr_input_sha256": sha256_bytes(input_bytes),
            "image_width": width,
            "image_height": height,
            "rendered_dpi": DPI,
            "rendered_rotation": page.get("rotation"),
        })

        command = [
            str(executable), "stdin", "stdout",
            "-l", config["language"],
            "--oem", str(config["oem"]),
            "--psm", str(config["psm"]),
            "--dpi", str(config["dpi"]),
            "tsv",
        ]

        ocr_started = time.perf_counter()

        try:
            process = subprocess.run(
                command, input=input_bytes, capture_output=True,
                timeout=config["timeout_seconds"],
            )

            raw_tsv = process.stdout
            stderr = process.stderr
            report["tesseract_exit_code"] = process.returncode

        except subprocess.TimeoutExpired as error:
            raw_tsv = error.stdout or b""
            stderr = error.stderr or b""
            report["status"] = "timeout"
            report["error"] = f"OCR exceeded {config['timeout_seconds']} seconds"

        finally:
            report["ocr_runtime_seconds"] = round(
                time.perf_counter() - ocr_started, 4
            )

        tsv_path = output_dir / "ocr_raw.tsv"
        stderr_path = output_dir / "ocr_stderr.txt"

        save_bytes(tsv_path, raw_tsv)
        save_bytes(stderr_path, stderr)

        record_output(report, "raw_tsv", tsv_path)
        record_output(report, "stderr", stderr_path)

        if report["status"] == "timeout":
            return report

        if report["tesseract_exit_code"] != 0:
            raise RuntimeError(
                f"Tesseract returned exit code {report['tesseract_exit_code']}; "
                "see ocr_stderr.txt"
            )

        report["ocr_completed"] = True

        words, counts, issues = extract_words(
            raw_tsv, document_id, page_number, width, height
        )

        text = reconstruct_text(words)

        text_path = output_dir / "ocr_text.txt"
        words_path = output_dir / "ocr_words.json"
        overlay_path = output_dir / "ocr_overlay.png"

        save_bytes(text_path, text.encode("utf-8"))

        save_json(words_path, {
            "document_id": document_id,
            "dataset_split": "development",
            "page_number": page_number,
            "image_width": width,
            "image_height": height,
            "coordinate_space": "rendered_image_pixels",
            "coordinate_convention": "top_left_origin_xyxy",
            "coordinate_bounds": "xmax and ymax are exclusive pixel edges",
            "confidence_scale": "0-100",
            "word_count": len(words),
            "words": words,
        })

        record_output(report, "text", text_path)
        record_output(report, "words", words_path)

        create_visualization(image, words, overlay_path)
        record_output(report, "overlay", overlay_path)

        report.update({
            "word_count": len(words),
            "character_count": len(text),
            "token_statistics": counts,
            "row_issues": issues,
            **confidence_statistics(words),
            "retained_bounding_boxes_valid": True if words else None,
            "bounding_box_validation": "Geometric bounds of retained OCR tokens only",
        })

        if not words:
            report["status"] = "no_valid_words"
            report["error"] = "OCR completed, but no valid words were retained"
        elif counts["malformed_rows"] or counts["invalid_word_rows"]:
            report["status"] = "completed_with_warnings"
            report["warning"] = "OCR completed with malformed or invalid token rows"
            report["verification_passed"] = True
        else:
            report["status"] = "completed"
            report["verification_passed"] = True

    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "OCR page interrupted by user"
        raise

    except (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError) as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"

    finally:
        if image is not None:
            image.close()

        report["elapsed_seconds"] = round(time.perf_counter() - start, 4)
        report["finished_at_utc"] = timestamp()

        report_path = output_dir / "page_report.json"
        save_json(report_path, report)

    return report


def make_run_id(value):
    if value is None:
        value = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_" + uuid.uuid4().hex[:8]
        )

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value):
        raise ValueError("Run ID may contain only letters, numbers, underscores and hyphens")

    return value


def summarize(report):
    documents = report["documents"]
    pages = [page for document in documents for page in document["pages"]]

    report["documents_attempted"] = len(documents)
    report["documents_passed"] = sum(
        document["verification_passed"] for document in documents
    )
    report["documents_failed"] = len(documents) - report["documents_passed"]
    report["pages_attempted"] = len(pages)
    report["pages_passed"] = sum(page["verification_passed"] for page in pages)
    report["pages_failed"] = len(pages) - report["pages_passed"]
    report["total_recognized_words"] = sum(page["word_count"] for page in pages)
    report["total_ocr_runtime_seconds"] = round(
        sum(page.get("ocr_runtime_seconds", 0) for page in pages), 4
    )

    total = report["total_recognized_words"]
    report["pages_with_warnings"] = sum(page["status"] == "completed_with_warnings" for page in pages)
    report["total_low_confidence_words"] = sum(page.get("low_confidence_word_count", 0) for page in pages)
    report["weighted_mean_word_confidence"] = round(sum(page.get("confidence_sum", 0) for page in pages) / total, 4) if total else None
    report["low_confidence_percentage"] = round(100 * report["total_low_confidence_words"] / total, 2) if total else None
    report["verification_passed"] = (
        len(documents) == len(report["requested_documents"])
        and bool(documents)
        and report["documents_failed"] == 0
        and report["status"] == "completed"
    )


def main():
    parser = argparse.ArgumentParser(description="Verify Tesseract OCR on development images")

    parser.add_argument(
        "--document-id", nargs="+", action="append",
        help="One or more development document IDs",
    )

    parser.add_argument("--page", type=int, choices=[1], default=1)
    parser.add_argument("--psm", type=int, choices=[DEFAULT_PSM], default=DEFAULT_PSM)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--run-id")
    parser.add_argument("--show-text", action="store_true")

    args = parser.parse_args()

    if args.page is not None and args.page < 1:
        parser.error("--page must be positive")

    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    document_ids = list(dict.fromkeys(
        document_id
        for group in (args.document_id or [])
        for document_id in group
    ))

    try:
        context = load_dataset_context()
        if not document_ids:
            document_ids = [min(context["development_ids"])]

        invalid_ids = sorted(set(document_ids) - context["development_ids"])

        if invalid_ids:
            raise ValueError(f"Non-development document IDs requested: {invalid_ids}")

        run_id = make_run_id(args.run_id)
        run_dir = EVIDENCE_DIR / run_id
        summary_dir = REPORT_DIR / "ocr_verification" / run_id

        if run_dir.exists() or summary_dir.exists():
            raise FileExistsError(f"Run '{run_id}' already exists; use a new run ID")

        run_dir.mkdir(parents=True, exist_ok=False)
        summary_dir.mkdir(parents=True, exist_ok=False)

    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print(f"VERIFICATION FAILED: {error}", file=sys.stderr)
        return 1

    summary_path = summary_dir / "summary.json"

    config = {
        "language": LANGUAGE,
        "oem": OEM,
        "psm": args.psm,
        "dpi": DPI,
        "preprocessing": "RGB conversion only",
        "timeout_seconds": args.timeout,
        "confidence_filtering": "No minimum confidence threshold; invalid rows logged",
        "high_confidence_threshold": HIGH_CONFIDENCE,
        "low_confidence_threshold": LOW_CONFIDENCE,
    }

    report = {
        "run_id": run_id,
        "dataset_split": "development",
        "status": "running",
        "started_at_utc": timestamp(),
        "provenance": context["provenance"],
        "ocr_configuration": config,
        "requested_documents": document_ids,
        "page_selection": "specific_page",
        "requested_page_number": 1,
        "annotation_values_used": False,
        "annotation_files_accessed": False,
        "test_documents_processed": False,
        "manual_visual_verification_completed": False,
        "verification_passed": False,
        "documents": [],
        "notes": [
            "OCR confidence is not recognition accuracy.",
            "Passing verifies the OCR workflow and retained token geometry, not field accuracy.",
            "Page number in word records is the original PDF page, not the engine-local page.",
        ],
    }

    save_json(summary_path, report)

    try:
        executable = find_tesseract()
        report["environment"] = verify_environment(executable)

        print(f"Tesseract: {report['environment']['tesseract_version']}")
        print(f"Run ID: {run_id}")
        print(f"Frozen split: {context['provenance']['split_sha256']}")
        print("Development-only OCR; no annotation files accessed.")

        for document_id in document_ids:
            document = {
                "document_id": document_id,
                "pages": [],
                "verification_passed": False,
            }

            report["documents"].append(document)

            try:
                pages = get_pages(document_id, context)
                selected_pages = [1]

                document["selected_page_numbers"] = selected_pages

                if any(page_number not in pages for page_number in selected_pages):
                    raise ValueError("Requested original page does not exist")

                for page_number in selected_pages:
                    page_result = verify_page(
                        document_id, page_number, pages[page_number],
                        context, executable, config,
                        run_dir / document_id / f"page_{page_number:03d}",
                    )

                    document["pages"].append(page_result)

                    print(
                        f"{document_id} | page {page_number} | "
                        f"{page_result['status']} | {page_result['word_count']} words"
                    )

                    if args.show_text and "text" in page_result["outputs"]:
                        text_path = ROOT / page_result["outputs"]["text"]["path"]
                        print(text_path.read_text(encoding="utf-8")[:1500])

                    summarize(report)
                    save_json(summary_path, report)

                document["verification_passed"] = (
                    len(document["pages"]) == len(selected_pages)
                    and all(page["verification_passed"] for page in document["pages"])
                )

            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                document["error"] = f"{type(error).__name__}: {error}"
                print(f"{document_id}: {document['error']}", file=sys.stderr)

            summarize(report)
            save_json(summary_path, report)

        report["status"] = (
            "completed" if all(doc["verification_passed"] for doc in report["documents"])
            else "completed_with_failures"
        )

    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "Run interrupted by user"

    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], file=sys.stderr)

    finally:
        report["finished_at_utc"] = timestamp()
        summarize(report)
        save_json(summary_path, report)

    print("\nOCR VERIFICATION SUMMARY")
    print("Requested documents:", len(document_ids))
    print("Documents passed:", report["documents_passed"])
    print("Documents failed:", report["documents_failed"])
    print("Pages attempted:", report["pages_attempted"])
    print("Pages passed:", report["pages_passed"])
    print("Pages failed:", report["pages_failed"])
    print("Pages with warnings:", report["pages_with_warnings"])
    print("Weighted mean confidence:", report["weighted_mean_word_confidence"])
    print("Low-confidence percentage:", report["low_confidence_percentage"])
    print("Recognized words:", report["total_recognized_words"])
    print("Total OCR runtime:", report["total_ocr_runtime_seconds"], "seconds")
    print("Manual visual verification: pending")
    print("Report:", relative_path(summary_path))
    print("Evidence:", relative_path(run_dir))

    return 0 if report["verification_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
