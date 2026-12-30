
import argparse
import io
import json
import math
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import verify_ocr as core


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "artifacts" / "ocr_cache" / "development"

CACHE_VERSION = "1.0"

CONFIG = {
    "language": core.LANGUAGE,
    "oem": core.OEM,
    "psm": core.DEFAULT_PSM,
    "dpi": core.DPI,
    "preprocessing": "RGB conversion only",
    "timeout_seconds": core.DEFAULT_TIMEOUT,
    "confidence_filtering": "No minimum confidence threshold",
    "high_confidence_threshold": core.HIGH_CONFIDENCE,
    "low_confidence_threshold": core.LOW_CONFIDENCE,
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return core.sha256_bytes(serialized)


def build_cache_identity(
    document_id,
    page_number,
    image_sha256,
    input_sha256,
    split_sha256,
    metadata_sha256,
    environment,
    configuration,
    implementation,
):
    return {
        "cache_version": CACHE_VERSION,
        "dataset_split": "development",
        "document_id": document_id,
        "page_number": page_number,
        "image_sha256": image_sha256,
        "ocr_input_sha256": input_sha256,
        "split_sha256": split_sha256,
        "image_metadata_sha256": metadata_sha256,
        "configuration": configuration,
        "implementation": implementation,
        "engine": {
            "tesseract_version": environment["tesseract_version"],
            "tesseract_executable_sha256": environment[
                "tesseract_executable_sha256"
            ],
            "traineddata_sha256": environment[
                "traineddata_sha256"
            ],
            "pillow_version": environment["pillow_version"],
            "python_version": environment["python_version"],
        },
    }


def validate_ocr_result(
    result,
    document_id,
    page_number,
    width,
    height,
):
    if not isinstance(result, dict):
        raise ValueError("OCR result must be an object")

    if result.get("document_id") != document_id:
        raise ValueError("OCR document identity mismatch")

    if result.get("dataset_split") != "development":
        raise ValueError("Invalid OCR dataset split")

    if result.get("page_number") != page_number:
        raise ValueError("OCR page identity mismatch")

    if result.get("image_width") != width:
        raise ValueError("OCR image width mismatch")

    if result.get("image_height") != height:
        raise ValueError("OCR image height mismatch")

    if result.get("coordinate_space") != "rendered_image_pixels":
        raise ValueError("Invalid coordinate space")

    if result.get("coordinate_convention") != "top_left_origin_xyxy":
        raise ValueError("Invalid coordinate convention")

    if result.get("confidence_scale") != "0-100":
        raise ValueError("Invalid confidence scale")

    if result.get("ocr_completed") is not True:
        raise ValueError("OCR execution was not completed")

    words = result.get("words")

    if not isinstance(words, list):
        raise ValueError("OCR words must be a list")

    if result.get("word_count") != len(words):
        raise ValueError("OCR word count mismatch")

    expected_status = (
        "no_valid_words" if not words
        else "completed_with_warnings"
        if (
            result["token_statistics"]["malformed_rows"]
            or result["token_statistics"]["invalid_word_rows"]
        )
        else "completed"
    )

    if result.get("status") != expected_status:
        raise ValueError("OCR status mismatch")

    seen_hierarchy = set()
    seen_rows = set()

    for index, word in enumerate(words, start=1):
        if not isinstance(word, dict):
            raise ValueError("Invalid OCR word record")

        if word.get("token_id") != index:
            raise ValueError("Invalid OCR token sequence")

        expected_uid = (
            f"{document_id}:p{page_number:03d}:t{index:06d}"
        )

        if word.get("token_uid") != expected_uid:
            raise ValueError("Invalid OCR token UID")

        text = word.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty OCR word")

        if word.get("page_number") != page_number:
            raise ValueError("Word page mismatch")

        if word.get("engine_page_number") != 1:
            raise ValueError("Invalid engine page number")

        confidence = word.get("confidence")

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 100
        ):
            raise ValueError("Invalid word confidence")

        bbox = word.get("bbox")

        if not isinstance(bbox, dict):
            raise ValueError("Missing word bounding box")

        coordinates = [
            bbox.get(name)
            for name in ("xmin", "ymin", "xmax", "ymax")
        ]

        if not all(
            isinstance(value, int)
            and not isinstance(value, bool)
            for value in coordinates
        ):
            raise ValueError("Invalid OCR box coordinates")

        xmin, ymin, xmax, ymax = coordinates

        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            raise ValueError("OCR bounding box outside image")

        hierarchy = tuple(
            word.get(name)
            for name in (
                "block_number",
                "paragraph_number",
                "line_number",
                "word_number",
            )
        )

        if not all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            for value in hierarchy
        ):
            raise ValueError("Invalid word hierarchy")

        if hierarchy in seen_hierarchy:
            raise ValueError("Duplicate word hierarchy")

        seen_hierarchy.add(hierarchy)

        source_row = word.get("source_tsv_row")

        if (
            isinstance(source_row, bool)
            or not isinstance(source_row, int)
            or source_row < 2
            or source_row in seen_rows
        ):
            raise ValueError("Invalid source TSV row")

        seen_rows.add(source_row)

    reconstructed = core.reconstruct_text(words)

    if result.get("text") != reconstructed:
        raise ValueError("Reconstructed OCR text mismatch")

    if result.get("character_count") != len(reconstructed):
        raise ValueError("OCR character count mismatch")

    expected_statistics = core.confidence_statistics(words)

    if result.get("confidence_statistics") != expected_statistics:
        raise ValueError("OCR confidence statistics mismatch")

    counts = result.get("token_statistics")

    if not isinstance(counts, dict):
        raise ValueError("Missing OCR token statistics")

    required_counts = (
        "total_ocr_rows",
        "malformed_rows",
        "non_word_rows",
        "word_level_rows",
        "empty_word_rows",
        "invalid_word_rows",
        "valid_word_count",
    )

    for name in required_counts:
        value = counts.get(name)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(f"Invalid OCR statistic: {name}")

    if counts["valid_word_count"] != len(words):
        raise ValueError("Valid word count mismatch")

    if counts["total_ocr_rows"] != (
        counts["malformed_rows"]
        + counts["non_word_rows"]
        + counts["word_level_rows"]
    ):
        raise ValueError("OCR row accounting mismatch")

    if counts["word_level_rows"] != (
        counts["empty_word_rows"]
        + counts["invalid_word_rows"]
        + counts["valid_word_count"]
    ):
        raise ValueError("OCR word accounting mismatch")

    if any(
        row > counts["total_ocr_rows"] + 1
        for row in seen_rows
    ):
        raise ValueError("Source TSV row outside valid range")

    issues = result.get("row_issues")

    if not isinstance(issues, list):
        raise ValueError("Invalid OCR row issues")

    if len(issues) != (
        counts["malformed_rows"] + counts["invalid_word_rows"]
    ):
        raise ValueError("OCR row issue count mismatch")

    runtime = result.get("ocr_runtime_seconds")

    if (
        isinstance(runtime, bool)
        or not isinstance(runtime, (int, float))
        or not math.isfinite(runtime)
        or runtime < 0
    ):
        raise ValueError("Invalid OCR runtime")

    return True


def load_cache(
    path,
    identity,
    document_id,
    page_number,
    width,
    height,
):
    if not path.is_file():
        return None, "miss"

    try:
        record, _ = core.load_json(path)

        if record.get("cache_version") != CACHE_VERSION:
            raise ValueError("Cache version mismatch")

        if record.get("identity") != identity:
            raise ValueError("Cache identity mismatch")

        if record.get("cache_key") != fingerprint(identity):
            raise ValueError("Cache key mismatch")

        result = record["result"]

        if record.get("result_sha256") != fingerprint(result):
            raise ValueError("Cached result checksum mismatch")

        validate_ocr_result(
            result,
            document_id,
            page_number,
            width,
            height,
        )

        if result["status"] == "no_valid_words":
            raise ValueError("Empty OCR result must not be cached")

        return result, "hit"

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ):
        return None, "invalid"


def write_cache(path, identity, result):
    if result.get("status") not in {
        "completed",
        "completed_with_warnings",
    }:
        raise ValueError("Unsuccessful OCR result cannot be cached")

    record = {
        "cache_version": CACHE_VERSION,
        "cache_key": fingerprint(identity),
        "identity": identity,
        "created_at_utc": timestamp(),
        "result_sha256": fingerprint(result),
        "result": result,
    }

    core.save_json(path, record)


class OCREngine:
    def __init__(self):
        self.context = core.load_dataset_context()
        self.executable = core.find_tesseract()
        self.environment = core.verify_environment(self.executable)

        self.configuration = dict(CONFIG)

        self.implementation = {
            "ocr_engine_sha256": core.sha256_file(Path(__file__)),
            "verification_core_sha256": core.sha256_file(
                Path(core.__file__)
            ),
        }

        self.cache_enabled = bool(
            self.environment.get("traineddata_sha256")
        )

    def validate_document(self, document_id, page_number):
        if document_id not in self.context["development_ids"]:
            raise ValueError(
                f"Non-development document requested: {document_id}"
            )

        if type(page_number) is not int or page_number != 1:
            raise ValueError("Only original PDF page 1 is permitted")

        if (
            core.sha256_file(core.SPLIT_PATH)
            != self.context["provenance"]["split_sha256"]
        ):
            raise RuntimeError("Frozen dataset split changed")

        if (
            core.sha256_file(core.METADATA_PATH)
            != self.context["provenance"]["image_metadata_sha256"]
        ):
            raise RuntimeError("Image metadata changed")

    def run_tesseract(
        self,
        input_bytes,
        document_id,
        page_number,
        width,
        height,
    ):
        config = self.configuration

        command = [
            str(self.executable),
            "stdin",
            "stdout",
            "-l",
            config["language"],
            "--oem",
            str(config["oem"]),
            "--psm",
            str(config["psm"]),
            "--dpi",
            str(config["dpi"]),
            "tsv",
        ]

        started = time.perf_counter()

        try:
            process = subprocess.run(
                command,
                input=input_bytes,
                capture_output=True,
                timeout=config["timeout_seconds"],
                check=False,
            )

        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"OCR timed out for {document_id}"
            ) from error

        runtime = time.perf_counter() - started

        if process.returncode != 0:
            raise RuntimeError(
                f"Tesseract failed for {document_id}; "
                f"exit code {process.returncode}"
            )

        words, counts, issues = core.extract_words(
            process.stdout,
            document_id,
            page_number,
            width,
            height,
        )

        text = core.reconstruct_text(words)

        if not words:
            status = "no_valid_words"

        elif counts["malformed_rows"] or counts["invalid_word_rows"]:
            status = "completed_with_warnings"

        else:
            status = "completed"

        result = {
            "document_id": document_id,
            "dataset_split": "development",
            "page_number": page_number,
            "image_width": width,
            "image_height": height,
            "coordinate_space": "rendered_image_pixels",
            "coordinate_convention": "top_left_origin_xyxy",
            "coordinate_bounds": (
                "xmax and ymax are exclusive pixel edges"
            ),
            "confidence_scale": "0-100",
            "status": status,
            "ocr_completed": True,
            "word_count": len(words),
            "character_count": len(text),
            "text": text,
            "words": words,
            "token_statistics": counts,
            "row_issues": issues,
            "confidence_statistics": core.confidence_statistics(words),
            "ocr_runtime_seconds": round(runtime, 6),
            "raw_tsv_sha256": core.sha256_bytes(process.stdout),
            "stderr_present": bool(process.stderr.strip()),
        }

        validate_ocr_result(
            result,
            document_id,
            page_number,
            width,
            height,
        )

        return result

    def recognize(
        self,
        document_id,
        page_number=1,
        force_refresh=False,
    ):
        started = time.perf_counter()

        self.validate_document(document_id, page_number)

        pages = core.get_pages(document_id, self.context)

        if page_number not in pages:
            raise ValueError("Requested page does not exist")

        _, image, image_hash = core.get_image(
            document_id,
            page_number,
            pages[page_number],
            self.context,
        )

        try:
            width, height = image.size

            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            input_bytes = buffer.getvalue()

        finally:
            image.close()

        identity = build_cache_identity(
            document_id=document_id,
            page_number=page_number,
            image_sha256=image_hash,
            input_sha256=core.sha256_bytes(input_bytes),
            split_sha256=self.context["provenance"]["split_sha256"],
            metadata_sha256=self.context["provenance"][
                "image_metadata_sha256"
            ],
            environment=self.environment,
            configuration=dict(self.configuration),
            implementation=self.implementation,
        )

        cache_key = fingerprint(identity)

        cache_path = (
            CACHE_DIR
            / document_id
            / f"page_{page_number:03d}"
            / f"{cache_key}.json"
        )

        result = None

        if not self.cache_enabled:
            cache_status = "disabled_unverified_traineddata"

        elif force_refresh:
            cache_status = "refresh"

        else:
            result, cache_status = load_cache(
                cache_path,
                identity,
                document_id,
                page_number,
                width,
                height,
            )

        if result is None:
            result = self.run_tesseract(
                input_bytes,
                document_id,
                page_number,
                width,
                height,
            )

            if self.cache_enabled:
                if result["status"] != "no_valid_words":
                    write_cache(cache_path, identity, result)

                elif cache_path.exists():
                    cache_path.unlink()

        return {
            **result,
            "image_sha256": image_hash,
            "cache_key": cache_key,
            "cache_status": cache_status,
            "cache_hit": cache_status == "hit",
            "cache_enabled": self.cache_enabled,
            "cache_path": (
                cache_path.relative_to(ROOT).as_posix()
                if self.cache_enabled and cache_path.is_file()
                else None
            ),
            "ocr_configuration": dict(self.configuration),
            "split_sha256": identity["split_sha256"],
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Reusable development-only invoice OCR engine"
    )

    parser.add_argument(
        "--document-id",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--page",
        type=int,
        choices=[1],
        default=1,
    )

    parser.add_argument(
        "--force-refresh",
        action="store_true",
    )

    args = parser.parse_args()

    document_ids = list(dict.fromkeys(args.document_id))

    try:
        engine = OCREngine()

        for document_id in document_ids:
            engine.validate_document(document_id, args.page)

    except Exception as error:
        print(
            f"OCR INITIALIZATION FAILED: {error}",
            file=sys.stderr,
        )
        return 1

    print("\nREUSABLE OCR ENGINE")
    print("=" * 75)
    print(
        "Tesseract:",
        engine.environment["tesseract_version"],
    )
    print(
        "Trained-data fingerprint available:",
        bool(engine.environment["traineddata_sha256"]),
    )
    print("Cache enabled:", engine.cache_enabled)
    print("Dataset scope: development")
    print("Page scope: 1")
    print("Annotation files accessed: False")

    passed = 0
    failed = 0
    empty = 0
    warnings = 0
    hits = 0
    total_words = 0
    total_elapsed = 0.0

    for document_id in document_ids:
        try:
            result = engine.recognize(
                document_id,
                page_number=args.page,
                force_refresh=args.force_refresh,
            )

            stats = result["confidence_statistics"]

            hits += int(result["cache_hit"])
            total_words += result["word_count"]
            total_elapsed += result["elapsed_seconds"]

            if result["status"] == "no_valid_words":
                empty += 1
            else:
                passed += 1

            if result["status"] == "completed_with_warnings":
                warnings += 1

            print(
                f"{document_id} | "
                f"{result['status']} | "
                f"cache={result['cache_status']} | "
                f"words={result['word_count']} | "
                f"confidence={stats['mean_word_confidence']} | "
                f"elapsed={result['elapsed_seconds']:.4f}s"
            )

        except Exception as error:
            failed += 1

            print(
                f"{document_id} | FAILED | {error}",
                file=sys.stderr,
            )

    print("\nOCR ENGINE SUMMARY")
    print("=" * 75)
    print("Requested documents:", len(document_ids))
    print("Successful documents:", passed)
    print("Documents without valid words:", empty)
    print("Failed documents:", failed)
    print("Documents with warnings:", warnings)
    print("Cache hits:", hits)
    print("Recognized words:", total_words)
    print("Total elapsed seconds:", round(total_elapsed, 4))
    print("Test documents processed: False")

    return 0 if failed == 0 and empty == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
