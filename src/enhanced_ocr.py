
from __future__ import annotations

import argparse
import io
import json
import re
import time

from dataclasses import dataclass
from pathlib import Path

import verify_ocr as core

from baseline_extractor import BaselineExtractor
from image_preprocessing import (
    preprocess_image,
    load_development_ids,
    sha256_file,
)
from ocr_engine import (
    OCREngine,
    fingerprint,
    timestamp,
    validate_ocr_result,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT / "artifacts" / "enhanced_ocr" / "development"
)

BASELINE_CACHE_ROOT = (
    ROOT / "artifacts" / "ocr_cache" / "development"
)

VERSION = "1.0"


@dataclass(frozen=True)
class OCRVariant:
    name: str
    preprocessing: str
    psm: int


def build_variants(default_psm: int) -> tuple:
    return (
        OCRVariant("control", "original", default_psm),
        OCRVariant("contrast", "autocontrast", default_psm),
        OCRVariant("otsu", "otsu", default_psm),
        OCRVariant("adaptive", "adaptive", default_psm),
        OCRVariant("sharpen", "sharpen", default_psm),
        OCRVariant("sparse_text", "original", 11),
        OCRVariant("uniform_text", "original", 6),
    )


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def cache_snapshot() -> dict:
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in sorted(
            BASELINE_CACHE_ROOT.rglob("*.json")
        )
    }


def weighted_confidence(result: dict) -> float:
    words = result["words"]

    total_weight = 0
    total_confidence = 0.0

    for word in words:
        weight = len(word["text"].strip())

        total_weight += weight
        total_confidence += (
            float(word["confidence"]) * weight
        )

    if not total_weight:
        return 0.0

    return round(
        total_confidence / total_weight,
        4,
    )


def summarize_result(
    result: dict,
    extractor: BaselineExtractor,
) -> dict:
    fields = extractor.extract(result)

    return {
        "status": result["status"],
        "word_count": result["word_count"],
        "character_count": result["character_count"],
        "weighted_confidence": weighted_confidence(result),
        "ocr_runtime_seconds": result["ocr_runtime_seconds"],
        "extracted_field_count": len(fields),
        "unique_field_count": len({
            field["field_name"]
            for field in fields
        }),
        "fields": fields,
    }


def compare_fields(
    control_fields: list,
    alternative_fields: list,
) -> dict:
    def identity(field):
        return (
            field["field_name"],
            field["normalized_text"],
        )

    control = {
        identity(field)
        for field in control_fields
    }

    alternative = {
        identity(field)
        for field in alternative_fields
    }

    return {
        "unchanged_values": [
            list(value)
            for value in sorted(control & alternative)
        ],
        "added_values": [
            list(value)
            for value in sorted(alternative - control)
        ],
        "removed_values": [
            list(value)
            for value in sorted(control - alternative)
        ],
        "comparison_is_ground_truth_evaluation": False,
    }


class EnhancedOCREngine:

    def __init__(self):
        self.engine = OCREngine()
        self.extractor = BaselineExtractor()

        self.default_configuration = dict(
            self.engine.configuration
        )

        self.variants = build_variants(
            self.default_configuration["psm"]
        )

    def recognize_variant(
        self,
        document_id: str,
        variant: OCRVariant,
    ) -> dict:
        self.engine.validate_document(
            document_id,
            1,
        )

        pages = core.get_pages(
            document_id,
            self.engine.context,
        )

        _, image, image_hash = core.get_image(
            document_id,
            1,
            pages[1],
            self.engine.context,
        )

        previous_configuration = dict(
            self.engine.configuration
        )

        try:
            width, height = image.size

            processed = preprocess_image(
                image,
                variant.preprocessing,
            )

            try:
                if processed.size != (width, height):
                    raise RuntimeError(
                        "Preprocessing changed dimensions."
                    )

                buffer = io.BytesIO()

                processed.save(
                    buffer,
                    format="PNG",
                )

                input_bytes = buffer.getvalue()

            finally:
                processed.close()

            self.engine.configuration = {
                **self.default_configuration,
                "psm": variant.psm,
                "preprocessing": variant.preprocessing,
            }

            result = self.engine.run_tesseract(
                input_bytes,
                document_id,
                1,
                width,
                height,
            )

            validate_ocr_result(
                result,
                document_id,
                1,
                width,
                height,
            )

            return {
                "variant": variant.name,
                "preprocessing": variant.preprocessing,
                "psm": variant.psm,
                "image_sha256": image_hash,
                "input_sha256": core.sha256_bytes(
                    input_bytes
                ),
                "configuration": dict(
                    self.engine.configuration
                ),
                "result_sha256": fingerprint(result),
                "result": result,
            }

        finally:
            self.engine.configuration = (
                previous_configuration
            )

            image.close()

    def experiment_document(
        self,
        document_id: str,
        output_dir: Path,
    ) -> dict:
        started = time.perf_counter()

        self.engine.validate_document(
            document_id,
            1,
        )

        # Require the existing baseline cache to be valid.
        # Do not silently regenerate it.
        control = self.engine.recognize(
            document_id,
            page_number=1,
            force_refresh=False,
        )

        if not control["cache_hit"]:
            raise RuntimeError(
                "Expected an existing baseline cache hit."
            )

        control_summary = summarize_result(
            control,
            self.extractor,
        )

        control_record = {
            "variant": "control",
            "preprocessing": "original",
            "psm": self.default_configuration["psm"],
            "result": control,
            "summary": control_summary,
        }

        document_dir = output_dir / document_id

        save_json(
            document_dir / "control.json",
            control_record,
        )

        summaries = [{
            "variant": "control",
            **control_summary,
        }]

        failures = []

        for variant in self.variants:
            if variant.name == "control":
                continue

            try:
                record = self.recognize_variant(
                    document_id,
                    variant,
                )

                result = record["result"]

                summary = summarize_result(
                    result,
                    self.extractor,
                )

                comparison = compare_fields(
                    control_summary["fields"],
                    summary["fields"],
                )

                record["summary"] = summary
                record["comparison"] = comparison

                save_json(
                    document_dir / f"{variant.name}.json",
                    record,
                )

                summaries.append({
                    "variant": variant.name,
                    **summary,
                    "comparison": comparison,
                })

            except Exception as error:
                failures.append({
                    "variant": variant.name,
                    "error_type": type(error).__name__,
                    "message": str(error),
                })

        document_summary = {
            "document_id": document_id,
            "dataset_split": "development",
            "page_number": 1,
            "variants_attempted": len(self.variants),
            "variants_completed": len(summaries),
            "variant_failures": failures,
            "baseline_cache_hit": True,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "variants": summaries,
        }

        save_json(
            document_dir / "summary.json",
            document_summary,
        )

        return document_summary


def run_experiment(
    document_ids: list[str],
    run_id: str,
) -> dict:
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError("Invalid run ID.")

    development_ids = load_development_ids()

    if not document_ids:
        raise ValueError("No documents supplied.")

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document IDs.")

    if not set(document_ids).issubset(development_ids):
        raise ValueError(
            "Only development documents are permitted."
        )

    output_dir = OUTPUT_ROOT / run_id

    if output_dir.exists():
        raise FileExistsError(
            f"Run already exists: {output_dir}"
        )

    before = cache_snapshot()

    if len(before) != 200:
        raise RuntimeError(
            "Expected exactly 200 baseline cache files."
        )

    engine = EnhancedOCREngine()

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    started = time.perf_counter()

    documents = []
    document_failures = []

    for document_id in document_ids:
        print(f"\nProcessing {document_id}")

        try:
            summary = engine.experiment_document(
                document_id,
                output_dir,
            )

            documents.append(summary)

            for variant in summary["variants"]:
                print(
                    f"{variant['variant']:16s} "
                    f"words={variant['word_count']:4d} "
                    f"confidence="
                    f"{variant['weighted_confidence']:6.2f} "
                    f"fields="
                    f"{variant['extracted_field_count']:2d}"
                )

        except Exception as error:
            document_failures.append({
                "document_id": document_id,
                "error_type": type(error).__name__,
                "message": str(error),
            })

    after = cache_snapshot()

    cache_unchanged = before == after

    summary = {
        "version": VERSION,
        "run_id": run_id,
        "created_at_utc": timestamp(),
        "dataset_split": "development",
        "document_count_requested": len(document_ids),
        "document_count_completed": len(documents),
        "document_failures": document_failures,
        "variant_count_completed": sum(
            doc["variants_completed"]
            for doc in documents
        ),
        "variant_failure_count": sum(
            len(doc["variant_failures"])
            for doc in documents
        ),
        "baseline_cache_files_before": len(before),
        "baseline_cache_files_after": len(after),
        "baseline_cache_unchanged": cache_unchanged,
        "source_fingerprints": {
            "enhanced_ocr": sha256_file(Path(__file__)),
            "ocr_engine": sha256_file(
                ROOT / "src" / "ocr_engine.py"
            ),
            "image_preprocessing": sha256_file(
                ROOT / "src" / "image_preprocessing.py"
            ),
            "baseline_extractor": sha256_file(
                ROOT / "src" / "baseline_extractor.py"
            ),
        },
        "environment": engine.engine.environment,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            6,
        ),
        "documents": documents,
        "ground_truth_used": False,
        "held_out_test_accessed": False,
        "automatic_variant_selection": False,
    }

    save_json(
        output_dir / "summary.json",
        summary,
    )

    print("\nENHANCED OCR EXPERIMENT SUMMARY")
    print("=" * 50)

    print(
        "Documents completed:",
        summary["document_count_completed"],
    )

    print(
        "Variants completed:",
        summary["variant_count_completed"],
    )

    print(
        "Variant failures:",
        summary["variant_failure_count"],
    )

    print(
        "Document failures:",
        len(document_failures),
    )

    print(
        "Baseline cache unchanged:",
        cache_unchanged,
    )

    print(
        "Elapsed seconds:",
        summary["elapsed_seconds"],
    )

    print("Output:", output_dir)

    if not cache_unchanged:
        raise RuntimeError(
            "Baseline OCR cache changed during experiment."
        )

    if document_failures or summary["variant_failure_count"]:
        raise RuntimeError(
            "Experiment completed with failures. "
            "Inspect summary.json."
        )

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare development OCR preprocessing "
            "and segmentation variants."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--document-id",
        nargs="+",
        required=True,
    )

    args = parser.parse_args()

    run_experiment(
        args.document_id,
        args.run_id,
    )


if __name__ == "__main__":
    main()
