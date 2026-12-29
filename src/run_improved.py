
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from enhanced_ocr import cache_snapshot

from image_preprocessing import load_development_ids

from improved_extractor import (
    ImprovedConfig,
    ImprovedExtractor,
)

from validate_predictions import PredictionValidator


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT
    / "artifacts"
    / "predictions"
    / "improved"
    / "development"
)

VERSION = "1.0"

EXPECTED_SPLIT_HASH = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

EXPECTED_FIELD_HASH = (
    "3df82ae63c0a85697bd962898953b0475"
    "b33a5e38f2df24489e82afded972a37"
)

FROZEN_FILES = (
    "artifacts/dataset_split.json",
    "schemas/field_config.json",
    "schemas/prediction.schema.json",
    "schemas/evaluation_config.json",
    "src/baseline_extractor.py",
    "src/ocr_engine.py",
    "src/normalize_fields.py",
)

IMPLEMENTATION_FILES = (
    "src/image_preprocessing.py",
    "src/enhanced_ocr.py",
    "src/spatial_candidates.py",
    "src/candidate_scoring.py",
    "src/bbox_refinement.py",
    "src/improved_extractor.py",
    "src/run_improved.py",
    "src/validate_predictions.py",
)


def timestamp() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def fingerprints(paths) -> dict:
    return {
        path: sha256_file(ROOT / path)
        for path in paths
    }


def save_json(path: Path, data) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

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


def validate_run_id(run_id: str) -> None:
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError("Invalid run ID.")


def validate_document_ids(
    document_ids: list[str],
    development_ids: set[str],
) -> list[str]:

    if not document_ids:
        raise ValueError("No documents requested.")

    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document IDs.")

    unexpected = set(
        document_ids
    ) - development_ids

    if unexpected:
        raise ValueError(
            f"Non-development documents: {sorted(unexpected)}"
        )

    return sorted(document_ids)


def verify_frozen_inputs() -> dict:
    hashes = fingerprints(FROZEN_FILES)

    if hashes[
        "artifacts/dataset_split.json"
    ] != EXPECTED_SPLIT_HASH:
        raise RuntimeError(
            "Frozen dataset split changed."
        )

    if hashes[
        "schemas/field_config.json"
    ] != EXPECTED_FIELD_HASH:
        raise RuntimeError(
            "Frozen field configuration changed."
        )

    return hashes


def summarize_predictions(
    predictions: list[dict],
    diagnostics: list[dict],
) -> dict:

    if len(predictions) != len(diagnostics):
        raise ValueError(
            "Prediction and diagnostic counts differ."
        )

    status_counts = Counter({
        "success": 0,
        "partial": 0,
        "failed": 0,
    })

    field_counts = Counter({
        "invoice_date": 0,
        "invoice_number": 0,
        "total_amount": 0,
        "amount_due": 0,
        "purchase_order": 0,
    })

    source_counts = Counter()

    candidate_count = 0
    selected_count = 0
    rejected_count = 0
    ambiguous_count = 0
    changed_bbox_count = 0
    duplicates_removed = 0
    cache_hits = 0

    for prediction, report in zip(
        predictions, diagnostics
    ):

        if prediction["document_id"] != report["document_id"]:
            raise ValueError(
                "Diagnostic document identity mismatch."
            )

        status_counts[
            prediction["status"]
        ] += 1

        for field in prediction["fields"]:
            field_counts[
                field["field_name"]
            ] += 1

        extraction = report.get(
            "extraction", {}
        )

        candidate_count += extraction.get(
            "candidate_count", 0
        )

        selected_count += extraction.get(
            "selected_count", 0
        )

        rejected_count += extraction.get(
            "rejected_count", 0
        )

        ambiguous_count += extraction.get(
            "ambiguous_count", 0
        )

        changed_bbox_count += extraction.get(
            "changed_bbox_count", 0
        )

        duplicates_removed += extraction.get(
            "duplicate_fields_removed", 0
        )

        sources = report.get(
            "ocr_sources", {}
        )

        if sources.get(
            "control", {}
        ).get("cache_hit") is True:
            cache_hits += 1

        for source, information in sources.items():
            if information.get("status") != "failed":
                source_counts[source] += 1

    if candidate_count != (
        selected_count + rejected_count
    ):
        raise RuntimeError(
            "Batch candidate accounting mismatch."
        )

    total_fields = sum(
        field_counts.values()
    )

    if total_fields != (
        selected_count - duplicates_removed
    ):
        raise RuntimeError(
            "Batch field accounting mismatch."
        )

    runtimes = [
        item["processing_time_seconds"]
        for item in predictions
    ]

    return {
        "document_count": len(predictions),
        "status_counts": dict(status_counts),
        "total_predicted_fields": total_fields,
        "field_counts": dict(field_counts),
        "candidate_count": candidate_count,
        "selected_count": selected_count,
        "rejected_count": rejected_count,
        "ambiguous_count": ambiguous_count,
        "changed_bbox_count": changed_bbox_count,
        "duplicate_fields_removed": duplicates_removed,
        "baseline_cache_hits": cache_hits,
        "ocr_source_counts": dict(source_counts),
        "total_processing_seconds": round(
            sum(runtimes), 6
        ),
        "mean_processing_seconds": round(
            sum(runtimes) / len(runtimes), 6
        ) if runtimes else 0.0,
        "maximum_processing_seconds": (
            max(runtimes) if runtimes else 0.0
        ),
    }


def run_improved(
    run_id: str,
    document_ids: list[str] | None = None,
    config: ImprovedConfig | None = None,
) -> dict:

    validate_run_id(run_id)

    started = time.perf_counter()
    started_at = timestamp()

    development_ids = set(
        load_development_ids()
    )

    if len(development_ids) != 200:
        raise RuntimeError(
            "Unexpected development dataset size."
        )

    requested = (
        sorted(development_ids)
        if document_ids is None
        else document_ids
    )

    requested = validate_document_ids(
        requested,
        development_ids,
    )

    complete_batch = (
        set(requested) == development_ids
    )

    output_dir = OUTPUT_ROOT / run_id

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    frozen_before = verify_frozen_inputs()

    implementation_before = fingerprints(
        IMPLEMENTATION_FILES
    )

    cache_before = cache_snapshot()

    if len(cache_before) != 200:
        raise RuntimeError(
            "Expected 200 original OCR cache files."
        )

    validator = PredictionValidator()

    extractor = ImprovedExtractor(
        config=config,
        validator=validator,
    )

    predictions = []
    diagnostics = []

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=OUTPUT_ROOT,
        )
    )

    try:
        for document_id in tqdm(
            requested,
            desc="Improved invoice extraction",
        ):

            prediction, report = extractor.predict(
                document_id
            )

            if prediction["document_id"] != document_id:
                raise RuntimeError(
                    "Prediction document identity mismatch."
                )

            predictions.append(prediction)
            diagnostics.append(report)

            save_json(
                temporary_dir
                / "diagnostics"
                / f"{document_id}.json",
                report,
            )

        actual_ids = [
            item["document_id"]
            for item in predictions
        ]

        if actual_ids != requested:
            raise RuntimeError(
                "Prediction coverage mismatch."
            )

        validation_errors = validator.validate_batch(
            predictions,
            expected_split="development",
            expected_method="improved",
            require_complete=complete_batch,
        )

        if validation_errors:
            raise ValueError(
                "\n".join(validation_errors)
            )

        frozen_after = verify_frozen_inputs()

        if frozen_before != frozen_after:
            raise RuntimeError(
                "Frozen inputs changed during execution."
            )

        if implementation_before != fingerprints(
            IMPLEMENTATION_FILES
        ):
            raise RuntimeError(
                "Implementation changed during execution."
            )

        cache_after = cache_snapshot()

        if cache_before != cache_after:
            raise RuntimeError(
                "Original OCR cache changed during execution."
            )

        statistics = summarize_predictions(
            predictions,
            diagnostics,
        )

        summary = {
            "version": VERSION,
            "run_id": run_id,
            "method": "improved",
            "dataset_split": "development",
            "started_at_utc": started_at,
            "completed_at_utc": timestamp(),
            "complete_development_batch": complete_batch,
            "requested_document_count": len(requested),
            "configuration": extractor.configuration(),
            "frozen_input_hashes": frozen_before,
            "implementation_hashes": implementation_before,
            "baseline_cache_file_count": len(cache_before),
            "baseline_cache_unchanged": True,
            "frozen_inputs_unchanged": True,
            "ground_truth_used": False,
            "held_out_test_accessed": False,
            "batch_validation_passed": True,
            "statistics": statistics,
            "elapsed_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }

        save_json(
            temporary_dir / "predictions.json",
            predictions,
        )

        save_json(
            temporary_dir / "summary.json",
            summary,
        )

        if output_dir.exists():
            raise FileExistsError(
                "Output directory already exists."
            )

        temporary_dir.rename(output_dir)

    except Exception:
        shutil.rmtree(
            temporary_dir,
            ignore_errors=True,
        )
        raise

    print("\nIMPROVED EXTRACTION SUMMARY")
    print("=" * 60)
    print("Run ID:", run_id)
    print("Documents:", len(predictions))
    print("Complete development batch:", complete_batch)

    for key, value in statistics.items():
        print(f"{key}: {value}")

    print("Baseline cache unchanged: True")
    print("Frozen inputs unchanged: True")
    print("Batch validation passed: True")
    print("Output:", output_dir)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run improved invoice extraction "
            "on development documents."
        )
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--all-development",
        action="store_true",
    )

    group.add_argument(
        "--document-id",
        nargs="+",
    )

    parser.add_argument(
        "--ocr-mode",
        choices=[
            "all",
            "control",
            "contrast",
            "sparse_text",
            "field_policy",
        ],
        default="all",
    )

    parser.add_argument(
        "--disable-bbox-refinement",
        action="store_true",
    )

    args = parser.parse_args()

    sources = {
        "all": ("contrast", "sparse_text"),
        "control": (),
        "contrast": ("contrast",),
        "sparse_text": ("sparse_text",),
        "field_policy": ("sparse_text",),
    }[args.ocr_mode]

    config = ImprovedConfig(
        alternative_sources=sources,
        field_policy=(args.ocr_mode == "field_policy"),
        enable_bbox_refinement=(
            not args.disable_bbox_refinement
        ),
    )

    run_improved(
        run_id=args.run_id,
        document_ids=(
            None
            if args.all_development
            else args.document_id
        ),
        config=config,
    )


if __name__ == "__main__":
    main()
