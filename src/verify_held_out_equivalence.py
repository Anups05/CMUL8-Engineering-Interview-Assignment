
"""Verify held-out extraction adapters using development OCR only."""

from __future__ import annotations

import argparse
import copy
import json

from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

from baseline_extractor import BaselineExtractor

from improved_extractor import (
    ImprovedExtractor,
    ImprovedConfig,
)

from spatial_candidates import (
    SpatialCandidateGenerator,
    serialize_candidate,
)

from held_out_guard import (
    HeldOutGuard,
    require,
    sha256_file,
)

from held_out_ocr import (
    configuration_for_source,
)

from held_out_baseline import (
    HeldOutBaselineExtractor,
)

from held_out_spatial import (
    HeldOutSpatialCandidateGenerator,
)

from held_out_improved import (
    HeldOutImprovedExtractor,
    canonical_configuration,
)

from freeze_final_pipeline import (
    load_development_candidate,
    reconcile_original_sources,
    verify_development_cache,
    verify_no_premature_test_access,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = (
    ROOT / "reports" / "final_freeze"
)

SAMPLE_IDS = (
    "fflb0108",
    "ffcy0002",
    "fklk0189",
    "qzmg0129",
)


def canonical(value):
    """Normalize JSON-compatible values for comparison."""

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def compare(expected, actual, description):
    """Require exact equality after JSON normalization."""

    if canonical(expected) != canonical(actual):

        raise AssertionError(
            f"Equivalence failed: {description}"
        )


def compatible_test_view(
    result,
    document_id,
    source,
    image_hash,
    split_hash,
):
    """Create an isolated synthetic test-shaped OCR record."""

    require(
        result["dataset_split"] == "development",
        "Only development OCR may be used.",
    )

    require(
        result["document_id"] == document_id,
        "Development OCR identity mismatch.",
    )

    record = copy.deepcopy(result)

    # This is a synthetic in-memory compatibility
    # record, not an actual held-out document.
    record["dataset_split"] = "test"

    record["ocr_source"] = source

    record["ocr_configuration"] = (
        configuration_for_source(source)
    )

    record["image_sha256"] = image_hash

    record["split_sha256"] = split_hash

    # Synthetic fingerprint for testing validation.
    # No actual final freeze is created.
    record["final_freeze_sha256"] = "a" * 64

    return record


def make_test_adapters(
    original_improved,
    document_id,
    development_ids,
):
    """Construct isolated adapters for equivalence testing."""

    require(
        document_id in development_ids,
        "Equivalence testing requires a development ID.",
    )

    # The real authorization guard is never modified.
    # This isolated fixture permits testing pure
    # extraction logic with development OCR.
    fixture_guard = SimpleNamespace(
        test_ids=frozenset({document_id}),
    )

    baseline = HeldOutBaselineExtractor.__new__(
        HeldOutBaselineExtractor
    )

    BaselineExtractor.__init__(baseline)

    baseline.guard = fixture_guard

    spatial = (
        HeldOutSpatialCandidateGenerator.__new__(
            HeldOutSpatialCandidateGenerator
        )
    )

    SpatialCandidateGenerator.__init__(
        spatial,
        spatial_config=(
            original_improved.spatial_config
        ),
    )

    spatial.guard = fixture_guard

    improved = HeldOutImprovedExtractor.__new__(
        HeldOutImprovedExtractor
    )

    improved.guard = fixture_guard

    improved.config = original_improved.config

    improved.spatial_config = (
        original_improved.spatial_config
    )

    improved.scoring_config = (
        original_improved.scoring_config
    )

    improved.refinement_config = (
        original_improved.refinement_config
    )

    improved.generator = spatial

    return baseline, spatial, improved


def verify_document(
    document_id,
    original,
    development_ids,
    split_hash,
):
    """Compare original and adapter extraction outputs."""

    require(
        document_id in development_ids,
        "Non-development document rejected.",
    )

    # Original development-only OCR collection.
    results, source_reports, errors = (
        original.collect_ocr(document_id)
    )

    require(
        not errors,
        f"Development OCR errors: {errors}",
    )

    require(
        set(results) == {
            "control",
            "sparse_text",
        },
        "Expected both frozen OCR sources.",
    )

    control = results["control"]

    require(
        control.get("cache_hit") is True,
        "Development control cache hit required.",
    )

    original_snapshot = copy.deepcopy(results)

    image_hash = control["image_sha256"]

    test_views = {
        source: compatible_test_view(
            result,
            document_id,
            source,
            image_hash,
            split_hash,
        )
        for source, result in results.items()
    }

    test_snapshot = copy.deepcopy(test_views)

    (
        adapter_baseline,
        adapter_spatial,
        adapter_improved,
    ) = make_test_adapters(
        original,
        document_id,
        development_ids,
    )

    # Check 1: frozen configuration.
    compare(
        original.configuration(),
        adapter_improved.configuration(),
        "Improved configuration",
    )

    # Check 2: original baseline candidates.
    original_baseline = BaselineExtractor()

    expected_candidates = (
        original_baseline.extract_candidates(
            control
        )
    )

    actual_candidates = (
        adapter_baseline.extract_candidates(
            test_views["control"]
        )
    )

    from dataclasses import asdict

    compare(
        [asdict(item) for item in expected_candidates],
        [asdict(item) for item in actual_candidates],
        "Baseline candidate generation",
    )

    # Check 3: final baseline fields.
    expected_baseline = (
        original_baseline.extract(control)
    )

    actual_baseline = (
        adapter_baseline.extract(
            test_views["control"]
        )
    )

    compare(
        expected_baseline,
        actual_baseline,
        "Baseline prediction fields",
    )

    # Check 4: spatial candidates for each OCR source.
    for source in results:

        expected = (
            original.generator.generate(
                results[source],
                ocr_source=source,
            )
        )

        actual = adapter_spatial.generate(
            test_views[source],
            ocr_source=source,
        )

        compare(
            [
                serialize_candidate(item)
                for item in expected
            ],
            [
                serialize_candidate(item)
                for item in actual
            ],
            f"Spatial candidates: {source}",
        )

    # Check 5: combined spatial candidates.
    expected_spatial = (
        original.generator.generate_multiple(
            results
        )
    )

    actual_spatial = (
        adapter_spatial.generate_multiple(
            test_views
        )
    )

    compare(
        [
            serialize_candidate(item)
            for item in expected_spatial
        ],
        [
            serialize_candidate(item)
            for item in actual_spatial
        ],
        "Combined spatial candidates",
    )

    # Check 6: combined scoring and refinement.
    expected_combined = (
        original.extract_from_ocr(results)
    )

    actual_combined = (
        adapter_improved.extract_from_ocr(
            test_views
        )
    )

    compare(
        expected_combined,
        actual_combined,
        "Combined extraction diagnostics",
    )

    # Check 7: final field-policy extraction.
    expected_improved = (
        original.extract_field_policy(results)
    )

    actual_improved = (
        adapter_improved.extract_field_policy(
            test_views
        )
    )

    compare(
        expected_improved,
        actual_improved,
        "Final field-policy extraction",
    )

    # Check 8: ensure inputs were not modified.
    compare(
        original_snapshot,
        results,
        "Original OCR input preservation",
    )

    compare(
        test_snapshot,
        test_views,
        "Synthetic OCR input preservation",
    )

    return {
        "document_id": document_id,
        "dataset_split": "development",
        "baseline_candidate_count": len(
            expected_candidates
        ),
        "baseline_field_count": len(
            expected_baseline
        ),
        "spatial_candidate_count": len(
            expected_spatial
        ),
        "improved_field_count": len(
            expected_improved["fields"]
        ),
        "baseline_equivalent": True,
        "spatial_equivalent": True,
        "improved_equivalent": True,
        "ocr_inputs_unchanged": True,
    }


def run_verification(all_development=False):

    verify_no_premature_test_access()

    guard = HeldOutGuard()

    candidate = load_development_candidate()

    before_sources, _ = (
        reconcile_original_sources(candidate)
    )

    before_cache = (
        verify_development_cache(candidate)
    )

    document_ids = (
        sorted(guard.development_ids)
        if all_development
        else list(SAMPLE_IDS)
    )

    require(
        set(document_ids).issubset(
            guard.development_ids
        ),
        "Unexpected non-development document.",
    )

    original = ImprovedExtractor(
        config=ImprovedConfig(
            alternative_sources=("sparse_text",),
            enable_bbox_refinement=True,
            require_baseline_cache=True,
            field_policy=True,
        )
    )

    compare(
        canonical_configuration(
            original.configuration()
        ),
        candidate["configuration"],
        "Frozen development configuration",
    )

    report_id = (
        "equivalence_full_v1"
        if all_development
        else "equivalence_sample_v1"
    )

    output_path = (
        OUTPUT_ROOT / f"{report_id}.json"
    )

    require(
        not output_path.exists(),
        f"Report already exists: {output_path}",
    )

    results = []

    for document_id in tqdm(
        document_ids,
        desc="Development equivalence",
        unit="invoice",
    ):

        try:

            result = verify_document(
                document_id,
                original,
                guard.development_ids,
                candidate["dataset_split_sha256"],
            )

        except Exception as error:

            raise RuntimeError(
                f"Equivalence verification failed for "
                f"{document_id}: {error}"
            ) from error

        results.append(result)

    after_sources, _ = (
        reconcile_original_sources(candidate)
    )

    after_cache = (
        verify_development_cache(candidate)
    )

    compare(
        before_sources,
        after_sources,
        "Original source integrity",
    )

    compare(
        before_cache,
        after_cache,
        "Development cache integrity",
    )

    verify_no_premature_test_access()

    report = {
        "report_id": report_id,
        "dataset_split": "development",
        "document_count": len(results),
        "all_development": all_development,
        "baseline_equivalence_passed": True,
        "spatial_candidate_equivalence_passed": True,
        "improved_equivalence_passed": True,
        "development_cache_unchanged": True,
        "original_extraction_unchanged": True,
        "held_out_test_accessed": False,
        "test_annotations_accessed": False,
        "ground_truth_used": False,
        "implementation_sha256": {
            path.relative_to(ROOT).as_posix():
                sha256_file(path)
            for path in sorted(
                (ROOT / "src").glob("held_out_*.py")
            )
        },
        "documents": results,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")

    print("\nDEVELOPMENT EQUIVALENCE SUMMARY")
    print("=" * 65)

    print("Documents verified:", len(results))

    print("Baseline equivalence: PASSED")

    print("Spatial candidate equivalence: PASSED")

    print("Improved extraction equivalence: PASSED")

    print("Original OCR inputs unchanged: True")

    print("Development cache unchanged: True")

    print("Original extraction unchanged: True")

    print("Held-out test accessed: False")

    print("Test annotations accessed: False")

    print("Output:", output_path)

    return report


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Verify held-out adapter extraction "
            "using development OCR only."
        )
    )

    parser.add_argument(
        "--all-development",
        action="store_true",
        help=(
            "Verify all 200 development documents "
            "instead of the four-document sample."
        ),
    )

    args = parser.parse_args()

    run_verification(
        all_development=args.all_development
    )


if __name__ == "__main__":
    main()
