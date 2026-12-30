
"""Frozen improved extraction pipeline for held-out invoices."""

from __future__ import annotations

import copy
import json
import time

from improved_extractor import (
    ImprovedExtractor,
    ImprovedConfig,
    SpatialConfig,
    ScoringConfig,
    RefinementConfig,
    serialize_candidate,
    rank_and_select,
    refine_selected_candidates,
    to_prediction_fields,
)

from held_out_guard import (
    HeldOutGuard,
    HeldOutAccessError,
    require,
)

from held_out_enhanced_ocr import (
    HeldOutEnhancedOCR,
    validate_source_result,
)

from held_out_spatial import (
    HeldOutSpatialCandidateGenerator,
)

from validate_predictions import PredictionValidator


VERSION = "1.1"


def canonical_configuration(configuration):
    """Normalize tuples and lists for JSON comparison."""

    return json.loads(
        json.dumps(
            configuration,
            sort_keys=True,
        )
    )


def build_test_prediction(
    document_id,
    fields,
    elapsed_seconds,
    errors,
    page_processed,
    failed=False,
):
    """Construct a prediction with the correct test identity."""

    if failed:

        status = "failed"

        fields = []

        require(
            bool(errors),
            "Failed prediction requires an error.",
        )

    elif errors:

        status = "partial"

    else:

        status = "success"

    require(
        page_processed or failed,
        "Successful prediction requires a processed page.",
    )

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "test",
        "method": "improved",
        "status": status,
        "processing_time_seconds": round(
            elapsed_seconds,
            6,
        ),
        "pages_processed": (
            [1] if page_processed else []
        ),
        "fields": fields,
        "errors": list(errors),
    }


def refine_test_candidates(
    candidates,
    ocr_results,
    configuration,
):
    """Reuse frozen bbox refinement through a local view."""

    require(
        "control" in ocr_results,
        "Control OCR is required.",
    )

    control = ocr_results["control"]

    document_id = control["document_id"]

    compatible_results = {}

    for source, result in ocr_results.items():

        validate_source_result(
            result,
            document_id,
            source,
            reference=control,
        )

        # Original refinement validates development
        # identity internally.
        #
        # Use isolated copies without changing
        # the actual OCR records.
        compatible = copy.deepcopy(result)

        compatible["dataset_split"] = "development"

        compatible_results[source] = compatible

    return refine_selected_candidates(
        candidates,
        compatible_results,
        configuration,
    )


class HeldOutImprovedExtractor(ImprovedExtractor):
    """Execute the frozen field-policy pipeline on test OCR."""

    def __init__(self, engine=None):

        self.guard = HeldOutGuard()

        self.freeze = (
            self.guard.verify_final_freeze()
        )

        # No configurable extraction thresholds are
        # accepted from the held-out execution caller.
        self.config = ImprovedConfig(
            alternative_sources=("sparse_text",),
            enable_bbox_refinement=True,
            require_baseline_cache=True,
            field_policy=True,
        )

        self.spatial_config = SpatialConfig()

        self.scoring_config = ScoringConfig()

        self.refinement_config = RefinementConfig()

        expected_configuration = self.freeze.get(
            "configuration"
        )

        require(
            canonical_configuration(
                self.configuration()
            )
            == canonical_configuration(
                expected_configuration
            ),
            "Improved configuration differs from final freeze.",
        )

        self.engine = (
            HeldOutEnhancedOCR()
            if engine is None
            else engine
        )

        self.validator = PredictionValidator()

        self.generator = (
            HeldOutSpatialCandidateGenerator(
                spatial_config=self.spatial_config,
            )
        )

    def validate_document(self, document_id):
        """Reject documents outside the held-out partition."""

        require(
            isinstance(document_id, str)
            and document_id in self.guard.test_ids,
            "Only held-out test documents are permitted.",
        )

    def collect_ocr(self, document_id):
        """Collect the two frozen OCR sources."""

        self.validate_document(document_id)

        results, reports, errors = (
            self.engine.collect_ocr(document_id)
        )

        require(
            "control" in results,
            "Control OCR is required.",
        )

        control = results["control"]

        require(
            control.get("document_id") == document_id,
            "Control OCR document identity mismatch.",
        )

        # Preserve the original requirement for a
        # baseline OCR cache hit.
        #
        # A missing cache hit is an execution failure,
        # not necessarily an authorization violation.
        #
        # The document remains in the final evaluation
        # as a failed prediction.
        if control.get("cache_hit") is not True:

            raise RuntimeError(
                "Required held-out baseline OCR "
                "cache hit missing."
            )

        errors = list(errors)

        if not control["words"]:

            errors.append(
                "Original OCR contains no valid words."
            )

        if (
            "sparse_text" in results
            and not results["sparse_text"]["words"]
        ):

            errors.append(
                "sparse_text: no valid OCR words."
            )

        # Preserve the original diagnostic mapping.
        if isinstance(reports, list):

            reports = {
                item["source"]: item
                for item in reports
            }

        return results, reports, errors

    def extract_from_ocr(self, ocr_results):
        """Reuse frozen candidate scoring and refinement."""

        require(
            "control" in ocr_results,
            "Original OCR result is required.",
        )

        control = ocr_results["control"]

        self.validate_document(
            control["document_id"]
        )

        generated = self.generator.generate_multiple(
            ocr_results
        )

        candidates = [
            serialize_candidate(item)
            for item in generated
        ]

        scoring = rank_and_select(
            candidates,
            self.scoring_config,
        )

        selected = scoring["selected"]

        rejected = scoring["rejected"]

        require(
            len(selected) + len(rejected)
            == len(candidates),
            "Candidate accounting mismatch.",
        )

        refined = refine_test_candidates(
            selected,
            ocr_results,
            self.refinement_config,
        )

        require(
            len(refined) == len(selected),
            "Refinement changed candidate count.",
        )

        fields = to_prediction_fields(refined)

        unique_fields = []

        seen = set()

        for field in fields:

            box = field["bbox"]

            identity = (
                field["field_name"],
                field["raw_text"],
                field["page_number"],
                box["xmin"],
                box["ymin"],
                box["xmax"],
                box["ymax"],
            )

            if identity in seen:
                continue

            seen.add(identity)

            unique_fields.append(field)

        return {
            "fields": unique_fields,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "rejected_count": len(rejected),
            "refined_count": len(refined),
            "duplicate_fields_removed": (
                len(fields) - len(unique_fields)
            ),
            "ambiguous_count": len(
                scoring["ambiguous_alternatives"]
            ),
            "selected_candidates": refined,
            "rejected_candidates": rejected,
            "ambiguous_alternatives": (
                scoring["ambiguous_alternatives"]
            ),
            "changed_bbox_count": sum(
                item.get(
                    "bbox_refinement", {}
                ).get("bbox_changed", False)
                for item in refined
            ),
        }

    def predict(self, document_id):
        """Produce a test prediction and extraction diagnostics."""

        self.validate_document(document_id)

        started = time.perf_counter()

        errors = []

        source_reports = {}

        extraction = {}

        page_processed = False

        failed = False

        try:

            (
                ocr_results,
                source_reports,
                errors,
            ) = self.collect_ocr(document_id)

            page_processed = True

            # Inherited method preserves the exact
            # development-selected field policy.
            extraction = self.extract_field_policy(
                ocr_results
            )

        except HeldOutAccessError:

            # Authorization and integrity violations
            # must abort the entire run.
            raise

        except Exception as error:

            # Ordinary execution failures remain
            # part of the evaluated document set.
            failed = True

            errors.append(
                f"{type(error).__name__}: {error}"
            )

        fields = (
            extraction.get("fields", [])
            if not failed
            else []
        )

        prediction = build_test_prediction(
            document_id=document_id,
            fields=fields,
            elapsed_seconds=(
                time.perf_counter() - started
            ),
            errors=errors,
            page_processed=page_processed,
            failed=failed,
        )

        self.validator.validate_or_raise(
            prediction
        )

        diagnostics = {
            "version": VERSION,
            "document_id": document_id,
            "dataset_split": "test",
            "method": "improved",
            "status": prediction["status"],
            "configuration": self.configuration(),
            "ocr_sources": source_reports,
            "extraction": extraction,
            "field_count": len(fields),
            "processing_time_seconds": (
                prediction["processing_time_seconds"]
            ),
            "errors": errors,
            "ground_truth_used": False,
            "held_out_test_accessed": True,
        }

        return prediction, diagnostics
