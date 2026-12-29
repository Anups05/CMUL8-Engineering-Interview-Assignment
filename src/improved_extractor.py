
from __future__ import annotations

import copy
import time

from dataclasses import asdict, dataclass

from enhanced_ocr import EnhancedOCREngine

from spatial_candidates import (
    SpatialCandidateGenerator,
    SpatialConfig,
    serialize_candidate,
)

from candidate_scoring import (
    ScoringConfig,
    rank_and_select,
)

from bbox_refinement import (
    RefinementConfig,
    refine_selected_candidates,
    to_prediction_fields,
)

from image_preprocessing import load_development_ids

from validate_predictions import PredictionValidator


VERSION = "1.0"

SUPPORTED_VARIANTS = (
    "contrast",
    "sparse_text",
)


@dataclass(frozen=True)
class ImprovedConfig:
    alternative_sources: tuple[str, ...] = (
        "contrast",
        "sparse_text",
    )

    enable_bbox_refinement: bool = True

    require_baseline_cache: bool = True

    field_policy: bool = False

    def __post_init__(self):
        if self.field_policy and self.alternative_sources != ("sparse_text",):
            raise ValueError("Field policy requires sparse_text as the sole alternative.")

        if len(self.alternative_sources) != len(
            set(self.alternative_sources)
        ):
            raise ValueError("Duplicate OCR sources.")

        for source in self.alternative_sources:
            if source not in SUPPORTED_VARIANTS:
                raise ValueError(
                    f"Unsupported OCR source: {source}"
                )


def build_prediction(
    document_id: str,
    fields: list[dict],
    elapsed_seconds: float,
    errors: list[str],
    page_processed: bool,
    failed: bool = False,
) -> dict:

    if failed:
        status = "failed"
        fields = []

        if not errors:
            raise ValueError(
                "Failed prediction requires an error."
            )

    elif errors:
        status = "partial"

    else:
        status = "success"

    if not page_processed and not failed:
        raise ValueError(
            "Successful or partial prediction requires a page."
        )

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "development",
        "method": "improved",
        "status": status,
        "processing_time_seconds": round(
            elapsed_seconds, 6
        ),
        "pages_processed": (
            [1] if page_processed else []
        ),
        "fields": fields,
        "errors": list(errors),
    }


class ImprovedExtractor:

    def __init__(
        self,
        config: ImprovedConfig | None = None,
        spatial_config: SpatialConfig | None = None,
        scoring_config: ScoringConfig | None = None,
        refinement_config: RefinementConfig | None = None,
        engine=None,
        validator=None,
    ):
        self.config = config or ImprovedConfig()

        self.spatial_config = (
            spatial_config or SpatialConfig()
        )

        self.scoring_config = (
            scoring_config or ScoringConfig()
        )

        self.refinement_config = (
            refinement_config or RefinementConfig()
        )

        self.development_ids = set(
            load_development_ids()
        )

        self.engine = (
            engine
            if engine is not None
            else EnhancedOCREngine()
        )

        self.validator = (
            validator
            if validator is not None
            else PredictionValidator()
        )

        self.generator = SpatialCandidateGenerator(
            spatial_config=self.spatial_config
        )

        self.variants = {
            variant.name: variant
            for variant in self.engine.variants
        }

        for source in self.config.alternative_sources:
            if source not in self.variants:
                raise RuntimeError(
                    f"OCR variant unavailable: {source}"
                )

    def configuration(self) -> dict:
        return {
            "version": VERSION,
            "pipeline": asdict(self.config),
            "spatial": asdict(self.spatial_config),
            "scoring": asdict(self.scoring_config),
            "refinement": asdict(
                self.refinement_config
            ),
        }

    def validate_document(
        self,
        document_id: str,
    ) -> None:

        if document_id not in self.development_ids:
            raise ValueError(
                "Only development documents are permitted."
            )

    def collect_ocr(
        self,
        document_id: str,
    ) -> tuple[dict, dict, list[str]]:

        self.validate_document(document_id)

        errors = []

        started = time.perf_counter()

        control = self.engine.engine.recognize(
            document_id,
            page_number=1,
            force_refresh=False,
        )

        if (
            self.config.require_baseline_cache
            and control.get("cache_hit") is not True
        ):
            raise RuntimeError(
                "Required baseline OCR cache hit missing."
            )

        if control.get("ocr_completed") is not True:
            raise RuntimeError(
                "Original OCR did not complete."
            )

        results = {
            "control": control,
        }

        source_reports = {
            "control": {
                "word_count": len(control["words"]),
                "cache_hit": control.get(
                    "cache_hit", False
                ),
                "elapsed_seconds": round(
                    time.perf_counter() - started,
                    6,
                ),
                "status": control.get("status"),
            }
        }

        if not control["words"]:
            errors.append(
                "Original OCR contains no valid words."
            )

        expected_identity = (
            document_id,
            1,
            control["image_width"],
            control["image_height"],
        )

        for source in self.config.alternative_sources:

            started = time.perf_counter()

            try:
                record = self.engine.recognize_variant(
                    document_id,
                    self.variants[source],
                )

                result = record["result"]

                identity = (
                    result["document_id"],
                    result["page_number"],
                    result["image_width"],
                    result["image_height"],
                )

                if identity != expected_identity:
                    raise ValueError(
                        "Alternative OCR identity mismatch."
                    )

                if result["dataset_split"] != "development":
                    raise ValueError(
                        "Unexpected OCR dataset split."
                    )

                if result.get("ocr_completed") is not True:
                    raise ValueError(
                        "Alternative OCR incomplete."
                    )

                results[source] = result

                source_reports[source] = {
                    "word_count": len(result["words"]),
                    "cache_hit": False,
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        6,
                    ),
                    "status": result.get("status"),
                }

                if not result["words"]:
                    errors.append(
                        f"{source}: no valid OCR words."
                    )

            except Exception as error:

                message = (
                    f"{source}: "
                    f"{type(error).__name__}: {error}"
                )

                errors.append(message)

                source_reports[source] = {
                    "status": "failed",
                    "error": message,
                    "elapsed_seconds": round(
                        time.perf_counter() - started,
                        6,
                    ),
                }

        return results, source_reports, errors

    def extract_from_ocr(
        self,
        ocr_results: dict[str, dict],
    ) -> dict:

        if "control" not in ocr_results:
            raise ValueError(
                "Original OCR result is required."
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

        if len(selected) + len(rejected) != len(candidates):
            raise RuntimeError(
                "Candidate accounting mismatch."
            )

        if self.config.enable_bbox_refinement:

            refined = refine_selected_candidates(
                selected,
                ocr_results,
                self.refinement_config,
            )

        else:
            refined = copy.deepcopy(selected)

        if len(refined) != len(selected):
            raise RuntimeError(
                "Refinement changed candidate count."
            )

        fields = to_prediction_fields(refined)

        # Remove exact duplicates if refinement
        # causes previously distinct boxes to coincide.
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

    def extract_field_policy(self, ocr_results: dict[str, dict]) -> dict:
        """Run independent selection branches on shared OCR results."""
        combined = self.extract_from_ocr(ocr_results)
        control = self.extract_from_ocr({"control": ocr_results["control"]})
        policy = {
            "invoice_date": "combined", "invoice_number": "combined",
            "total_amount": "control", "amount_due": "control",
            "purchase_order": "control",
        }
        branches = {"combined": combined, "control": control}
        fields, selected, rejected = [], [], []
        for name, branch in branches.items():
            def keep(item):
                return policy[item["field_name"]] == name
            fields.extend(f for f in branch["fields"] if keep(f))
            selected.extend(c for c in branch["selected_candidates"] if keep(c))
            rejected.extend(c for c in branch["rejected_candidates"] if keep(c))
        # Ambiguity records have their own structure; retain them in branch diagnostics.
        duplicates = len(selected) - len(fields)
        if duplicates < 0:
            raise RuntimeError("Field policy accounting mismatch.")
        return {
            "fields": fields,
            "candidate_count": len(selected) + len(rejected),
            "selected_count": len(selected),
            "rejected_count": len(rejected),
            "refined_count": len(selected),
            "duplicate_fields_removed": duplicates,
            "ambiguous_count": sum(b["ambiguous_count"] for b in branches.values()),
            "ambiguity_count_scope": "both complete branches, before field filtering",
            "selected_candidates": selected,
            "rejected_candidates": rejected,
            "ambiguous_alternatives": [],
            "changed_bbox_count": sum(c.get("bbox_refinement", {}).get("bbox_changed", False) for c in selected),
            "field_policy": policy,
            "candidate_count_scope": "retained field families only",
            "branch_diagnostics": branches,
        }

    def predict(
        self,
        document_id: str,
    ) -> tuple[dict, dict]:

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

            extraction = (
                self.extract_field_policy(ocr_results)
                if self.config.field_policy
                else self.extract_from_ocr(ocr_results)
            )

        except Exception as error:

            failed = True

            errors.append(
                f"{type(error).__name__}: {error}"
            )

        fields = (
            extraction.get("fields", [])
            if not failed
            else []
        )

        prediction = build_prediction(
            document_id=document_id,
            fields=fields,
            elapsed_seconds=(
                time.perf_counter() - started
            ),
            errors=errors,
            page_processed=page_processed,
            failed=failed,
        )

        # Contract violations are programming errors.
        # Do not silently convert them into predictions.
        self.validator.validate_or_raise(
            prediction
        )

        diagnostics = {
            "version": VERSION,
            "document_id": document_id,
            "dataset_split": "development",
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
            "held_out_test_accessed": False,
        }

        return prediction, diagnostics
