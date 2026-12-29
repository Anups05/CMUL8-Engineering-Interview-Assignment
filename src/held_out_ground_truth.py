
"""Controlled ground-truth loading for final held-out evaluation.

The original development annotation parser is reused without
modifying its normalization, coordinate or exclusion policies.

Actual test annotations are loaded only after both finalized
prediction sets have passed evaluation authorization.
"""

from __future__ import annotations

import hashlib
import json

from collections import Counter

from held_out_guard import (
    PROJECT_ROOT,
    HeldOutAccessError,
    resolve_project_file,
    sha256_file,
    require,
)

from held_out_evaluation_guard import (
    HeldOutEvaluationGuard,
    EXPECTED_DOCUMENT_COUNT,
    INFERENCE_RUN_ID,
)

from load_ground_truth import (
    ANNOTATION_DIR,
    EXPECTED_FIELDS,
    EXPECTED_SPLIT_SHA256,
    EXPECTED_FIELD_SHA256,
    load_frozen_context,
    get_first_page,
    parse_annotation,
)


VERSION = "1.0"


def validate_ground_truth_context(
    context,
    authorized_ids,
):
    """Verify that annotation loading uses the frozen partition."""

    require(
        context["split_sha256"]
        == EXPECTED_SPLIT_SHA256,
        "Ground-truth split fingerprint mismatch.",
    )

    require(
        context["field_config_sha256"]
        == EXPECTED_FIELD_SHA256,
        "Ground-truth field configuration mismatch.",
    )

    development_ids = context["split"]["development"]

    test_ids = context["split"]["test"]

    require(
        len(development_ids) == 200
        and len(set(development_ids)) == 200,
        "Invalid development partition.",
    )

    require(
        len(test_ids) == EXPECTED_DOCUMENT_COUNT,
        "Invalid held-out partition size.",
    )

    require(
        len(set(test_ids)) == len(test_ids),
        "Duplicate held-out document identifiers.",
    )

    require(
        not set(development_ids) & set(test_ids),
        "Development and held-out partition overlap.",
    )

    require(
        set(test_ids) == set(authorized_ids),
        "Ground-truth partition differs from authorized predictions.",
    )

    selected_fields = context["selected_fields"]

    require(
        len(selected_fields) == len(EXPECTED_FIELDS)
        and set(selected_fields) == set(EXPECTED_FIELDS),
        "Unexpected ground-truth field inventory.",
    )

    require(
        set(test_ids).issubset(context["metadata"]),
        "Missing held-out document metadata.",
    )


def resolve_annotation_path(document_id):
    """Resolve one annotation within the original annotation directory."""

    require(
        isinstance(document_id, str)
        and bool(document_id.strip()),
        "Invalid annotation document identifier.",
    )

    annotation_root = ANNOTATION_DIR.resolve()

    path = (
        annotation_root / f"{document_id}.json"
    ).resolve()

    require(
        path.parent == annotation_root,
        "Annotation path escapes the annotation directory.",
    )

    require(
        path.is_file(),
        f"Missing annotation: {document_id}",
    )

    return path


def read_annotation(path):
    """Read and fingerprint the exact annotation bytes being parsed."""

    try:

        payload = path.read_bytes()

        source_hash = hashlib.sha256(
            payload
        ).hexdigest()

        annotation = json.loads(
            payload.decode("utf-8-sig")
        )

    except (OSError, ValueError) as exc:

        raise HeldOutAccessError(
            f"Unable to read annotation: {path.name}"
        ) from exc

    require(
        isinstance(annotation, dict),
        f"Annotation must be a JSON object: {path.name}",
    )

    require(
        sha256_file(path) == source_hash,
        f"Annotation changed during reading: {path.name}",
    )

    return annotation, source_hash


def verify_annotation_fingerprints(annotation_hashes):
    """Ensure that all loaded annotations remain unchanged."""

    require(
        len(annotation_hashes)
        == EXPECTED_DOCUMENT_COUNT,
        "Incomplete annotation fingerprint inventory.",
    )

    for document_id, expected_hash in (
        annotation_hashes.items()
    ):

        path = resolve_annotation_path(document_id)

        require(
            sha256_file(path) == expected_hash,
            f"Annotation fingerprint changed: {document_id}",
        )


def verify_authorized_inputs(fingerprints):
    """Recheck finalized prediction and manifest fingerprints."""

    require(
        isinstance(fingerprints, dict)
        and len(fingerprints) == 4,
        "Invalid evaluation input fingerprint inventory.",
    )

    for relative_path, expected_hash in (
        fingerprints.items()
    ):

        path = resolve_project_file(
            PROJECT_ROOT,
            relative_path,
        )

        require(
            sha256_file(path) == expected_hash,
            f"Evaluation input changed: {relative_path}",
        )


class HeldOutGroundTruthLoader:
    """Load the complete held-out ground truth after authorization."""

    def __init__(self):

        # Construction does not access annotations.
        self.authorization_guard = (
            HeldOutEvaluationGuard()
        )

    def load(self, dataset_split="test"):

        require(
            dataset_split == "test",
            "This loader supports only the held-out test split.",
        )

        # Authorization must complete before annotation access.
        authorization = (
            self.authorization_guard.verify()
        )

        require(
            authorization["authorization_passed"] is True,
            "Evaluation authorization failed.",
        )

        require(
            authorization[
                "ground_truth_access_authorized"
            ] is True,
            "Ground-truth access was not authorized.",
        )

        require(
            authorization["ground_truth_accessed"] is False,
            "Unexpected authorization access state.",
        )

        require(
            authorization["inference_run_id"]
            == INFERENCE_RUN_ID,
            "Unexpected authorized inference run.",
        )

        authorized_ids = authorization["document_ids"]

        require(
            len(authorized_ids)
            == EXPECTED_DOCUMENT_COUNT
            and len(set(authorized_ids))
            == EXPECTED_DOCUMENT_COUNT,
            "Invalid authorized document inventory.",
        )

        require(
            authorization["prediction_record_count"]
            == EXPECTED_DOCUMENT_COUNT * 2,
            "Incomplete authorized prediction inventory.",
        )

        context = load_frozen_context()

        validate_ground_truth_context(
            context,
            authorized_ids,
        )

        document_ids = sorted(authorized_ids)

        # Verify that every required annotation exists before
        # beginning to parse annotation contents.
        annotation_paths = {
            document_id: resolve_annotation_path(document_id)
            for document_id in document_ids
        }

        verify_authorized_inputs(
            authorization["fingerprints"]
        )

        documents = {}

        annotation_hashes = {}

        field_counts = Counter()

        invalid_bbox_counts = Counter()

        for document_id in document_ids:

            require(
                document_id
                in self.authorization_guard.test_ids,
                f"Unauthorized annotation: {document_id}",
            )

            annotation_path = annotation_paths[document_id]

            annotation, source_hash = read_annotation(
                annotation_path
            )

            page_metadata = get_first_page(
                context["metadata"][document_id]
            )

            # Reuse the frozen original parser.
            document = parse_annotation(
                document_id,
                annotation,
                page_metadata,
                context["selected_fields"],
            )

            require(
                document["document_id"] == document_id,
                "Parsed annotation identity mismatch.",
            )

            require(
                sha256_file(annotation_path) == source_hash,
                f"Annotation changed during parsing: {document_id}",
            )

            documents[document_id] = document

            annotation_hashes[document_id] = source_hash

            field_counts.update(
                document["field_counts"]
            )

            invalid_bbox_counts.update(
                document["invalid_bbox_counts"]
            )

        require(
            len(documents) == EXPECTED_DOCUMENT_COUNT,
            "Incomplete held-out ground truth.",
        )

        require(
            set(documents) == set(authorized_ids),
            "Loaded ground truth differs from authorized partition.",
        )

        require(
            set(annotation_hashes) == set(documents),
            "Annotation fingerprint coverage mismatch.",
        )

        require(
            sum(field_counts.values())
            == sum(
                len(document["occurrences"])
                for document in documents.values()
            ),
            "Ground-truth occurrence accounting mismatch.",
        )

        # Verify annotation and prediction integrity after loading.
        verify_annotation_fingerprints(
            annotation_hashes
        )

        verify_authorized_inputs(
            authorization["fingerprints"]
        )

        self.authorization_guard.guard.verify_final_freeze()

        return {
            "dataset_split": "test",

            "documents": documents,

            "annotation_sha256": annotation_hashes,

            "selected_fields": list(
                context["selected_fields"]
            ),

            "split_sha256": context["split_sha256"],

            "field_config_sha256": (
                context["field_config_sha256"]
            ),

            "documents_loaded": len(documents),

            "total_occurrences": sum(
                field_counts.values()
            ),

            "field_counts": dict(field_counts),

            "invalid_bbox_counts": dict(
                invalid_bbox_counts
            ),

            "dimension_mismatch_documents": sum(
                not document["dimensions_match"]
                for document in documents.values()
            ),

            "excluded_document_field_groups": sum(
                len(document["excluded_groups"])
                for document in documents.values()
            ),

            "test_annotations_accessed": True,

            "loader_version": VERSION,

            "inference_run_id": INFERENCE_RUN_ID,

            "evaluation_input_sha256": dict(
                authorization["fingerprints"]
            ),

            "authorization_passed": True,

            "annotations_unchanged": True,

            "finalized_predictions_unchanged": True,

            "frozen_inputs_unchanged": True,
        }


def main():
    """Verify authorization without loading real annotations."""

    print("HELD-OUT GROUND-TRUTH LOADER")
    print("=" * 65)

    try:

        authorization = (
            HeldOutEvaluationGuard().verify()
        )

        context = load_frozen_context()

        validate_ground_truth_context(
            context,
            authorization["document_ids"],
        )

        verify_authorized_inputs(
            authorization["fingerprints"]
        )

    except (
        HeldOutAccessError,
        OSError,
        ValueError,
    ) as exc:

        print(f"VERIFICATION FAILED: {exc}")

        return 2

    print("PASS: Evaluation authorization")
    print("PASS: Frozen dataset partition")
    print("PASS: Frozen field configuration")
    print("PASS: Held-out metadata coverage")
    print("PASS: Finalized prediction fingerprints")

    print(
        "Authorized documents:",
        authorization["document_count"],
    )

    print(
        "Selected fields:",
        len(context["selected_fields"]),
    )

    print("Ground-truth annotations accessed: False")

    print("Actual annotation loading reserved for evaluation.")

    print("\nGROUND-TRUTH LOADER PRE-FLIGHT: PASSED")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
