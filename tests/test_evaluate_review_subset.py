
"""Tests for development-only human review subset evaluation."""

import sys

from copy import deepcopy
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

import evaluate_review_subset as review


FIELDS = [
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
]

DEV_IDS = [
    f"dev{i:03d}"
    for i in range(200)
]

TEST_IDS = [
    f"test{i:03d}"
    for i in range(150)
]

REVIEW_IDS = DEV_IDS[:20]


def make_context():

    return {
        "split": {
            "development": DEV_IDS,
            "test": TEST_IDS,
        },
        "selected_fields": FIELDS,
        "split_sha256": "synthetic_split_hash",
        "field_config_sha256": "synthetic_field_hash",
        "metadata": {},
    }


def make_manifest():

    categories = [
        category
        for category, count
        in review.EXPECTED_CATEGORY_COUNTS.items()
        for _ in range(count)
    ]

    return {
        "dataset_split": "development",
        "selected_document_count": 20,
        "category_counts": dict(
            review.EXPECTED_CATEGORY_COUNTS
        ),
        "documents": [
            {
                "document_id": document_id,
                "dataset_split": "development",
                "page_number": 1,
                "selection_category": category,
            }
            for document_id, category
            in zip(REVIEW_IDS, categories)
        ],
    }


def make_prediction(
    document_id,
    method="improved",
    fields=None,
):

    return {
        "schema_version": "1.0",
        "document_id": document_id,
        "dataset_split": "development",
        "method": method,
        "status": "success",
        "processing_time_seconds": 0.1,
        "pages_processed": [1],
        "fields": list(fields or []),
        "errors": [],
    }


def make_field(
    raw_text="12345",
    bbox=None,
):

    return {
        "field_name": "invoice_number",
        "raw_text": raw_text,
        "normalized_text": raw_text,
        "page_number": 1,
        "bbox": bbox or {
            "xmin": 10,
            "ymin": 10,
            "xmax": 100,
            "ymax": 30,
        },
        "confidence": None,
    }


def make_ground_truth(
    document_id="dev000",
    exclude=False,
):

    occurrence = {
        **make_field(),
        "document_id": document_id,
        "bbox_valid": True,
        "dimensions_match": not exclude,
    }

    return {
        "dataset_split": "development",
        "selected_fields": FIELDS,
        "documents": {
            document_id: {
                "document_id": document_id,
                "occurrences": [occurrence],
                "dimensions_match": not exclude,
                "excluded_groups": (
                    {
                        "invoice_number": [
                            "unresolved_coordinate_mismatch"
                        ]
                    }
                    if exclude
                    else {}
                ),
            }
        },
        "annotation_sha256": {
            document_id: "synthetic_hash"
        },
        "field_counts": {
            "invoice_number": 1
        },
        "total_occurrences": 1,
        "invalid_bbox_counts": {},
        "dimension_mismatch_documents": int(exclude),
        "excluded_document_field_groups": int(exclude),
        "split_sha256": "synthetic_split_hash",
        "field_config_sha256": "synthetic_field_hash",
    }


def evaluate(
    fields,
    method="improved",
    exclude=False,
):

    prediction = make_prediction(
        "dev000",
        method,
        fields,
    )

    return review.evaluate_method(
        [prediction],
        make_ground_truth(exclude=exclude),
        {
            "evaluation_version": "1.0",
            "iou_threshold": 0.5,
        },
        method,
        "synthetic_run",
        "synthetic_prediction_hash",
    )


def test_valid_manifest():

    ids = review.validate_manifest(
        make_manifest(),
        make_context(),
    )

    assert ids == sorted(REVIEW_IDS)


def test_duplicate_manifest_document_rejected():

    manifest = make_manifest()

    manifest["documents"][1]["document_id"] = (
        REVIEW_IDS[0]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


def test_manifest_wrong_count_rejected():

    manifest = make_manifest()

    manifest["documents"].pop()

    with pytest.raises(ValueError, match="count"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


def test_manifest_test_document_rejected():

    manifest = make_manifest()

    manifest["documents"][0]["document_id"] = (
        TEST_IDS[0]
    )

    with pytest.raises(ValueError, match="non-development"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


def test_manifest_wrong_split_rejected():

    manifest = make_manifest()

    manifest["dataset_split"] = "test"

    with pytest.raises(ValueError, match="development"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


def test_manifest_wrong_page_rejected():

    manifest = make_manifest()

    manifest["documents"][0]["page_number"] = 2

    with pytest.raises(ValueError, match="page"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


def test_manifest_wrong_category_rejected():

    manifest = make_manifest()

    manifest["documents"][0]["selection_category"] = (
        "unexpected"
    )

    with pytest.raises(ValueError, match="category"):
        review.validate_manifest(
            manifest,
            make_context(),
        )


@pytest.mark.parametrize(
    "method",
    ["baseline", "improved"],
)
def test_select_automated_subset(method):

    predictions = [
        make_prediction(document_id, method)
        for document_id in reversed(DEV_IDS)
    ]

    result = review.select_predictions(
        predictions,
        REVIEW_IDS,
        method,
        set(DEV_IDS),
    )

    assert len(result) == 20

    assert [
        item["document_id"]
        for item in result
    ] == sorted(REVIEW_IDS)


def test_select_human_subset():

    predictions = [
        make_prediction(
            document_id,
            "human_reviewed",
        )
        for document_id in REVIEW_IDS
    ]

    result = review.select_predictions(
        predictions,
        REVIEW_IDS,
        "human_reviewed",
        set(DEV_IDS),
    )

    assert len(result) == 20


def test_duplicate_predictions_rejected():

    predictions = [
        make_prediction(document_id)
        for document_id in DEV_IDS
    ]

    predictions.append(
        deepcopy(predictions[0])
    )

    with pytest.raises(ValueError, match="Duplicate"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "improved",
            set(DEV_IDS),
        )


def test_incomplete_automated_predictions_rejected():

    predictions = [
        make_prediction(document_id)
        for document_id in DEV_IDS[:-1]
    ]

    with pytest.raises(ValueError, match="Incomplete"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "improved",
            set(DEV_IDS),
        )


def test_incomplete_human_predictions_rejected():

    predictions = [
        make_prediction(
            document_id,
            "human_reviewed",
        )
        for document_id in REVIEW_IDS[:-1]
    ]

    with pytest.raises(ValueError, match="coverage"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "human_reviewed",
            set(DEV_IDS),
        )


def test_extra_human_prediction_rejected():

    predictions = [
        make_prediction(
            document_id,
            "human_reviewed",
        )
        for document_id in DEV_IDS[:21]
    ]

    with pytest.raises(ValueError, match="coverage"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "human_reviewed",
            set(DEV_IDS),
        )


def test_wrong_prediction_method_rejected():

    predictions = [
        make_prediction(document_id)
        for document_id in DEV_IDS
    ]

    predictions[0]["method"] = "baseline"

    with pytest.raises(ValueError, match="method"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "improved",
            set(DEV_IDS),
        )


def test_wrong_prediction_split_rejected():

    predictions = [
        make_prediction(document_id)
        for document_id in DEV_IDS
    ]

    predictions[0]["dataset_split"] = "test"

    with pytest.raises(ValueError, match="split"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "improved",
            set(DEV_IDS),
        )


def test_out_of_scope_field_rejected():

    predictions = [
        make_prediction(document_id)
        for document_id in DEV_IDS
    ]

    field = make_field()
    field["page_number"] = 2

    predictions[0]["fields"] = [field]

    with pytest.raises(ValueError, match="Out-of-scope"):
        review.select_predictions(
            predictions,
            REVIEW_IDS,
            "improved",
            set(DEV_IDS),
        )


def test_ground_truth_test_access_rejected(
    tmp_path,
):

    with pytest.raises(ValueError, match="outside development"):
        review.load_subset_ground_truth(
            [TEST_IDS[0]],
            make_context(),
            annotation_dir=tmp_path,
        )


def test_ground_truth_duplicate_ids_rejected(
    tmp_path,
):

    with pytest.raises(ValueError, match="Duplicate"):
        review.load_subset_ground_truth(
            [DEV_IDS[0], DEV_IDS[0]],
            make_context(),
            annotation_dir=tmp_path,
        )


def test_missing_ground_truth_rejected(
    tmp_path,
):

    with pytest.raises(ValueError, match="Missing annotation"):
        review.load_subset_ground_truth(
            [DEV_IDS[0]],
            make_context(),
            annotation_dir=tmp_path,
        )


def test_only_selected_annotations_loaded(
    tmp_path,
    monkeypatch,
):

    context = make_context()

    context["metadata"][DEV_IDS[0]] = {
        "pages": [
            {
                "page_number": 1,
                "image_width": 200,
                "image_height": 100,
            }
        ]
    }

    annotation_path = (
        tmp_path / f"{DEV_IDS[0]}.json"
    )

    annotation_path.write_text(
        "{}",
        encoding="utf-8",
    )

    loaded_ids = []

    def fake_parse(
        document_id,
        annotation,
        page_metadata,
        selected_fields,
    ):

        loaded_ids.append(document_id)

        return {
            "document_id": document_id,
            "occurrences": [],
            "field_counts": {},
            "invalid_bbox_counts": {},
            "dimensions_match": True,
            "excluded_groups": {},
        }

    monkeypatch.setattr(
        review,
        "parse_annotation",
        fake_parse,
    )

    result = review.load_subset_ground_truth(
        [DEV_IDS[0]],
        context,
        annotation_dir=tmp_path,
    )

    assert loaded_ids == [DEV_IDS[0]]
    assert result["documents_loaded"] == 1
    assert result["test_annotations_accessed"] is False


def test_perfect_match():

    summary, details = evaluate(
        [make_field()]
    )

    for metric in (
        "text",
        "localization",
        "joint",
    ):

        micro = summary["metrics"][metric][
            "micro_average"
        ]

        assert micro["tp"] == 1
        assert micro["fp"] == 0
        assert micro["fn"] == 0
        assert micro["f1"] == 1.0

    assert len(details["documents"]) == 1


def test_missing_prediction_counts_as_false_negative():

    summary, _ = evaluate([])

    for metric in review.METRIC_NAMES:

        micro = summary["metrics"][metric][
            "micro_average"
        ]

        assert micro["tp"] == 0
        assert micro["fp"] == 0
        assert micro["fn"] == 1


def test_wrong_text_correct_localization():

    summary, _ = evaluate(
        [make_field(raw_text="99999")]
    )

    assert summary["metrics"]["text"][
        "micro_average"
    ]["tp"] == 0

    assert summary["metrics"]["localization"][
        "micro_average"
    ]["tp"] == 1

    assert summary["metrics"]["joint"][
        "micro_average"
    ]["tp"] == 0


def test_correct_text_wrong_localization():

    summary, _ = evaluate(
        [
            make_field(
                bbox={
                    "xmin": 500,
                    "ymin": 500,
                    "xmax": 600,
                    "ymax": 530,
                }
            )
        ]
    )

    assert summary["metrics"]["text"][
        "micro_average"
    ]["tp"] == 1

    assert summary["metrics"]["localization"][
        "micro_average"
    ]["tp"] == 0

    assert summary["metrics"]["joint"][
        "micro_average"
    ]["tp"] == 0


def test_coordinate_mismatch_exclusion():

    summary, _ = evaluate(
        [make_field()],
        exclude=True,
    )

    assert summary["metrics"]["text"][
        "micro_average"
    ]["tp"] == 1

    for metric in (
        "localization",
        "joint",
    ):

        result = summary["metrics"][metric]

        assert result["exclusions"][
            "ground_truth_count"
        ] == 1

        assert result["exclusions"][
            "prediction_count"
        ] == 1

        assert result["micro_average"][
            "ground_truth_support"
        ] == 0


def test_macro_includes_all_selected_fields():

    summary, _ = evaluate(
        [make_field()]
    )

    macro = summary["metrics"]["joint"][
        "macro_average"
    ]

    assert macro["fields_included"] == 5
    assert macro["f1"] == pytest.approx(0.2)


def test_stored_normalization_not_used():

    field = make_field()

    field["normalized_text"] = "incorrect"

    summary, _ = evaluate([field])

    assert summary["metrics"]["text"][
        "micro_average"
    ]["tp"] == 1

    assert summary[
        "stored_normalization_difference_counts"
    ]["invoice_number"] == 1


def test_matching_is_one_to_one():

    summary, _ = evaluate(
        [
            make_field(),
            make_field(
                bbox={
                    "xmin": 11,
                    "ymin": 10,
                    "xmax": 100,
                    "ymax": 30,
                }
            ),
        ]
    )

    micro = summary["metrics"]["joint"][
        "micro_average"
    ]

    assert micro["tp"] == 1
    assert micro["fp"] == 1
    assert micro["fn"] == 0


def test_equal_ground_truth_support():

    improved, _ = evaluate(
        [make_field()],
        method="improved",
    )

    human, _ = evaluate(
        [],
        method="human_reviewed",
    )

    review.verify_equal_ground_truth_support({
        "improved": improved,
        "human_reviewed": human,
    })


def test_different_document_scope_rejected():

    summary, _ = evaluate(
        [make_field()]
    )

    other = deepcopy(summary)

    other["document_ids"] = ["dev001"]

    with pytest.raises(ValueError, match="scope"):
        review.verify_equal_ground_truth_support({
            "improved": summary,
            "human_reviewed": other,
        })


def test_different_ground_truth_support_rejected():

    summary, _ = evaluate(
        [make_field()]
    )

    other = deepcopy(summary)

    other["metrics"]["joint"]["micro_average"][
        "ground_truth_support"
    ] = 99

    with pytest.raises(ValueError, match="support"):
        review.verify_equal_ground_truth_support({
            "improved": summary,
            "human_reviewed": other,
        })


def test_count_fields_preserves_occurrences():

    prediction = make_prediction(
        DEV_IDS[0],
        fields=[
            make_field("12345"),
            make_field("67890"),
        ],
    )

    counts = review.count_fields(
        [prediction]
    )

    assert counts["invoice_number"] == 2


def test_existing_output_cannot_be_overwritten(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        review,
        "OUTPUT_ROOT",
        tmp_path,
    )

    existing = tmp_path / "existing_run"

    existing.mkdir()

    marker = existing / "marker.txt"

    marker.write_text(
        "preserve",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="already exists"):
        review.run_evaluation(
            "existing_run"
        )

    assert marker.read_text(
        encoding="utf-8"
    ) == "preserve"
