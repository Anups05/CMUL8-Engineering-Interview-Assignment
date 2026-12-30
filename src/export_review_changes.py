
"""Reconstruct reviewer changes from original and final Label Studio regions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]

LS = ROOT / "artifacts/label_studio"

MANIFEST = LS / "imports/review_manifest_v1.json"

TASKS = LS / "imports/label_studio_tasks_v1/tasks.json"

REGION_METADATA = (
    LS / "imports/label_studio_tasks_v1/region_metadata.json"
)

EXPORT = LS / "exports/human_review_export_v1.json"

REVIEWED = LS / "reviewed/human_review_dev_v1/predictions.json"

PROVENANCE = LS / "reviewed/human_review_dev_v1/provenance.json"

REVIEW_SUMMARY = LS / "reviewed/human_review_dev_v1/summary.json"

PROPOSALS = (
    ROOT
    / "artifacts/submission/grounded_proposals/development_improved.jsonl"
)

EXPORT_MANIFEST = ROOT / "artifacts/submission/export_manifest_v1.json"

MACHINE = (
    ROOT
    / "artifacts/predictions/improved/development"
    / "field_policy_integrated_dev_v1/predictions.json"
)

OUTPUT = LS / "review_changes"

EXPECTED_DOCUMENTS = 20
EXPECTED_BEFORE = 47
EXPECTED_AFTER = 67

BOX_TOLERANCE = 0.001

FIELDS = {
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
}

INPUTS = [
    MANIFEST,
    TASKS,
    REGION_METADATA,
    EXPORT,
    REVIEWED,
    PROVENANCE,
    REVIEW_SUMMARY,
    PROPOSALS,
    EXPORT_MANIFEST,
    MACHINE,
]

EXPECTED_HASHES = {
    MANIFEST: (
        "3804c1322f33a6af474dd286c412a698f"
        "053044022bf1108e150433a8c14464c"
    ),
    EXPORT: (
        "3029c07b0f5bf03051e8ebbf212b64f247"
        "ed843c43ee66b37e39d4890718ab0e"
    ),
    REVIEWED: (
        "cd2e0bfa7e5a1989340152b209ec8f785"
        "a588c79d746049ad70147e1b3c78619"
    ),
    MACHINE: (
        "bb591b384a6b78dddea74f77f92442e2d"
        "76252a2f476acbcbfb560bedf42080f"
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


def fingerprint_inputs():
    return {
        relative(path): sha256(path)
        for path in INPUTS
    }


def index_records(records, key):
    output = {}

    for record in records:
        identifier = record[key]

        require(
            identifier not in output,
            f"Duplicate {key}: {identifier}",
        )

        output[identifier] = record

    return output


def box_list(box):
    if isinstance(box, dict):
        return [
            float(box[key])
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]

    require(len(box) == 4, "Invalid bounding box")

    return [float(value) for value in box]


def boxes_equal(first, second):
    return all(
        math.isclose(
            a,
            b,
            rel_tol=0,
            abs_tol=BOX_TOLERANCE,
        )
        for a, b in zip(
            box_list(first),
            box_list(second),
        )
    )


def validate_box(box, width, height):
    x1, y1, x2, y2 = box

    require(
        all(math.isfinite(v) for v in box),
        "Non-finite bounding box",
    )

    require(
        -BOX_TOLERANCE <= x1 < x2 <= width + BOX_TOLERANCE
        and -BOX_TOLERANCE <= y1 < y2 <= height + BOX_TOLERANCE,
        f"Bounding box outside image: {box}",
    )


def percentage_box(value, width, height):
    x = float(value["x"])
    y = float(value["y"])
    w = float(value["width"])
    h = float(value["height"])

    require(
        float(value.get("rotation", 0)) == 0,
        "Rotated regions are unsupported",
    )

    box = [
        round(x * width / 100, 6),
        round(y * height / 100, 6),
        round((x + w) * width / 100, 6),
        round((y + h) * height / 100, 6),
    ]

    validate_box(box, width, height)

    return box


def parse_regions(results, width, height):
    grouped = defaultdict(dict)

    for result in results:
        kind = result.get("type")

        if kind not in {"rectanglelabels", "textarea"}:
            continue

        region_id = str(result["id"])

        require(
            kind not in grouped[region_id],
            f"Duplicate {kind} for region {region_id}",
        )

        grouped[region_id][kind] = result

    regions = {}

    for region_id, group in grouped.items():
        require(
            set(group) == {"rectanglelabels", "textarea"},
            f"Unpaired region: {region_id}",
        )

        rectangle = group["rectanglelabels"]
        transcription = group["textarea"]

        for result in (rectangle, transcription):
            require(
                int(result.get("original_width", width)) == width
                and int(result.get("original_height", height)) == height,
                f"Image dimensions differ: {region_id}",
            )

            require(
                float(result.get("image_rotation", 0)) == 0,
                f"Rotated image: {region_id}",
            )

        labels = rectangle["value"]["rectanglelabels"]
        texts = transcription["value"]["text"]

        require(
            len(labels) == 1 and labels[0] in FIELDS,
            f"Invalid field label: {region_id}",
        )

        require(
            len(texts) == 1
            and isinstance(texts[0], str)
            and texts[0].strip(),
            f"Invalid transcription: {region_id}",
        )

        bbox = percentage_box(
            rectangle["value"],
            width,
            height,
        )

        # Some Label Studio textarea exports omit geometry.
        # When present, it must agree with the rectangle.
        text_value = transcription["value"]

        if all(
            key in text_value
            for key in ("x", "y", "width", "height")
        ):
            text_bbox = percentage_box(
                text_value,
                width,
                height,
            )

            require(
                boxes_equal(bbox, text_bbox),
                f"Region geometry mismatch: {region_id}",
            )

        regions[region_id] = {
            "region_id": region_id,
            "field": labels[0],
            "raw_text": texts[0],
            "bbox": bbox,
            "rectangle_origin": rectangle.get("origin"),
            "transcription_origin": transcription.get("origin"),
        }

    return regions


def identify_document(task, known_ids):
    data = task.get("data", {})

    for key in ("document_id", "doc_id"):
        value = data.get(key)

        if value in known_ids:
            return value

    # Fall back to the exact invoice image filename.
    matches = set()

    for value in data.values():
        if not isinstance(value, str):
            continue

        normalized = value.replace("\\", "/")

        for document_id in known_ids:
            if normalized.split("/")[-1] == f"{document_id}.png":
                matches.add(document_id)

    require(
        len(matches) == 1,
        "Cannot identify original task document unambiguously",
    )

    return next(iter(matches))


def original_regions(task, width, height):
    predictions = task.get("predictions", [])

    if not predictions:
        return {}

    require(
        len(predictions) == 1,
        "Expected one original prediction set per task",
    )

    return parse_regions(
        predictions[0]["result"],
        width,
        height,
    )


def link_machine_proposals(regions, proposals):
    """
    Match original imported regions to grounded proposals.

    Exact field, transcription and pixel geometry are required.
    No nearest-neighbor guessing is performed.
    """
    linked = {}
    used = set()

    for region_id, region in regions.items():
        candidates = [
            proposal
            for proposal in proposals
            if proposal["proposal_id"] not in used
            and proposal["field"] == region["field"]
            and region["raw_text"] in (
                proposal["raw_text"],
                proposal["value"],
                proposal["normalized_text"],
            )
            and boxes_equal(
                proposal["bbox"],
                region["bbox"],
            )
        ]

        require(
            len(candidates) == 1,
            f"Ambiguous or missing grounded proposal: "
            f"{region_id}; candidates={len(candidates)}",
        )

        proposal = candidates[0]
        used.add(proposal["proposal_id"])

        linked[region_id] = {
            **region,
            "proposal_id": proposal["proposal_id"],
            "raw_text": proposal["raw_text"],
            "imported_text": region["raw_text"],
            "normalized_text": proposal["normalized_text"],
            "value": proposal["value"],
            "bbox": box_list(proposal["bbox"]),
        }

    require(
        len(used) == len(proposals),
        "Not all original proposals were linked",
    )

    return linked


def link_reviewed_fields(regions, fields):
    linked = {}
    used = set()

    for region_id, region in regions.items():
        candidates = [
            (index, field)
            for index, field in enumerate(fields)
            if index not in used
            and field["field_name"] == region["field"]
            and field["page_number"] == 1
            and field["raw_text"].strip() == region["raw_text"].strip()
            and boxes_equal(
                field["bbox"],
                region["bbox"],
            )
        ]

        require(
            len(candidates) == 1,
            f"Ambiguous or missing reviewed field: {region_id}",
        )

        index, field = candidates[0]
        used.add(index)

        linked[region_id] = {
            **region,
            "raw_text": field["raw_text"],
            "normalized_text": field["normalized_text"],
            "value": (
                field["normalized_text"]
                or field["raw_text"]
            ),
            "bbox": box_list(field["bbox"]),
        }

    require(
        len(used) == len(fields),
        "Not all reviewed fields were linked",
    )

    return linked


def make_change(document, provenance, before, after):
    if before is None:
        action = "add"
    elif after is None:
        action = "reject"
    else:
        unchanged = (
            before["field"] == after["field"]
            and before["imported_text"] == after["raw_text"]
            and boxes_equal(before["bbox"], after["bbox"])
        )

        action = "accept" if unchanged else "correct"

    region_id = (
        after["region_id"]
        if after is not None
        else before["region_id"]
    )

    identity = (
        f"{document['document_id']}|"
        f"{provenance['task_id']}|"
        f"{region_id}|{action}"
    )

    change_id = (
        "review-"
        + hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:24]
    )

    return {
        "schema_version": "1.0",
        "change_id": change_id,
        "document_id": document["document_id"],
        "dataset_split": "development",
        "task_id": provenance["task_id"],
        "annotation_id": provenance["annotation_id"],
        "selection_category": document["selection_category"],
        "proposal_id": (
            before["proposal_id"]
            if before is not None
            else None
        ),
        "original_region_id": (
            before["region_id"]
            if before is not None
            else None
        ),
        "reviewed_region_id": (
            after["region_id"]
            if after is not None
            else None
        ),
        "field": (
            after["field"]
            if after is not None
            else before["field"]
        ),
        "page_number": 1,
        "image_width": document["image_width"],
        "image_height": document["image_height"],
        "action": action,
        "before": before,
        "after": after,
        "field_changed": (
            before["field"] != after["field"]
            if before is not None and after is not None
            else None
        ),
        "value_changed": (
            before["imported_text"] != after["raw_text"]
            if before is not None and after is not None
            else None
        ),
        "bbox_changed": (
            not boxes_equal(before["bbox"], after["bbox"])
            if before is not None and after is not None
            else None
        ),
        "annotation_created_at": provenance.get("created_at"),
        "annotation_updated_at": provenance.get("updated_at"),
        "action_timestamp": None,
        "record_type": "retrospective_region_diff",
        "matching_method": (
            "same_label_studio_region_id"
            if before is not None and after is not None
            else "region_presence_difference"
        ),
    }


def build_changes():
    initial_hashes = fingerprint_inputs()

    for path, expected in EXPECTED_HASHES.items():
        require(
            sha256(path) == expected,
            f"Protected input changed: {relative(path)}",
        )

    submission_manifest = read_json(EXPORT_MANIFEST)

    proposal_key = PROPOSALS.relative_to(
        ROOT / "artifacts/submission"
    ).as_posix()

    require(
        submission_manifest["output_sha256"][proposal_key]
        == sha256(PROPOSALS),
        "Grounded proposal fingerprint mismatch",
    )

    manifest = read_json(MANIFEST)

    require(
        manifest["dataset_split"] == "development",
        "Review must use development documents only",
    )

    documents = index_records(
        manifest["documents"],
        "document_id",
    )

    known_ids = set(documents)

    require(
        len(documents) == EXPECTED_DOCUMENTS,
        "Incorrect review document count",
    )

    task_data = read_json(TASKS)

    if isinstance(task_data, dict):
        task_data = task_data["tasks"]

    require(
        isinstance(task_data, list),
        "Unexpected original task format",
    )

    original_tasks = {}

    for task in task_data:
        document_id = identify_document(task, known_ids)

        require(
            document_id not in original_tasks,
            f"Duplicate imported task: {document_id}",
        )

        original_tasks[document_id] = task

    exports = index_records(
        read_json(EXPORT),
        "id",
    )

    reviewed = index_records(
        read_json(REVIEWED),
        "document_id",
    )

    provenance = index_records(
        read_json(PROVENANCE),
        "document_id",
    )

    require(
        set(original_tasks)
        == set(reviewed)
        == set(provenance)
        == known_ids,
        "Review document coverage mismatch",
    )

    require(
        len(exports) == EXPECTED_DOCUMENTS,
        "Incorrect exported task count",
    )

    require(
        {p["task_id"] for p in provenance.values()}
        == set(exports),
        "Exported task IDs do not match provenance",
    )

    proposals_by_document = defaultdict(list)

    for proposal in read_jsonl(PROPOSALS):
        if (
            proposal["document_id"] in known_ids
            and proposal["page_number"] == 1
        ):
            require(
                proposal["dataset_split"] == "development"
                and proposal["method"] == "improved"
                and not proposal["post_evaluation_extension"],
                "Invalid proposal source",
            )

            proposals_by_document[
                proposal["document_id"]
            ].append(proposal)

    changes = []
    document_summaries = []

    before_count = 0
    after_count = 0

    for document_id in sorted(known_ids):
        document = documents[document_id]
        prov = provenance[document_id]
        reviewed_record = reviewed[document_id]

        require(
            document["dataset_split"] == "development"
            and reviewed_record["dataset_split"] == "development"
            and reviewed_record["method"] == "human_reviewed"
            and reviewed_record["status"] == "success",
            f"Invalid review scope: {document_id}",
        )

        width = int(document["image_width"])
        height = int(document["image_height"])

        before_regions = original_regions(
            original_tasks[document_id],
            width,
            height,
        )

        task = exports[prov["task_id"]]

        annotations = [
            annotation
            for annotation in task["annotations"]
            if annotation["id"] == prov["annotation_id"]
        ]

        require(
            len(annotations) == 1,
            f"Annotation ID mismatch: {document_id}",
        )

        annotation = annotations[0]

        require(
            not annotation.get("was_cancelled", False),
            f"Cancelled annotation: {document_id}",
        )

        after_regions = parse_regions(
            annotation["result"],
            width,
            height,
        )

        expected_regions = {
            str(region["region_id"]): region["field_name"]
            for region in prov["regions"]
        }

        require(
            expected_regions
            == {
                region_id: region["field"]
                for region_id, region in after_regions.items()
            },
            f"Region provenance mismatch: {document_id}",
        )

        before = link_machine_proposals(
            before_regions,
            proposals_by_document[document_id],
        )

        after = link_reviewed_fields(
            after_regions,
            reviewed_record["fields"],
        )

        require(
            len(before)
            == document["predicted_field_count"]
            == prov["machine_predicted_field_count"],
            f"Original count mismatch: {document_id}",
        )

        require(
            len(after) == prov["reviewed_field_count"],
            f"Reviewed count mismatch: {document_id}",
        )

        document_changes = []

        for region_id in sorted(set(before) | set(after)):
            change = make_change(
                document,
                prov,
                before.get(region_id),
                after.get(region_id),
            )

            document_changes.append(change)

        counts = Counter(
            change["action"]
            for change in document_changes
        )

        require(
            counts["accept"]
            + counts["correct"]
            + counts["reject"]
            == len(before),
            f"Before accounting mismatch: {document_id}",
        )

        require(
            counts["accept"]
            + counts["correct"]
            + counts["add"]
            == len(after),
            f"After accounting mismatch: {document_id}",
        )

        before_count += len(before)
        after_count += len(after)

        changes.extend(document_changes)

        document_summaries.append({
            "document_id": document_id,
            "task_id": prov["task_id"],
            "annotation_id": prov["annotation_id"],
            "original_fields": len(before),
            "reviewed_fields": len(after),
            "actions": {
                action: counts[action]
                for action in (
                    "accept",
                    "reject",
                    "correct",
                    "add",
                )
            },
        })

    require(
        before_count == EXPECTED_BEFORE,
        f"Expected 47 original fields, got {before_count}",
    )

    require(
        after_count == EXPECTED_AFTER,
        f"Expected 67 reviewed fields, got {after_count}",
    )

    require(
        len({change["change_id"] for change in changes})
        == len(changes),
        "Duplicate change IDs",
    )

    linked_ids = [
        change["proposal_id"]
        for change in changes
        if change["proposal_id"] is not None
    ]

    require(
        len(linked_ids) == len(set(linked_ids)) == EXPECTED_BEFORE,
        "Original proposal coverage mismatch",
    )

    counts = Counter(
        change["action"]
        for change in changes
    )

    require(
        counts["add"] - counts["reject"]
        == EXPECTED_AFTER - EXPECTED_BEFORE,
        "Net field change accounting mismatch",
    )

    require(
        fingerprint_inputs() == initial_hashes,
        "Input files changed during processing",
    )

    summary = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset_split": "development",
        "review_document_count": EXPECTED_DOCUMENTS,
        "original_proposal_count": before_count,
        "reviewed_field_count": after_count,
        "change_record_count": len(changes),
        "net_field_change": after_count - before_count,
        "action_counts": {
            action: counts[action]
            for action in (
                "accept",
                "reject",
                "correct",
                "add",
            )
        },
        "value_corrections": sum(
            change["value_changed"] is True
            for change in changes
        ),
        "bbox_corrections": sum(
            change["bbox_changed"] is True
            for change in changes
        ),
        "field_label_corrections": sum(
            change["field_changed"] is True
            for change in changes
        ),
        "box_comparison_tolerance_pixels": BOX_TOLERANCE,
        "proposal_coverage_verified": True,
        "reviewed_region_coverage_verified": True,
        "action_accounting_verified": True,
        "protected_inputs_unchanged": True,
        "ground_truth_accessed": False,
        "held_out_test_accessed": False,
        "ocr_performed": False,
        "prediction_tuning_performed": False,
        "validation_passed": True,
        "record_type": "retrospective_region_diff",
        "input_sha256": initial_hashes,
        "documents": document_summaries,
        "limitations": [
            "Records reconstruct original versus final regions.",
            "They are not historical Label Studio click events.",
            "Annotation timestamps are not individual action timestamps.",
            "Deleted and recreated regions are counted as reject and add.",
            "No speculative matching of different region IDs is performed.",
            "Human review was AI-assisted and development-only.",
            "Original import tasks and final export provide region identity.",
            "Region metadata is retained and fingerprinted as supporting evidence.",
        ],
    }

    return changes, summary


def write_outputs(changes, summary):
    require(
        not OUTPUT.exists(),
        f"Output already exists: {OUTPUT}",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix="review_changes_",
        dir=OUTPUT.parent,
    ) as temporary:
        staging = Path(temporary) / "review_changes"
        staging.mkdir()

        changes_path = staging / "review_changes.jsonl"

        with changes_path.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as handle:
            for change in changes:
                handle.write(
                    json.dumps(
                        change,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )

        require(
            read_jsonl(changes_path) == changes,
            "Written change records failed round-trip validation",
        )

        summary["output_sha256"] = {
            "review_changes.jsonl": sha256(changes_path),
        }

        summary_path = staging / "summary.json"

        with summary_path.open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as handle:
            json.dump(
                summary,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")

        require(
            read_json(summary_path) == summary,
            "Written summary failed round-trip validation",
        )

        require(
            fingerprint_inputs() == summary["input_sha256"],
            "Inputs changed before output publication",
        )

        staging.rename(OUTPUT)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write validated review change artifacts",
    )

    args = parser.parse_args()

    try:
        changes, summary = build_changes()

        if args.apply:
            write_outputs(changes, summary)

        print("\nLABEL STUDIO REVIEW CHANGE EXPORT")
        print("=" * 60)

        print(
            "Mode:",
            "WRITE" if args.apply else "READ-ONLY",
        )

        print("Reviewed documents:", EXPECTED_DOCUMENTS)
        print("Original proposals:", EXPECTED_BEFORE)
        print("Reviewed fields:", EXPECTED_AFTER)
        print("Change records:", len(changes))

        for action, count in summary["action_counts"].items():
            print(f"{action.capitalize()}: {count}")

        print(
            "Value corrections:",
            summary["value_corrections"],
        )

        print(
            "Bounding-box corrections:",
            summary["bbox_corrections"],
        )

        print("Net additional fields:", summary["net_field_change"])
        print("Input fingerprints verified:", len(INPUTS))
        print("Original inputs unchanged: True")
        print("Proposal coverage verified: True")
        print("Reviewed region coverage verified: True")
        print("Action accounting verified: True")
        print("Ground truth accessed: False")
        print("Held-out test accessed: False")
        print("OCR performed: False")
        print("Prediction tuning performed: False")

        if args.apply:
            print("Output:", relative(OUTPUT))

        print("\nREVIEW CHANGE EXPORT: PASSED")

        return 0

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        print(
            f"REVIEW CHANGE EXPORT FAILED: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
