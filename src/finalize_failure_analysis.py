
import argparse
import json
import sys

from collections import Counter
from datetime import datetime, timezone

from review_baseline_failures import (
    ROOT,
    REPORT_ROOT,
    ROOT_CAUSES,
    IDENTITY_COLUMNS,
    load_context,
    load_json,
    read_review_csv,
    validate_review_fields,
    validate_run_id,
    save_review_csv,
    sha256_file,
    require,
)


CAUSE_MAPPING = {
    "bbox_extent_mismatch": "bbox_coverage_error",
    "ocr_missed_text": "ocr_missed_value",
    "wrong_field_association": "wrong_field_association",
    "ocr_recognition_error": "ocr_character_error",
    "annotation_ambiguity": "ambiguous_document",
    "extraction_rule_failure": "unknown",
    "normalization_error": "normalization_difference",
}


IMPROVEMENT_PRIORITIES = {
    "bbox_coverage_error": (
        "P1",
        "Refine value-token bounding boxes and exclude "
        "unrelated label or neighboring tokens.",
    ),
    "wrong_field_association": (
        "P1",
        "Improve spatial association, label matching "
        "and candidate ranking.",
    ),
    "normalization_difference": (
        "P1",
        "Align candidate transformations with the "
        "evaluation normalization contract.",
    ),
    "ocr_character_error": (
        "P2",
        "Investigate targeted OCR preprocessing and "
        "field-specific recognition constraints.",
    ),
    "ocr_missed_value": (
        "P2",
        "Investigate OCR preprocessing and recovery "
        "of missed value regions.",
    ),
    "ambiguous_document": (
        "P3",
        "Report annotation and document ambiguity "
        "without silently modifying ground truth.",
    ),
    "unknown": (
        "P2",
        "Investigate extraction diagnostics before "
        "assigning a more specific root cause.",
    ),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )
        file.write("\n")


def map_cause(value, optional=False):
    value = value.strip()

    if not value and optional:
        return ""

    mapped = CAUSE_MAPPING.get(value, value)

    require(
        mapped in ROOT_CAUSES,
        f"Unsupported root cause: {value}",
    )

    return mapped


def verify_identity(original, assisted):
    require(
        len(original) == len(assisted) == 24,
        "Expected exactly 24 review cases.",
    )

    original_map = {
        row["case_id"]: row
        for row in original
    }

    assisted_map = {
        row["case_id"]: row
        for row in assisted
    }

    require(
        len(original_map) == len(assisted_map) == 24,
        "Duplicate review case IDs.",
    )

    require(
        set(original_map) == set(assisted_map),
        "Review case coverage mismatch.",
    )

    for case_id, original_row in original_map.items():
        assisted_row = assisted_map[case_id]

        for column in IDENTITY_COLUMNS:
            require(
                original_row[column] == assisted_row[column],
                f"Identity mismatch: {case_id}/{column}",
            )

    return assisted_map


def prepare_reviews(context, assisted):
    assisted_map = verify_identity(
        context["rows"],
        assisted,
    )

    converted = []
    provenance = []

    for original in context["rows"]:
        case_id = original["case_id"]
        source = assisted_map[case_id]

        require(
            source["review_status"] == "reviewed",
            f"AI-assisted review incomplete: {case_id}",
        )

        primary = map_cause(source["root_cause"])

        secondary = map_cause(
            source["secondary_cause"],
            optional=True,
        )

        duplicate_secondary_removed = (
            bool(secondary) and secondary == primary
        )

        if duplicate_secondary_removed:
            secondary = ""

        row = dict(source)

        row["root_cause"] = primary
        row["secondary_cause"] = secondary
        row["review_status"] = "reviewed"

        row["evidence_notes"] = (
            "[AI-assisted review; not independently "
            "human-verified] "
            + source["evidence_notes"].strip()
        )

        require(
            bool(source["evidence_notes"].strip()),
            f"Missing evidence notes: {case_id}",
        )

        require(
            bool(row["proposed_improvement"].strip()),
            f"Missing improvement proposal: {case_id}",
        )

        validate_review_fields(row)

        provenance.append({
            "case_id": case_id,
            "document_id": row["document_id"],
            "field_name": row["field_name"],
            "review_origin": "ai_assisted",
            "independently_human_verified": False,
            "original_root_cause": source["root_cause"],
            "mapped_root_cause": primary,
            "original_secondary_cause": (
                source["secondary_cause"]
            ),
            "mapped_secondary_cause": secondary,
            "duplicate_secondary_removed": (
                duplicate_secondary_removed
            ),
            "root_cause_changed": (
                source["root_cause"] != primary
            ),
        })

        converted.append(row)

    return converted, provenance


def sorted_counts(values):
    return dict(
        sorted(
            Counter(values).items(),
            key=lambda item: (-item[1], item[0]),
        )
    )


def build_summary(
    run_id,
    rows,
    assisted,
    provenance,
    source_hashes,
):
    root_counts = sorted_counts(
        row["root_cause"] for row in rows
    )

    field_counts = sorted_counts(
        row["field_name"] for row in rows
    )

    category_counts = sorted_counts(
        row["observed_category"] for row in rows
    )

    ocr_counts = sorted_counts(
        row["ocr_value_available"] for row in rows
    )

    priorities = []

    for cause, count in root_counts.items():
        priority, recommendation = (
            IMPROVEMENT_PRIORITIES.get(
                cause,
                (
                    "P3",
                    "Investigate using development evidence.",
                ),
            )
        )

        priorities.append({
            "root_cause": cause,
            "sample_count": count,
            "sample_percentage": round(
                100 * count / len(rows), 2
            ),
            "priority": priority,
            "recommendation": recommendation,
        })

    priorities.sort(
        key=lambda item: (
            item["priority"],
            -item["sample_count"],
            item["root_cause"],
        )
    )

    per_field_causes = {}

    for field in field_counts:
        per_field_causes[field] = sorted_counts(
            row["root_cause"]
            for row in rows
            if row["field_name"] == field
        )

    return {
        "summary_version": "1.0",
        "run_id": run_id,
        "created_at_utc": utc_now(),
        "dataset_split": "development",
        "method": "baseline",
        "review_method": "ai_assisted",
        "review_cases_total": len(rows),
        "review_cases_completed": len(rows),
        "review_cases_pending": 0,
        "ai_assisted_cases": len(rows),
        "independently_human_verified_cases": 0,
        "unique_documents": len({
            row["document_id"] for row in rows
        }),
        "original_root_cause_counts": sorted_counts(
            row["root_cause"] for row in assisted
        ),
        "root_cause_counts": root_counts,
        "secondary_cause_counts": sorted_counts(
            row["secondary_cause"]
            for row in rows
            if row["secondary_cause"]
        ),
        "observed_category_counts": category_counts,
        "field_counts": field_counts,
        "ocr_value_availability_counts": ocr_counts,
        "per_field_root_causes": per_field_causes,
        "mapped_primary_causes": sum(
            item["root_cause_changed"]
            for item in provenance
        ),
        "improvement_priorities": priorities,
        "source_hashes": source_hashes,
        "test_documents_processed": False,
        "test_annotations_accessed": False,
        "ocr_rerun": False,
        "ground_truth_modified": False,
        "baseline_predictions_modified": False,
        "review_validation_passed": True,
        "limitations": [
            "The review covers 24 selected cases, "
            "not every development failure.",
            "The root causes are AI-assisted hypotheses.",
            "No independent human verification "
            "has been recorded.",
            "Broad extraction-rule failures are mapped "
            "to unknown rather than assigning an "
            "unsupported specific mechanism.",
            "Root-cause frequencies are not population "
            "estimates for the full dataset.",
            "Proposed improvements require development "
            "experiments before acceptance.",
        ],
    }


def write_markdown(path, summary):
    lines = [
        "# Baseline Failure Review Summary",
        "",
        "## Review scope",
        "",
        "- Dataset split: development",
        "- Extraction method: baseline",
        "- Review method: AI-assisted",
        (
            "- Selected cases: "
            f"{summary['review_cases_total']}"
        ),
        (
            "- Unique documents: "
            f"{summary['unique_documents']}"
        ),
        "- Independently human-verified cases: 0",
        "- Held-out test documents accessed: No",
        "",
        "## Root-cause distribution",
        "",
        "| Root cause | Cases | Sample percentage |",
        "|---|---:|---:|",
    ]

    total = summary["review_cases_total"]

    for cause, count in summary[
        "root_cause_counts"
    ].items():
        lines.append(
            f"| {cause} | {count} | "
            f"{100 * count / total:.2f}% |"
        )

    lines.extend([
        "",
        "## OCR value availability",
        "",
        "| Availability | Cases |",
        "|---|---:|",
    ])

    for value, count in summary[
        "ocr_value_availability_counts"
    ].items():
        lines.append(f"| {value} | {count} |")

    lines.extend([
        "",
        "## Proposed improvement priorities",
        "",
        "| Priority | Root cause | Cases | Recommendation |",
        "|---|---|---:|---|",
    ])

    for item in summary["improvement_priorities"]:
        lines.append(
            f"| {item['priority']} | "
            f"{item['root_cause']} | "
            f"{item['sample_count']} | "
            f"{item['recommendation']} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
    ])

    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Integrity",
        "",
        "- Original baseline predictions preserved.",
        "- Original ground truth preserved.",
        "- Original AI-assisted review preserved.",
        "- Original pending review backup preserved.",
        "- No OCR rerun performed.",
        "- No test-set evaluation performed.",
        "",
    ])

    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))


def finalize(run_id, apply=False):
    validate_run_id(run_id)

    report_dir = REPORT_ROOT / run_id

    assisted_path = (
        report_dir / "ai_assisted_review.csv"
    )

    backup_path = (
        report_dir / "manual_review_backup.csv"
    )

    summary_path = (
        report_dir / "review_summary.json"
    )

    provenance_path = (
        report_dir / "review_provenance.json"
    )

    markdown_path = (
        report_dir / "review_summary.md"
    )

    context = load_context(run_id)

    assisted = read_review_csv(assisted_path)
    backup = read_review_csv(backup_path)

    verify_identity(backup, assisted)

    require(
        context["rows"] == backup,
        "Current manual review differs from its backup. "
        "Refusing to overwrite existing review work.",
    )

    split_path = ROOT / "artifacts" / "dataset_split.json"
    split = load_json(split_path)

    development = set(split["development"])
    test = set(split["test"])

    for row in assisted:
        require(
            row["document_id"] in development
            and row["document_id"] not in test,
            "Non-development review case detected.",
        )

    rows, provenance = prepare_reviews(
        context,
        assisted,
    )

    baseline_path = (
        ROOT
        / "artifacts"
        / "predictions"
        / "baseline"
        / "development"
        / "baseline_dev_v1"
        / "predictions.json"
    )

    evaluation_path = (
        ROOT
        / "reports"
        / "evaluation"
        / "development"
        / "baseline"
        / "baseline_eval_v1"
        / "summary.json"
    )

    field_config_path = (
        ROOT / "schemas" / "field_config.json"
    )

    expected_field_hash = (
        "3df82ae63c0a85697bd962898953b0475"
        "b33a5e38f2df24489e82afded972a37"
    )

    require(
        sha256_file(field_config_path)
        == expected_field_hash,
        "Frozen field configuration checksum mismatch.",
    )

    evaluation = load_json(evaluation_path)

    require(
        evaluation["evaluation_passed"] is True,
        "Source baseline evaluation did not pass.",
    )

    require(
        evaluation["test_annotations_accessed"] is False,
        "Source evaluation accessed test annotations.",
    )

    require(
        sha256_file(baseline_path)
        == evaluation["prediction_sha256"],
        "Baseline predictions checksum mismatch.",
    )

    protected_paths = set(context["source_hashes"])

    protected_paths.update([
        assisted_path,
        backup_path,
        baseline_path,
        evaluation_path,
        field_config_path,
    ])

    protected_hashes = {
        path: sha256_file(path)
        for path in protected_paths
    }

    source_hashes = {
        path.relative_to(ROOT).as_posix(): digest
        for path, digest in protected_hashes.items()
    }

    summary = build_summary(
        run_id,
        rows,
        assisted,
        provenance,
        source_hashes,
    )

    print("\nBASELINE FAILURE FINALIZATION")
    print("=" * 70)
    print("Run ID:", run_id)
    print("Dataset split: development")
    print("Review method: AI-assisted")
    print("Cases validated:", len(rows))
    print("Unique documents:", summary["unique_documents"])
    print("Independent human reviews: 0")
    print(
        "Mapped primary causes:",
        summary["mapped_primary_causes"],
    )

    print("\nROOT CAUSE DISTRIBUTION")

    for cause, count in summary[
        "root_cause_counts"
    ].items():
        print(f"{cause}: {count}")

    print("\nOCR VALUE AVAILABILITY")

    for value, count in summary[
        "ocr_value_availability_counts"
    ].items():
        print(f"{value}: {count}")

    print("\nAll review records compatible: True")
    print("Test documents processed: False")
    print("OCR rerun: False")

    if not apply:
        print("Dry run passed: True")
        print("Files modified: False")
        print("Use --apply to finalize the review.")
        return

    for path in (
        summary_path,
        provenance_path,
        markdown_path,
    ):
        require(
            not path.exists(),
            f"Finalization output already exists: {path}",
        )

    # Reuse the reviewer's existing atomic CSV writer.
    save_review_csv(context, rows)

    # Reopen and validate the integrated CSV.
    final_context = load_context(run_id)

    require(
        final_context["rows"] == rows,
        "Saved review records differ from prepared records.",
    )

    require(
        all(
            row["review_status"] == "reviewed"
            for row in final_context["rows"]
        ),
        "Pending review records remain.",
    )

    for path, expected in protected_hashes.items():
        require(
            sha256_file(path) == expected,
            f"Protected source changed: {path}",
        )

    write_json(
        provenance_path,
        {
            "run_id": run_id,
            "review_origin": "ai_assisted",
            "independently_human_verified": False,
            "source_csv_sha256": sha256_file(
                assisted_path
            ),
            "case_provenance": provenance,
        },
    )

    summary["review_csv_sha256"] = sha256_file(
        final_context["csv_path"]
    )

    summary["review_provenance_sha256"] = sha256_file(
        provenance_path
    )

    summary["source_files_unchanged"] = True
    summary["finalization_passed"] = True

    write_markdown(markdown_path, summary)

    summary["markdown_sha256"] = sha256_file(
        markdown_path
    )

    write_json(summary_path, summary)

    print("\nFINALIZATION SUMMARY")
    print("=" * 70)
    print("Completed reviews:", len(rows))
    print("Pending reviews: 0")
    print("Original AI-assisted CSV unchanged: True")
    print("Original review backup unchanged: True")
    print("Protected source files unchanged: True")
    print("Finalization passed: True")
    print("Summary:", summary_path.relative_to(ROOT))
    print(
        "Provenance:",
        provenance_path.relative_to(ROOT),
    )
    print(
        "Markdown report:",
        markdown_path.relative_to(ROOT),
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate, integrate and summarize "
            "AI-assisted baseline failure reviews."
        )
    )

    parser.add_argument(
        "--run-id",
        default="baseline_failures_v1",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Save validated reviews and final reports.",
    )

    args = parser.parse_args()

    try:
        finalize(
            args.run_id,
            apply=args.apply,
        )
        return 0

    except Exception as error:
        print(
            f"FINALIZATION FAILED: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
