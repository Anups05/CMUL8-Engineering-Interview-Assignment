
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "schemas" / "field_config.json"
ANALYSIS_PATH = ROOT / "reports" / "development_annotation_analysis.json"
REVIEW_PATH = ROOT / "reports" / "manual_alignment_review.json"
AUDIT_PATH = ROOT / "reports" / "annotation_quality_audit.json"
CONFIRMED_PATH = ROOT / "reports" / "confirmed_annotation_issues.json"
SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
SPLIT_REPORT_PATH = ROOT / "reports" / "split_validation.json"
OUTPUT_PATH = ROOT / "reports" / "field_selection.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = load_json(CONFIG_PATH)
    analysis = load_json(ANALYSIS_PATH)
    review = load_json(REVIEW_PATH)
    audit = load_json(AUDIT_PATH)
    confirmed = load_json(CONFIRMED_PATH)
    split = load_json(SPLIT_PATH)
    split_report = load_json(SPLIT_REPORT_PATH)

    split_checksum = sha256(SPLIT_PATH)

    if split_checksum != split_report["split_sha256"]:
        raise RuntimeError("Frozen split checksum mismatch.")

    if analysis["split_sha256"] != split_checksum:
        raise RuntimeError("Analysis split checksum mismatch.")

    if audit["split_sha256"] != split_checksum:
        raise RuntimeError("Audit split checksum mismatch.")

    development = set(split["development"])
    test = set(split["test"])

    if len(development) != 200 or len(test) != 150:
        raise RuntimeError("Invalid split counts.")

    if development & test:
        raise RuntimeError("Development and test overlap.")

    for name, report in [
        ("analysis", analysis),
        ("manual review", review),
        ("audit", audit),
        ("confirmed issues", confirmed),
        ("field config", config),
    ]:
        if report.get("test_annotations_accessed") is not False:
            raise RuntimeError(
                f"Test access not ruled out in {name}."
            )

    if analysis.get("analysis_successful") is not True:
        raise RuntimeError("Annotation analysis unsuccessful.")

    if analysis.get("documents_analyzed") != 200:
        raise RuntimeError("Incomplete annotation analysis.")

    if audit.get("audit_successful") is not True:
        raise RuntimeError("Annotation audit unsuccessful.")

    if review.get("sample_alignment_verified") is not True:
        raise RuntimeError("Sample alignment not verified.")

    if review.get("all_dimension_mismatches_verified") is not True:
        raise RuntimeError("Dimension mismatches not verified.")

    reviewed_ids = [
        item["document_id"]
        for item in review["reviewed_documents"]
    ]

    if len(reviewed_ids) != len(set(reviewed_ids)):
        raise RuntimeError("Duplicate manual review IDs.")

    if len(reviewed_ids) != review["unique_documents_visually_reviewed"]:
        raise RuntimeError("Manual review count mismatch.")

    if not set(reviewed_ids).issubset(development):
        raise RuntimeError("Non-development review document.")

    if any(
        item["coordinate_alignment"] != "pass"
        for item in review["reviewed_documents"]
    ):
        raise RuntimeError("Unresolved sample alignment issue.")

    mismatch_ids = {
        item["document_id"]
        for item in review["dimension_mismatch_reviews"]
        if item["coordinate_alignment"] == "pass"
    }

    expected_mismatch_ids = {
        item["document_id"]
        for item in analysis["dimension_mismatches"]
    }

    if mismatch_ids != expected_mismatch_ids:
        raise RuntimeError("Dimension review coverage mismatch.")

    for issue in confirmed["issues"]:
        if issue["document_id"] not in development:
            raise RuntimeError("Non-development confirmed issue.")

    selected = config["selected_fields"]
    excluded = config["excluded_fields"]

    if len(selected) < config["minimum_required_fields"]:
        raise RuntimeError("Insufficient selected fields.")

    if len(selected) != len(set(selected)):
        raise RuntimeError("Duplicate selected fields.")

    if set(selected) & set(excluded):
        raise RuntimeError("Selected and excluded fields overlap.")

    if len(selected) != config["selected_field_count"]:
        raise RuntimeError("Selected field count mismatch.")

    statistics = {
        item["field_name"]: item
        for item in analysis["field_statistics"]
    }

    if set(selected + excluded) != set(statistics):
        raise RuntimeError("Field configuration coverage mismatch.")

    if selected != analysis["recommended_fields"]:
        raise RuntimeError("Selection differs from development recommendation.")

    if analysis.get("unknown_label_counts"):
        raise RuntimeError("Unknown labels remain unresolved.")

    selected_statistics = []

    for field in selected:
        stat = statistics[field]
        configured = config["fields"][field]

        if (
            configured["development_documents"]
            != stat["documents_with_valid_field"]
        ):
            raise RuntimeError(f"Coverage mismatch for {field}.")

        selected_statistics.append({
            "field_name": field,
            "annotation_count": stat["annotation_count"],
            "documents_with_valid_field": stat[
                "documents_with_valid_field"
            ],
            "valid_coverage_percentage": stat[
                "valid_coverage_percentage"
            ],
        })

    selected_annotations = sum(
        item["annotation_count"]
        for item in selected_statistics
    )

    total_annotations = analysis["total_annotations"]

    report = {
        "selection_version": "1.0",
        "selection_status": "finalized",
        "dataset_split": "development",
        "split_sha256": split_checksum,
        "field_config_sha256": sha256(CONFIG_PATH),
        "development_documents": 200,
        "test_documents": 150,
        "selected_fields": selected,
        "selected_field_count": len(selected),
        "excluded_fields": excluded,
        "selected_field_statistics": selected_statistics,
        "selected_annotation_count": selected_annotations,
        "total_original_annotations": total_annotations,
        "selected_annotation_percentage": round(
            selected_annotations / total_annotations * 100,
            4,
        ),
        "sample_alignment_verified": True,
        "full_dataset_alignment_verified": False,
        "all_dimension_mismatches_verified": True,
        "confirmed_annotation_issue_count": len(
            confirmed["issues"]
        ),
        "original_annotations_modified": False,
        "test_annotations_accessed": False,
        "minimum_field_requirement_met": True,
        "selection_successful": True,
    }

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nFINAL FIELD SELECTION")
    print("=" * 75)

    for index, item in enumerate(selected_statistics, start=1):
        print(
            f"{index}. {item['field_name']:<20} "
            f"{item['documents_with_valid_field']:>3}/200 "
            f"({item['valid_coverage_percentage']:.2f}%)"
        )

    print(f"\nSelected fields: {len(selected)}")
    print(f"Selected annotations: {selected_annotations}")
    print(f"Total annotations: {total_annotations}")
    print(
        "Annotation coverage: "
        f"{report['selected_annotation_percentage']:.2f}%"
    )
    print("Frozen split checksum verified: True")
    print("Sample alignment verified: True")
    print("All dimension mismatches verified: True")
    print("Test annotations accessed: False")
    print("Field selection finalized: True")
    print(f"Report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
