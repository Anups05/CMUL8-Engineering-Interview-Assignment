
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

SPLIT_PATH = ROOT / "artifacts" / "dataset_split.json"
SPLIT_REPORT_PATH = ROOT / "reports" / "split_validation.json"
ANALYSIS_PATH = ROOT / "reports" / "development_annotation_analysis.json"
ANNOTATION_DIR = ROOT / "data" / "annotations"
OUTPUT_PATH = ROOT / "reports" / "annotation_quality_audit.json"

EXPECTED_DEV_COUNT = 200
EXPECTED_TEST_COUNT = 150

FIELD_ALIASES = {
    "invoice_date": "invoice_date",
    "invoice_number": "invoice_number",
    "total_amount": "total_amount",
    "amount_due": "amount_due",
    "purchase_order": "purchase_order",
    "due_date": "due_date",
    "total_tax_amount": "total_tax",
    "total_tax": "total_tax",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_split():
    split = load_json(SPLIT_PATH)
    validation = load_json(SPLIT_REPORT_PATH)

    development = split["development"]
    test = split["test"]

    actual_checksum = sha256(SPLIT_PATH)

    if actual_checksum != validation["split_sha256"]:
        raise RuntimeError("Frozen split checksum mismatch.")

    if len(development) != EXPECTED_DEV_COUNT:
        raise RuntimeError("Unexpected development document count.")

    if len(test) != EXPECTED_TEST_COUNT:
        raise RuntimeError("Unexpected test document count.")

    if len(set(development)) != EXPECTED_DEV_COUNT:
        raise RuntimeError("Duplicate development IDs.")

    if len(set(test)) != EXPECTED_TEST_COUNT:
        raise RuntimeError("Duplicate test IDs.")

    if set(development) & set(test):
        raise RuntimeError("Development and test overlap.")

    for document_id in development + test:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
            raise RuntimeError(f"Unsafe document ID: {document_id}")

    return development, set(test), actual_checksum


def normalize_label(label):
    normalized = str(label or "").strip().lower()
    return FIELD_ALIASES.get(normalized)


def normalize_key(key):
    key = str(key or "").upper().strip()
    key = re.sub(r"[^A-Z0-9#]+", " ", key)
    return re.sub(r"\s+", " ", key).strip()


def looks_like_date(value):
    value = str(value or "").strip().upper()

    patterns = [
        r"\d{1,4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,4}",
        r"\d{1,2}\s+[A-Z]{3,9}\s+\d{2,4}",
        r"[A-Z]{3,9}\s+\d{1,2},?\s+\d{2,4}",
        r"\d{1,2}\s*[-/]?\s*[A-Z]{3,9}\s*[-/]?\s*\d{2,4}",
        r"[A-Z]{3,9}\s*\d{1,2}\s*[-/]?\s*\d{2,4}",
        r"\d{6}",
        r"\d{8}",
    ]

    return any(re.fullmatch(pattern, value) for pattern in patterns)


def explicit_key_field(key):
    normalized = normalize_key(key)

    if re.search(
        r"\b(?:DUE DATE|PAYMENT DUE DATE|DATE DUE)\b",
        normalized,
    ):
        return "due_date"

    if re.search(
        r"\b(?:INVOICE DATE|DATE OF INVOICE|DATE OF INV|INV DATE)\b",
        normalized,
    ):
        return "invoice_date"

    if normalized == "DATE":
        return "invoice_date"

    if re.search(
        r"\b(?:INVOICE|INV)\s*(?:NUMBER|NO\b|NUM\b|#)",
        normalized,
    ):
        return "invoice_number"

    return None


def inspect_document(document_id, annotation):
    issues = []
    label_counts = Counter()

    fields = annotation.get("Fields")

    if not isinstance(fields, list):
        raise ValueError("Fields must be a list.")

    for index, field in enumerate(fields, start=1):
        if not isinstance(field, dict):
            raise ValueError(f"Invalid field object at index {index}")

        value_object = field.get("value") or {}
        key_object = field.get("key") or {}

        if not isinstance(value_object, dict):
            raise ValueError(f"Invalid value object at index {index}")

        if not isinstance(key_object, dict):
            raise ValueError(f"Invalid key object at index {index}")

        raw_label = value_object.get("label")
        label = normalize_label(raw_label)

        value = str(value_object.get("tag") or "").strip()
        key = str(key_object.get("tag") or "").strip()

        record = {
            "document_id": document_id,
            "page_number": 1,
            "annotation_index": index,
            "key_text": key,
            "original_label": raw_label,
            "canonical_label": label,
            "original_value": value,
            "original_bbox": value_object.get("bbox"),
            "review_status": "pending",
        }

        if label is None:
            issues.append({
                **record,
                "issue_type": "unknown_label",
                "severity": "warning",
            })
            continue

        label_counts[label] += 1

        expected_label = explicit_key_field(key)

        if expected_label and expected_label != label:
            issues.append({
                **record,
                "issue_type": "explicit_key_label_conflict",
                "severity": "high",
                "suggested_label": expected_label,
            })

        if (
            label in {"invoice_date", "due_date"}
            and value
            and not looks_like_date(value)
        ):
            issues.append({
                **record,
                "issue_type": "unusual_date_format",
                "severity": "warning",
                "suggested_label": None,
            })

    for label, count in label_counts.items():
        if count > 1:
            issues.append({
                "document_id": document_id,
                "page_number": 1,
                "issue_type": "repeated_field",
                "canonical_label": label,
                "occurrence_count": count,
                "severity": "warning",
                "review_status": "pending",
            })

    return issues


def main():
    development, test_ids, split_checksum = load_verified_split()

    analysis = load_json(ANALYSIS_PATH)

    if analysis.get("split_sha256") != split_checksum:
        raise RuntimeError("Annotation analysis uses a different split.")

    if analysis.get("test_annotations_accessed") is not False:
        raise RuntimeError("Development-only analysis required.")

    if analysis.get("documents_analyzed") != EXPECTED_DEV_COUNT:
        raise RuntimeError("Incomplete development annotation analysis.")

    if analysis.get("analysis_successful") is not True:
        raise RuntimeError("Previous annotation analysis failed.")

    issues = []
    errors = []
    analyzed = 0

    for document_id in tqdm(
        development,
        desc="Auditing development annotations",
    ):
        if document_id in test_ids:
            raise RuntimeError("Attempted test annotation access.")

        path = ANNOTATION_DIR / f"{document_id}.json"

        try:
            annotation = load_json(path)

            issues.extend(
                inspect_document(document_id, annotation)
            )

            analyzed += 1

        except Exception as error:
            errors.append({
                "document_id": document_id,
                "error": str(error),
            })

    issue_counts = Counter(
        issue["issue_type"] for issue in issues
    )

    high_priority_issues = [
        issue for issue in issues
        if issue["severity"] == "high"
    ]

    report = {
        "audit_version": "1.0",
        "dataset_split": "development",
        "split_sha256": split_checksum,
        "expected_documents": EXPECTED_DEV_COUNT,
        "documents_analyzed": analyzed,
        "test_annotations_accessed": False,
        "original_annotations_modified": False,
        "issue_count": len(issues),
        "documents_with_suspicious_annotations": len({
            issue["document_id"] for issue in issues
        }),
        "issue_counts": dict(issue_counts),
        "high_priority_issue_count": len(high_priority_issues),
        "high_priority_issues": high_priority_issues,
        "issues": issues,
        "previous_structural_findings": {
            "invalid_bbox_count": analysis.get(
                "invalid_bbox_count"
            ),
            "dimension_mismatch_count": analysis.get(
                "dimension_mismatch_count"
            ),
            "repeated_field_count": analysis.get(
                "repeated_field_count"
            ),
            "invalid_bboxes": analysis.get(
                "invalid_bboxes", []
            ),
            "dimension_mismatches": analysis.get(
                "dimension_mismatches", []
            ),
        },
        "errors": errors,
        "audit_successful": (
            analyzed == EXPECTED_DEV_COUNT and not errors
        ),
        "limitations": [
            "Heuristic flags are not confirmed annotation errors.",
            "Unusual date formats may be legitimate.",
            "Repeated fields may represent valid multiple occurrences.",
            "Structural findings are inherited from the previous analysis.",
            "Original annotations are preserved unchanged.",
        ],
    }

    save_json(OUTPUT_PATH, report)

    print("\nANNOTATION QUALITY AUDIT")
    print("=" * 75)
    print(f"Documents analyzed: {analyzed}")
    print(f"Suspicious annotation flags: {len(issues)}")
    print(f"High priority flags: {len(high_priority_issues)}")
    print(f"Parsing errors: {len(errors)}")
    print("Test annotations accessed: False")
    print("Original annotations modified: False")

    print("\nISSUE COUNTS")
    print("-" * 75)

    for issue_type, count in issue_counts.most_common():
        print(f"{issue_type:<40} {count}")

    print("\nHIGH PRIORITY ISSUES")
    print("-" * 75)

    for issue in high_priority_issues:
        print(
            f"{issue['document_id']} | "
            f"{issue['key_text']} | "
            f"{issue['original_label']} | "
            f"{issue['original_value']} | "
            f"Suggested: {issue['suggested_label']}"
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")
    print(f"Audit successful: {report['audit_successful']}")

    if not report["audit_successful"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
