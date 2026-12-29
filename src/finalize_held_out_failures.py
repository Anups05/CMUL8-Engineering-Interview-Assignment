
"""Finalize retrospective held-out failure analysis.

Preserves original analysis and evidence artifacts.
Qualitative findings are AI-assisted diagnostic assessments,
not independently verified human annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from held_out_evaluation_guard import HeldOutEvaluationGuard
from compare_held_out import load_verified_inputs


ROOT = Path(__file__).resolve().parents[1]

REPORT_ROOT = ROOT / "reports/failure_analysis"
EVIDENCE_ROOT = ROOT / "evidence/held_out_failures"

VERSION = "1.0"

EXPECTED_CASE_COUNT = 12

EXPECTED_ROOT_CAUSES = {
    "wrong_field_association": 5,
    "ocr_recognition_failure": 2,
    "candidate_generation_failure": 1,
    "normalization_failure": 1,
    "bbox_extent_mismatch": 1,
    "extraction_rule_failure": 1,
    "candidate_selection_failure": 1,
}

IDENTITY_FIELDS = (
    "case_id",
    "document_id",
    "field_name",
    "error_type",
    "observed_category",
)

REVIEW_FIELDS = (
    "review_status",
    "root_cause",
    "secondary_cause",
    "ocr_value_available",
    "evidence_notes",
    "proposed_improvement",
)

LIMITATIONS = [
    "The 12 cases form a purposive diagnostic sample, "
    "not a statistically representative sample.",

    "Root-cause assignments are AI-assisted visual "
    "and diagnostic assessments.",

    "Independent human verification was not performed.",

    "One primary cause is assigned per case, although "
    "multiple contributing causes may exist.",

    "OCR availability refers to the supplied regional "
    "evidence rather than exhaustive full-page matching.",

    "False positives and false negatives are matching "
    "outcomes and may describe the same underlying mistake.",

    "Potential annotation ambiguity is documented "
    "without changing the reference annotations.",

    "All proposed improvements are future work and "
    "require evaluation on fresh independent data.",
]


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def validate_run_id(run_id):

    require(
        re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            run_id,
        ) is not None,
        f"Invalid run ID: {run_id}",
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        return reader.fieldnames, list(reader)


def save_json(path, payload):

    with path.open("x", encoding="utf-8") as handle:

        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        handle.write("\n")


def save_csv(path, rows):

    require(bool(rows), "Cannot write empty CSV.")

    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Input integrity
# ============================================================


def resolve_protected_path(root, relative_path):

    relative = Path(relative_path)

    require(
        not relative.is_absolute(),
        "Absolute artifact path is not permitted.",
    )

    resolved = (root / relative).resolve()

    require(
        resolved.is_relative_to(root.resolve()),
        f"Artifact path escapes root: {relative_path}",
    )

    require(
        resolved.is_file(),
        f"Missing protected artifact: {resolved}",
    )

    return resolved


def protect_file(path, protected):

    path = path.resolve()

    require(
        path.is_file(),
        f"Missing input: {path}",
    )

    fingerprint = sha256_file(path)

    if path in protected:

        require(
            protected[path] == fingerprint,
            f"Conflicting input fingerprint: {path}",
        )

    protected[path] = fingerprint

    return fingerprint


def verify_fingerprints(
    root,
    fingerprints,
    protected,
):

    require(
        isinstance(fingerprints, dict)
        and bool(fingerprints),
        "Missing fingerprint inventory.",
    )

    for relative_path, expected in fingerprints.items():

        path = resolve_protected_path(
            root,
            relative_path,
        )

        actual = protect_file(path, protected)

        require(
            actual == expected,
            f"Fingerprint mismatch: {path}",
        )


def verify_protected_inputs(protected):

    for path, expected in protected.items():

        require(
            sha256_file(path) == expected,
            f"Protected input changed: {path}",
        )


# ============================================================
# Load and validate analysis
# ============================================================


def load_analysis(analysis_root, protected):

    path = analysis_root / "summary.json"

    protect_file(path, protected)

    summary = load_json(path)

    require(
        summary["analysis_completed"] is True,
        "Quantitative analysis is incomplete.",
    )

    require(
        summary["dataset_split"] == "test",
        "Unexpected analysis split.",
    )

    require(
        summary["document_count"] == 150,
        "Unexpected document count.",
    )

    require(
        summary["document_field_group_count"] == 750,
        "Unexpected document-field group count.",
    )

    require(
        summary["ground_truth_count"] == 494,
        "Unexpected ground-truth count.",
    )

    require(
        summary["baseline_joint_error_count"] == 530,
        "Unexpected baseline joint error count.",
    )

    require(
        summary["improved_joint_error_count"] == 514,
        "Unexpected improved joint error count.",
    )

    require(
        summary["selected_case_count"] == 12,
        "Unexpected selected case count.",
    )

    require(
        summary["prediction_tuning_performed"] is False,
        "Prediction tuning detected.",
    )

    require(
        len(summary["output_sha256"]) == 8,
        "Unexpected analysis fingerprint count.",
    )

    verify_fingerprints(
        analysis_root,
        summary["output_sha256"],
        protected,
    )

    verify_fingerprints(
        ROOT,
        summary["input_sha256"],
        protected,
    )

    cases = load_json(
        analysis_root / "selected_failure_cases.json"
    )

    require(
        len(cases) == EXPECTED_CASE_COUNT,
        "Selected case count mismatch.",
    )

    return summary, cases


# ============================================================
# Load and validate evidence
# ============================================================


def load_evidence(
    evidence_root,
    analysis_run_id,
    protected,
):

    path = evidence_root / "summary.json"

    protect_file(path, protected)

    summary = load_json(path)

    require(
        summary["evidence_generation_completed"] is True,
        "Evidence generation is incomplete.",
    )

    require(
        summary["analysis_run_id"] == analysis_run_id,
        "Evidence analysis run mismatch.",
    )

    require(
        summary["dataset_split"] == "test",
        "Unexpected evidence split.",
    )

    for key in (
        "case_count",
        "unique_document_count",
        "image_count",
        "context_count",
        "review_count",
    ):

        require(
            summary[key] == EXPECTED_CASE_COUNT,
            f"Unexpected evidence count: {key}",
        )

    require(
        len(summary["output_sha256"]) == 37,
        "Unexpected evidence fingerprint count.",
    )

    require(
        summary["ocr_rerun"] is False,
        "Unexpected OCR rerun.",
    )

    require(
        summary["prediction_tuning_performed"] is False,
        "Prediction tuning detected.",
    )

    verify_fingerprints(
        evidence_root,
        summary["output_sha256"],
        protected,
    )

    verify_fingerprints(
        ROOT,
        summary["input_sha256"],
        protected,
    )

    return summary


# ============================================================
# Completed review validation
# ============================================================


def index_cases(records, name):

    indexed = {
        record["case_id"]: record
        for record in records
    }

    require(
        len(records)
        == len(indexed)
        == EXPECTED_CASE_COUNT,
        f"Duplicate or missing cases: {name}",
    )

    require(
        set(indexed) == {
            f"HOF-{index:03d}"
            for index in range(1, 13)
        },
        f"Unexpected case identities: {name}",
    )

    return indexed


def validate_reviews(
    analysis_root,
    evidence_root,
    cases,
    evidence_summary,
    protected,
):

    template_path = (
        analysis_root / "manual_review.csv"
    )

    completed_path = (
        analysis_root / "manual_review_completed.csv"
    )

    protect_file(template_path, protected)
    protect_file(completed_path, protected)

    template_columns, template_rows = load_csv(
        template_path
    )

    completed_columns, completed_rows = load_csv(
        completed_path
    )

    require(
        template_columns == completed_columns,
        "Review CSV schema changed.",
    )

    require(
        set(IDENTITY_FIELDS + REVIEW_FIELDS)
        <= set(completed_columns),
        "Required review columns are missing.",
    )

    selected = index_cases(cases, "selected cases")

    templates = index_cases(
        template_rows,
        "review template",
    )

    reviews = index_cases(
        completed_rows,
        "completed reviews",
    )

    evidence = index_cases(
        evidence_summary["cases"],
        "evidence records",
    )

    for case_id in sorted(selected):

        case = selected[case_id]
        template = templates[case_id]
        review = reviews[case_id]
        record = evidence[case_id]

        require(
            template["review_status"] == "pending",
            "Original review template was modified.",
        )

        require(
            review["review_status"] == "reviewed",
            f"Incomplete review: {case_id}",
        )

        for key in IDENTITY_FIELDS:

            require(
                case[key]
                == template[key]
                == review[key]
                == record[key],
                f"Case identity mismatch: {case_id}/{key}",
            )

        for key in REVIEW_FIELDS:

            require(
                isinstance(review[key], str)
                and bool(review[key].strip()),
                f"Missing review value: {case_id}/{key}",
            )

        require(
            review["ocr_value_available"]
            in ("yes", "no", "not_applicable"),
            f"Invalid OCR availability: {case_id}",
        )

        require(
            review["root_cause"] in EXPECTED_ROOT_CAUSES,
            f"Unknown root cause: {case_id}",
        )

        context_path = resolve_protected_path(
            evidence_root,
            record["context"],
        )

        protect_file(context_path, protected)

        context = load_json(context_path)

        require(
            context["case"] == case,
            f"Evidence context mismatch: {case_id}",
        )

        require(
            context["prediction_tuning_performed"] is False,
            f"Prediction tuning detected: {case_id}",
        )

    counts = Counter(
        row["root_cause"]
        for row in completed_rows
    )

    require(
        dict(counts) == EXPECTED_ROOT_CAUSES,
        "Root-cause distribution mismatch.",
    )

    return sorted(
        completed_rows,
        key=lambda row: row["case_id"],
    )


# ============================================================
# Final statistics
# ============================================================


def distribution_rows(reviews, key):

    counts = Counter(
        row[key]
        for row in reviews
    )

    return [
        {
            key: category,
            "count": count,
            "percentage": round(
                count / len(reviews) * 100,
                6,
            ),
        }
        for category, count in sorted(
            counts.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        )
    ]


def build_field_cause_rows(reviews):

    counts = Counter(
        (
            row["field_name"],
            row["root_cause"],
        )
        for row in reviews
    )

    return [
        {
            "field_name": field,
            "root_cause": cause,
            "count": count,
        }
        for (field, cause), count
        in sorted(counts.items())
    ]


def build_recommendations():

    return [
        {
            "priority": 1,
            "area": "Semantic field association",
            "supporting_cases": [
                "HOF-001",
                "HOF-004",
                "HOF-007",
                "HOF-009",
                "HOF-010",
            ],
            "recommendation": (
                "Introduce negative label patterns, "
                "semantic boundaries and context-aware "
                "field association."
            ),
            "status": "future_work",
        },
        {
            "priority": 2,
            "area": "OCR recovery and source selection",
            "supporting_cases": [
                "HOF-002",
                "HOF-005",
                "HOF-008",
            ],
            "recommendation": (
                "Investigate targeted OCR recovery, "
                "handwritten identifier handling and "
                "conditional alternate-source fallback."
            ),
            "status": "future_work",
        },
        {
            "priority": 3,
            "area": "Candidate completeness and selection",
            "supporting_cases": [
                "HOF-011",
                "HOF-012",
            ],
            "recommendation": (
                "Reconstruct fragmented tokens and "
                "prefer complete values over "
                "overlapping fragments."
            ),
            "status": "future_work",
        },
        {
            "priority": 4,
            "area": "Identifier normalization",
            "supporting_cases": ["HOF-003"],
            "recommendation": (
                "Handle extraneous terminal punctuation "
                "without removing meaningful characters."
            ),
            "status": "future_work",
        },
        {
            "priority": 5,
            "area": "Bounding-box localization",
            "supporting_cases": ["HOF-006"],
            "recommendation": (
                "Investigate adaptive refinement and "
                "annotation extent conventions."
            ),
            "status": "future_work",
        },
    ]


# ============================================================
# Final Markdown report
# ============================================================


def markdown_cell(value):

    return (
        str(value)
        .replace("|", r"\|")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def build_markdown(summary, reviews):

    lines = [
        "# Final Held-out Failure Analysis",
        "",
        "## Executive summary",
        "",
        "The frozen extraction pipeline was evaluated "
        "on 150 held-out invoices containing 494 "
        "reference field occurrences.",
        "",
        "The improved pipeline increases joint true "
        "positives from 150 to 225 and reduces false "
        "negatives from 344 to 269. False positives "
        "increase from 186 to 245.",
        "",
        "Total joint error occurrences decrease "
        "from 530 to 514.",
        "",
        "## Quantitative findings",
        "",
        "| Metric | Baseline | Improved | Change |",
        "|---|---:|---:|---:|",
        "| Joint TP | 150 | 225 | +75 |",
        "| Joint FP | 186 | 245 | +59 |",
        "| Joint FN | 344 | 269 | -75 |",
        "| Joint error occurrences | 530 | 514 | -16 |",
        "",
        "### Document-level joint F1",
        "",
    ]

    for direction, count in sorted(
        summary["document_directions"].items()
    ):

        lines.append(
            f"- {direction}: {count}"
        )

    lines.extend([
        "",
        "### Observable improved failure categories",
        "",
        "| Error type | Category | Count |",
        "|---|---|---:|",
    ])

    for row in summary["failure_category_counts"]:

        lines.append(
            f"| {row['error_type']} "
            f"| {row['observed_category']} "
            f"| {row['count']} |"
        )

    lines.extend([
        "",
        "## Qualitative review methodology",
        "",
        "Twelve distinct invoices were selected "
        "deterministically to investigate regressions "
        "and persistent failures.",
        "",
        "The review uses invoice images, finalized "
        "matching results, cached OCR tokens and "
        "extraction diagnostics.",
        "",
        "The assessments are AI-assisted and were "
        "not independently human-verified.",
        "",
        "## Primary root-cause distribution",
        "",
        "| Root cause | Cases | Percentage |",
        "|---|---:|---:|",
    ])

    for row in summary["root_cause_distribution"]:

        lines.append(
            f"| {row['root_cause']} "
            f"| {row['count']} "
            f"| {row['percentage']:.2f}% |"
        )

    lines.extend([
        "",
        "## Case-level findings",
        "",
    ])

    for review in reviews:

        lines.extend([
            f"### {review['case_id']} — "
            f"{review['field_name']}",
            "",
            f"- Document: {review['document_id']}",
            f"- Error type: {review['error_type']}",
            f"- Observed category: "
            f"{review['observed_category']}",
            f"- Primary cause: {review['root_cause']}",
            f"- Secondary cause: "
            f"{review['secondary_cause']}",
            f"- OCR availability: "
            f"{review['ocr_value_available']}",
            "",
            f"**Evidence:** {review['evidence_notes']}",
            "",
            f"**Future improvement:** "
            f"{review['proposed_improvement']}",
            "",
        ])

    lines.extend([
        "## Prioritized future work",
        "",
        "| Priority | Area | Supporting cases | Recommendation |",
        "|---:|---|---|---|",
    ])

    for item in summary["recommendations"]:

        lines.append(
            f"| {item['priority']} "
            f"| {markdown_cell(item['area'])} "
            f"| {', '.join(item['supporting_cases'])} "
            f"| {markdown_cell(item['recommendation'])} |"
        )

    lines.extend([
        "",
        "## Limitations",
        "",
    ])

    for limitation in LIMITATIONS:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Integrity and reproducibility",
        "",
        "- Original quantitative analysis preserved.",
        "- Original review template preserved.",
        "- Evidence fingerprints verified.",
        "- Finalized predictions unchanged.",
        "- Frozen pipeline unchanged.",
        "- No OCR rerun.",
        "- No new original annotation access.",
        "- No post-test prediction tuning.",
        "",
        "## Conclusion",
        "",
        "The improved pipeline provides better joint "
        "extraction performance, particularly through "
        "increased true-positive recovery.",
        "",
        "Remaining weaknesses include semantic field "
        "association, OCR recognition, candidate "
        "completeness, normalization and localization.",
        "",
        "The qualitative sample identifies useful "
        "future research directions but does not "
        "establish population-wide root-cause frequencies.",
        "",
        "All recommendations remain future work. "
        "The evaluated pipeline and held-out results "
        "remain frozen.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# Main finalization runner
# ============================================================


def run_finalization(
    analysis_run_id,
    evidence_run_id,
    run_id,
):

    for identifier in (
        analysis_run_id,
        evidence_run_id,
        run_id,
    ):

        validate_run_id(identifier)

    analysis_root = REPORT_ROOT / analysis_run_id

    evidence_root = EVIDENCE_ROOT / evidence_run_id

    output = REPORT_ROOT / run_id

    require(
        not output.exists(),
        f"Final report already exists: {output}",
    )

    _, _, _, verified = load_verified_inputs()

    protected = {
        path.resolve(): digest
        for path, digest in verified.items()
    }

    authorization = HeldOutEvaluationGuard().verify()

    expected_ids = set(
        authorization["document_ids"]
    )

    analysis, cases = load_analysis(
        analysis_root,
        protected,
    )

    evidence = load_evidence(
        evidence_root,
        analysis_run_id,
        protected,
    )

    reviews = validate_reviews(
        analysis_root,
        evidence_root,
        cases,
        evidence,
        protected,
    )

    require(
        {
            review["document_id"]
            for review in reviews
        } <= expected_ids,
        "Review contains non-held-out documents.",
    )

    require(
        len({
            review["document_id"]
            for review in reviews
        }) == EXPECTED_CASE_COUNT,
        "Unexpected unique reviewed document count.",
    )

    root_causes = distribution_rows(
        reviews,
        "root_cause",
    )

    secondary_causes = distribution_rows(
        reviews,
        "secondary_cause",
    )

    ocr_availability = distribution_rows(
        reviews,
        "ocr_value_available",
    )

    field_causes = build_field_cause_rows(
        reviews
    )

    recommendations = build_recommendations()

    require(
        sum(
            row["count"]
            for row in root_causes
        ) == EXPECTED_CASE_COUNT,
        "Primary cause accounting mismatch.",
    )

    require(
        sum(
            row["count"]
            for row in secondary_causes
        ) == EXPECTED_CASE_COUNT,
        "Secondary cause accounting mismatch.",
    )

    require(
        sum(
            row["count"]
            for row in ocr_availability
        ) == EXPECTED_CASE_COUNT,
        "OCR availability accounting mismatch.",
    )

    summary = {
        "schema_version": VERSION,
        "run_id": run_id,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "analysis_run_id": analysis_run_id,
        "evidence_run_id": evidence_run_id,
        "dataset_split": "test",
        "document_count": 150,
        "document_field_group_count": 750,
        "ground_truth_count": 494,
        "baseline_joint_error_count": 530,
        "improved_joint_error_count": 514,
        "joint_error_count_change": -16,
        "joint_error_reduction_percent": round(
            16 / 530 * 100,
            6,
        ),
        "document_directions": (
            analysis["document_directions"]
        ),
        "failure_category_counts": (
            analysis["failure_category_counts"]
        ),
        "reviewed_case_count": len(reviews),
        "unique_reviewed_document_count": len({
            review["document_id"]
            for review in reviews
        }),
        "root_cause_distribution": root_causes,
        "secondary_cause_distribution": (
            secondary_causes
        ),
        "ocr_availability_distribution": (
            ocr_availability
        ),
        "recommendations": recommendations,
        "review_method": (
            "AI-assisted visual and diagnostic review"
        ),
        "qualitative_review_completed": True,
        "independent_human_verification": False,
        "selection_is_representative": False,
        "new_annotation_access": False,
        "ocr_rerun": False,
        "prediction_tuning_performed": False,
        "limitations": LIMITATIONS,
        "input_sha256": {
            path.relative_to(ROOT).as_posix(): digest
            for path, digest in sorted(
                protected.items()
            )
        },
    }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{run_id}_",
            dir=REPORT_ROOT,
        )
    )

    try:

        save_csv(
            temporary / "reviewed_cases.csv",
            reviews,
        )

        save_csv(
            temporary / "root_cause_distribution.csv",
            root_causes,
        )

        save_csv(
            temporary / "secondary_cause_distribution.csv",
            secondary_causes,
        )

        save_csv(
            temporary / "ocr_availability_distribution.csv",
            ocr_availability,
        )

        save_csv(
            temporary / "field_root_cause_distribution.csv",
            field_causes,
        )

        save_json(
            temporary / "future_work.json",
            recommendations,
        )

        (
            temporary / "final_failure_analysis.md"
        ).write_text(
            build_markdown(summary, reviews),
            encoding="utf-8",
        )

        verify_protected_inputs(protected)

        HeldOutEvaluationGuard().verify()

        summary["inputs_unchanged"] = True

        summary["finalized_predictions_unchanged"] = True

        summary["frozen_pipeline_unchanged"] = True

        summary["finalization_completed"] = True

        summary["output_sha256"] = {
            path.name: sha256_file(path)
            for path in sorted(temporary.iterdir())
        }

        save_json(
            temporary / "summary.json",
            summary,
        )

        require(
            not output.exists(),
            "Output appeared during finalization.",
        )

        temporary.rename(output)

    except BaseException:

        shutil.rmtree(
            temporary,
            ignore_errors=True,
        )

        raise

    print("FINAL HELD-OUT ROOT-CAUSE ANALYSIS")
    print("=" * 65)

    print("Held-out documents: 150")
    print("Reviewed cases:", len(reviews))

    print("\nPrimary root causes")

    for row in root_causes:

        print(
            row["root_cause"],
            row["count"],
            f"({row['percentage']:.2f}%)",
        )

    print("\nOCR availability")

    for row in ocr_availability:

        print(
            row["ocr_value_available"],
            row["count"],
        )

    print(
        "\nFuture work priorities:",
        len(recommendations),
    )

    print(
        "Protected input fingerprints:",
        len(protected),
    )

    print("\nPASS: Completed review accounting")
    print("PASS: Original analysis fingerprints")
    print("PASS: Evidence fingerprints")
    print("PASS: Case identity consistency")
    print("PASS: Protected inputs unchanged")
    print("PASS: Finalized predictions unchanged")
    print("PASS: Frozen pipeline unchanged")

    print("\nReview method: AI-assisted")
    print("Independent human verification: No")
    print("Prediction tuning: None")

    print(f"\nOutput: {output}")

    print("\nFINAL FAILURE ANALYSIS: PASSED")

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--analysis-run-id",
        required=True,
    )

    parser.add_argument(
        "--evidence-run-id",
        required=True,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    try:

        run_finalization(
            args.analysis_run_id,
            args.evidence_run_id,
            args.run_id,
        )

    except Exception as exc:

        parser.exit(
            2,
            f"FINALIZATION FAILED: {exc}\n",
        )


if __name__ == "__main__":

    main()
