
# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # INV-CDIP Development Exploration
#
# CMUL8 AI Engineering Assignment
#
# This notebook retrospectively consolidates the development
# exploration, field selection, extraction experiments,
# ablation results and human review analysis performed
# during the project.
#
# It reads existing development artifacts only.
#
# It does not run OCR, modify predictions, access held-out
# annotations or tune the frozen extraction pipeline.
#
# The notebook was prepared during final submission packaging.
# Original experiment chronology is documented in PROCESS.md.

# %%
from pathlib import Path
from collections import Counter
import hashlib
import json

import pandas as pd


def find_project_root():
    current = Path.cwd().resolve()

    for candidate in (current, *current.parents):
        if (
            (candidate / "artifacts/dataset_split.json").is_file()
            and (candidate / "schemas/field_config.json").is_file()
        ):
            return candidate

    raise RuntimeError(
        "Run this notebook from the project root "
        "or the notebooks directory."
    )


ROOT = find_project_root()

EXPECTED_SPLIT_SHA256 = (
    "3cfb4042ec3fd46377c82493ef660a91b"
    "143ef08fd5f610a8b0fa296021c8879"
)

FIELDS = [
    "invoice_date",
    "invoice_number",
    "total_amount",
    "amount_due",
    "purchase_order",
]


def read_json(relative_path):
    path = ROOT / relative_path

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def show_table(frame):
    print(frame.to_string(index=False))


print("Project root:", ROOT)

# %% [markdown]
# ## 1. Frozen Dataset Integrity
#
# The dataset contains 350 invoices.
# Development uses 200 documents.
# The remaining 150 documents form the held-out test set.
#
# Only the split manifest and development artifacts are
# used in this notebook.

# %%
split_path = ROOT / "artifacts/dataset_split.json"

assert sha256(split_path) == EXPECTED_SPLIT_SHA256, (
    "Frozen dataset split fingerprint mismatch"
)

print("Frozen split SHA256:", sha256(split_path))

baseline = read_json(
    "artifacts/predictions/baseline/development/"
    "baseline_dev_v1/predictions.json"
)

improved = read_json(
    "artifacts/predictions/improved/development/"
    "field_policy_integrated_dev_v1/predictions.json"
)

assert len(baseline) == 200
assert len(improved) == 200

development_ids = {
    record["document_id"]
    for record in baseline
}

assert len(development_ids) == 200

assert development_ids == {
    record["document_id"]
    for record in improved
}

for records in (baseline, improved):
    assert all(
        record["dataset_split"] == "development"
        for record in records
    )

print("Development prediction coverage: 200/200")
print("Baseline and improved document sets match.")

# %% [markdown]
# ## 2. Development Document Characteristics
#
# PDF metadata is filtered to the development document IDs
# before analysis.
#
# Multipage invoices require processing beyond the first page.
# The original scored experiment used first-page annotations.

# %%
metadata = read_json(
    "artifacts/image_metadata.json"
)

development_metadata = [
    record
    for record in metadata
    if record["document_id"] in development_ids
]

assert len(development_metadata) == 200

page_distribution = Counter(
    record["page_count"]
    for record in development_metadata
)

total_pages = sum(
    record["page_count"]
    for record in development_metadata
)

single_page = page_distribution[1]

multipage = sum(
    count
    for pages, count in page_distribution.items()
    if pages > 1
)

assert total_pages == 310

print("Development documents:", len(development_metadata))
print("Development pages:", total_pages)
print("Single-page invoices:", single_page)
print("Multipage invoices:", multipage)
print("Additional pages:", total_pages - 200)

page_table = pd.DataFrame([
    {
        "pages_per_document": pages,
        "document_count": count,
    }
    for pages, count in sorted(page_distribution.items())
])

show_table(page_table)

# %% [markdown]
# ## 3. Development Annotation Coverage
#
# Field selection was based on development annotation coverage
# and invoice extraction relevance.
#
# The following counts reproduce the recorded Step 5
# development annotation analysis.
#
# They are historical recorded results, not newly computed
# ground-truth statistics.

# %%
coverage = pd.DataFrame([
    {
        "field": "invoice_date",
        "occurrences": 197,
        "documents": 196,
    },
    {
        "field": "invoice_number",
        "occurrences": 190,
        "documents": 190,
    },
    {
        "field": "total_amount",
        "occurrences": 116,
        "documents": 116,
    },
    {
        "field": "amount_due",
        "occurrences": 94,
        "documents": 94,
    },
    {
        "field": "purchase_order",
        "occurrences": 44,
        "documents": 44,
    },
])

coverage["document_coverage_percent"] = (
    coverage["documents"] / 200 * 100
)

assert coverage["occurrences"].sum() == 641

show_table(coverage)

# %% [markdown]
# ### Field selection observations
#
# - Invoice dates and invoice identifiers have high coverage.
# - Total amount and amount due represent different semantics.
# - Purchase order references have lower coverage but remain
#   useful for procurement and invoice reconciliation.
# - Missing annotations do not prove that a field is absent.
# - Multiple occurrences are retained rather than collapsed
#   during the original evaluation.

# %% [markdown]
# ## 4. Baseline and Improved Prediction Analysis

# %%
def prediction_statistics(records, method):
    counts = Counter(
        field["field_name"]
        for record in records
        for field in record["fields"]
    )

    statuses = Counter(
        record["status"]
        for record in records
    )

    return {
        "method": method,
        "documents": len(records),
        "success": statuses["success"],
        "partial": statuses["partial"],
        "failed": statuses["failed"],
        "field_occurrences": sum(counts.values()),
        "empty_documents": sum(
            not record["fields"]
            for record in records
        ),
        **{
            field: counts[field]
            for field in FIELDS
        },
    }


prediction_table = pd.DataFrame([
    prediction_statistics(baseline, "baseline"),
    prediction_statistics(improved, "improved"),
])

show_table(prediction_table)

assert prediction_table.loc[
    0, "field_occurrences"
] == 436

assert prediction_table.loc[
    1, "field_occurrences"
] == 578

# %% [markdown]
# More predicted fields do not automatically imply better
# extraction accuracy. Precision, recall and localization
# must be evaluated separately.

# %% [markdown]
# ## 5. Development Evaluation
#
# Read the original machine-readable evaluation summaries.
# No new ground-truth evaluation is performed.

# %%
baseline_eval = read_json(
    "reports/evaluation/development/baseline/"
    "baseline_eval_v1/summary.json"
)

improved_eval = read_json(
    "reports/evaluation/development/improved/"
    "field_policy_integrated_eval_v1/summary.json"
)


def find_metric_group(node):
    required = {
        "text",
        "localization",
        "joint",
    }

    if isinstance(node, dict):
        if required.issubset(node):
            groups = [
                node[key]
                for key in required
            ]

            if all(
                isinstance(group, dict)
                and "micro_average" in group
                and "macro_average" in group
                for group in groups
            ):
                return node

        for value in node.values():
            result = find_metric_group(value)

            if result is not None:
                return result

    elif isinstance(node, list):
        for value in node:
            result = find_metric_group(value)

            if result is not None:
                return result

    return None


baseline_metrics = find_metric_group(baseline_eval)
improved_metrics = find_metric_group(improved_eval)

assert baseline_metrics is not None
assert improved_metrics is not None


def f1_percent(metrics):
    tp = metrics["tp"]
    fp = metrics["fp"]
    fn = metrics["fn"]

    denominator = 2 * tp + fp + fn

    return (
        100 * 2 * tp / denominator
        if denominator
        else 0.0
    )


evaluation_rows = []

for metric in (
    "text",
    "localization",
    "joint",
):
    before = f1_percent(
        baseline_metrics[metric]["micro_average"]
    )

    after = f1_percent(
        improved_metrics[metric]["micro_average"]
    )

    evaluation_rows.append({
        "metric": metric,
        "baseline_f1_percent": round(before, 2),
        "improved_f1_percent": round(after, 2),
        "change_percentage_points": round(
            after - before,
            2,
        ),
    })

evaluation_table = pd.DataFrame(evaluation_rows)

show_table(evaluation_table)

# %% [markdown]
# ## 6. Per-Field Joint Extraction Performance
#
# Joint correctness requires matching text and localization
# on the correct page.

# %%
field_rows = []

for field in FIELDS:
    before = f1_percent(
        baseline_metrics["joint"]["per_field"][field]
    )

    after = f1_percent(
        improved_metrics["joint"]["per_field"][field]
    )

    field_rows.append({
        "field": field,
        "baseline_joint_f1": round(before, 2),
        "improved_joint_f1": round(after, 2),
        "change_percentage_points": round(
            after - before,
            2,
        ),
    })

field_table = pd.DataFrame(field_rows)

show_table(field_table)

# %% [markdown]
# ## 7. Development Ablation Study
#
# The following values reproduce the recorded Step 7
# ablation results. They are historical experiment results,
# not newly executed experiments.

# %%
ablation_table = pd.DataFrame([
    {
        "configuration": "baseline",
        "text_f1": 49.21,
        "localization_f1": 38.95,
        "joint_f1": 33.30,
    },
    {
        "configuration": "control_only",
        "text_f1": 48.28,
        "localization_f1": 46.78,
        "joint_f1": 41.22,
    },
    {
        "configuration": "contrast",
        "text_f1": 48.54,
        "localization_f1": 47.05,
        "joint_f1": 41.49,
    },
    {
        "configuration": "sparse_text",
        "text_f1": 50.71,
        "localization_f1": 49.40,
        "joint_f1": 43.67,
    },
    {
        "configuration": "all_sources",
        "text_f1": 50.71,
        "localization_f1": 49.40,
        "joint_f1": 43.67,
    },
    {
        "configuration": "without_bbox_refinement",
        "text_f1": 50.71,
        "localization_f1": 39.36,
        "joint_f1": 34.74,
    },
    {
        "configuration": "integrated_field_policy",
        "text_f1": 52.17,
        "localization_f1": 50.46,
        "joint_f1": 44.81,
    },
])

show_table(ablation_table)

# %% [markdown]
# ### Ablation observations
#
# Sparse-text OCR improved candidate recovery.
#
# Contrast OCR did not provide additional aggregate gains
# when combined with sparse-text OCR.
#
# Bounding-box refinement improved localization and joint F1.
#
# The selected integrated field policy uses control and
# sparse-text OCR for invoice dates and invoice numbers.
#
# Total amount, amount due and purchase order use the
# control branch.
#
# The final policy was selected using development results.

# %% [markdown]
# ## 8. Development Failure Analysis
#
# Historical root-cause counts from the Step 6 baseline
# failure analysis.
#
# These 24 cases were selected for diagnostic inspection.
# They are not a representative statistical sample.

# %%
failure_table = pd.DataFrame([
    {"root_cause": "bbox_extent_mismatch", "count": 5},
    {"root_cause": "wrong_field_association", "count": 5},
    {"root_cause": "normalization_failure", "count": 5},
    {"root_cause": "ocr_recognition_failure", "count": 3},
    {"root_cause": "missed_ocr", "count": 2},
    {"root_cause": "extraction_rule_failure", "count": 2},
    {"root_cause": "annotation_ambiguity", "count": 2},
])

assert failure_table["count"].sum() == 24

show_table(failure_table)

# %% [markdown]
# ## 9. Human Review Analysis
#
# Label Studio review was performed on 20 selected
# development documents.
#
# The subset was targeted and is not representative of
# the entire dataset.

# %%
review_summary = read_json(
    "artifacts/label_studio/review_changes/summary.json"
)

assert review_summary["dataset_split"] == "development"
assert review_summary["review_document_count"] == 20
assert review_summary["validation_passed"] is True

action_counts = review_summary["action_counts"]

review_actions = pd.DataFrame([
    {
        "action": action,
        "count": count,
    }
    for action, count in action_counts.items()
])

show_table(review_actions)

assert (
    action_counts["accept"]
    + action_counts["correct"]
    + action_counts["reject"]
) == 47

assert (
    action_counts["accept"]
    + action_counts["correct"]
    + action_counts["add"]
) == 67

# %% [markdown]
# Recorded human review evaluation results on the same
# selected development subset.

# %%
human_review_table = pd.DataFrame([
    {
        "method": "baseline",
        "text_f1": 39.13,
        "localization_f1": 34.78,
        "joint_f1": 30.43,
    },
    {
        "method": "improved",
        "text_f1": 36.70,
        "localization_f1": 38.53,
        "joint_f1": 34.86,
    },
    {
        "method": "human_reviewed",
        "text_f1": 82.17,
        "localization_f1": 86.82,
        "joint_f1": 79.07,
    },
])

show_table(human_review_table)

print(
    "Human review joint F1 improvement:",
    round(79.07 - 34.86, 2),
    "percentage points",
)

# %% [markdown]
# ## 10. Conclusions and Limitations
#
# Development experiments supported a field-specific
# OCR strategy and bounding-box refinement.
#
# Purchase order extraction remained challenging because
# nearby identifiers can be mistaken for order references.
#
# Human review substantially improved the selected subset,
# but this result cannot be generalized to all invoices.
#
# The original evaluation used first-page annotations.
# Additional-page extraction was implemented separately
# after the original held-out evaluation.
#
# Additional-page outputs and document-level aggregation
# remain unscored.
#
# This retrospective notebook is not a contemporaneous
# record of the original exploration sessions.
#
# PROCESS.md and the original experiment artifacts document
# the actual experiment chronology.
#
# No held-out annotation values are accessed here.

# %%
assert sha256(split_path) == EXPECTED_SPLIT_SHA256

print("\nDEVELOPMENT EXPLORATION: COMPLETED")
print("Development documents analyzed: 200")
print("Development pages represented: 310")
print("Held-out annotations accessed: False")
print("OCR performed: False")
print("Prediction tuning performed: False")
print("Existing artifacts modified: False")
