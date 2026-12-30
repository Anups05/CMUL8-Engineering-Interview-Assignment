# Label Studio — Human Review Evidence

## 1. Overview

Label Studio was used to review machine-generated invoice field predictions on a selected subset of 20 development documents.

The review interface supported five field labels:

- `invoice_date`
- `invoice_number`
- `total_amount`
- `amount_due`
- `purchase_order`

The reviewer inspected field values and bounding boxes, retained valid predictions, removed incorrect regions, corrected existing annotations, and added missing or replacement regions.

Human review was performed manually with AI-assisted visual interpretation. No held-out test documents were included.

## 2. Screenshot Evidence

### Figure 1 — Review Task Dashboard

![Label Studio review task dashboard](01_completed_dashboard.png)

The task dashboard shows review entries for tasks 11–15, including annotation-related counts and reviewer indicators.

| Task ID | Document ID |
|---|---|
| 11 | `fkwb0046` |
| 12 | `mfmj0110` |
| 13 | `mykk0143` |
| 14 | `trvf0145` |
| 15 | `fmnp0115` |

The screenshot is a cropped view of the task dashboard. Complete coverage of all 20 reviewed documents is established through the exported annotations and review summary.

### Figure 2 — Reviewed Invoice and Bounding Boxes

![Reviewed invoice with field bounding boxes](02_reviewed_invoice.png)

**Task ID:** 8  
**Document ID:** `mtvb0105`  
**Page:** 1  
**Dataset split:** Development

The screenshot shows the invoice review interface, field label controls, review instructions, bounding boxes, and final region transcriptions.

Three fields were annotated:

| Field | Reviewed transcription |
|---|---|
| `invoice_number` | `00763` |
| `invoice_date` | `1-10-91` |
| `total_amount` | `5,788.50CR` |

This document originally had no machine-generated field proposals. The final review contains three added regions.

### Figure 3 — Reviewed Field Transcriptions

![Reviewed field transcription panel](03_reviewed_fields.png)

The region panel shows the three field labels and their reviewed transcriptions from document `mtvb0105`.

This screenshot demonstrates the association between field labels and human-reviewed text values.

The displayed values are raw transcriptions rather than necessarily normalized evaluation values.

### Figure 4 — Annotation Export Interface

![Label Studio JSON export interface](04_export_interface.png)

The screenshot shows the Label Studio export dialog with the full JSON format selected.

The full JSON format preserves annotation regions, field labels, transcription values, task identifiers, annotation identifiers, and available provenance information.

The completed export is available at:

[`human_review_export_v1.json`](../../artifacts/label_studio/exports/human_review_export_v1.json)

## 3. Reviewer Change Records

The original imported predictions and final exported annotations were compared to reconstruct reviewer changes.

| Action | Count | Interpretation |
|---|---:|---|
| Accept | 18 | Original region retained without detected changes |
| Reject | 24 | Original region absent from final annotation |
| Correct | 5 | Retained region with modified field, value, or bounding box |
| Add | 44 | New region present in final annotation |
| Total | 91 | All reconstructed change records |

### Representative Task Examples

| Action | Task ID | Document ID | Recorded evidence |
|---|---:|---|---|
| Accept | 17 | `ffpm0094` | Two original regions retained |
| Reject | 9 | `fhkc0141` | Six original regions removed |
| Correct | 3 | `tngn0205` | Two original regions corrected |
| Add | 8 | `mtvb0105` | Three new regions annotated |

These examples are supported by the structured change records and their per-document summaries.

### Accounting

- Original machine proposals: 47
- Final reviewed fields: 67
- Net additional fields: 20
- Value corrections: 4
- Bounding-box corrections: 4
- Field label corrections: 1

Correction categories may overlap.

## 4. Human Review Evaluation

The same selected 20-document development subset was evaluated using the baseline, improved automated extraction, and human-reviewed extraction.

| Method | Text F1 | Localization F1 | Joint F1 |
|---|---:|---:|---:|
| Baseline | 39.13% | 34.78% | 30.43% |
| Improved automated | 36.70% | 38.53% | 34.86% |
| Human reviewed | 82.17% | 86.82% | 79.07% |

Human review increased joint F1 by 44.21 percentage points compared with the improved automated method on this selected subset.

## 5. Supporting Artifacts

- [Review manifest](../../artifacts/label_studio/imports/review_manifest_v1.json)
- [Original imported tasks](../../artifacts/label_studio/imports/label_studio_tasks_v1/tasks.json)
- [Original region metadata](../../artifacts/label_studio/imports/label_studio_tasks_v1/region_metadata.json)
- [Label Studio annotation export](../../artifacts/label_studio/exports/human_review_export_v1.json)
- [Reviewed predictions](../../artifacts/label_studio/reviewed/human_review_dev_v1/predictions.json)
- [Review provenance](../../artifacts/label_studio/reviewed/human_review_dev_v1/provenance.json)
- [Reviewer change records](../../artifacts/label_studio/review_changes/review_changes.jsonl)
- [Reviewer change summary](../../artifacts/label_studio/review_changes/summary.json)
- [Human review comparison](../../reports/human_review/human_review_comparison_v1/human_review_comparison.md)
- [Review change export implementation](../../src/export_review_changes.py)
- [Review configuration](../../configs/label_studio/invoice_review.xml)

## 6. Limitations

- The review subset was selected using targeted and random sampling and is not representative of the entire dataset.
- Human review was AI-assisted rather than independently blinded.
- Change records were reconstructed from original and final regions rather than captured as historical UI events.
- Deleted and recreated regions are represented as reject and add actions.
- Individual action timestamps were unavailable.
- The screenshots illustrate the review workflow and final annotations but do not independently capture every reviewer action.
- No held-out test predictions were modified using the human review results.
- Public redistribution of invoice imagery is subject to the applicable dataset and underlying document permissions.