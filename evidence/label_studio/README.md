# Label Studio review

Offline review of 20 selected development invoices (page 1), with AI assistance. No test documents used for review.

## Reproduce the review UI

1. Obtain the original PDFs and matching 200-DPI page images locally. Copy the page-1 images for the IDs in the [review manifest](../../artifacts/label_studio/imports/review_manifest_v1.json) to `artifacts/label_studio/images/review_manifest_v1/{id}.png`; retain the source dimensions.
2. Run Label Studio separately (original version 1.23.2). Example Windows setup:
   ```powershell
   uv tool install --python 3.11 --with "sentry-sdk>=2,<3" "label-studio==1.23.2"
   $env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
   $env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = (Resolve-Path "artifacts/label_studio/images").Path
   label-studio start
   ```
3. Create a project, paste the [labeling configuration](../../configs/label_studio/invoice_review.xml), and import the [original tasks](../../artifacts/label_studio/imports/label_studio_tasks_v1/tasks.json). Review and export full JSON. Do not overwrite the historical export.
4. Follow the [review guidelines](../../configs/label_studio/REVIEW_GUIDELINES.md). Review-change generation: `uv run python src/export_review_changes.py` (read-only default).

## Review results

| Action | Count | Example task/document |
|---|---:|---|
| Accept | 18 | 17 / `ffpm0094` |
| Reject | 24 | 9 / `fhkc0141` |
| Correct | 5 | 3 / `tngn0205` |
| Add | 44 | 8 / `mtvb0105` |

47 original regions; 67 final regions; 91 reconstructed changes. The comparison on the selected subset is 34.86% automated vs 79.07% reviewed joint F1. These are retrospective changes, not a click log; deleted/recreated regions count as reject/add.

[Original tasks](../../artifacts/label_studio/imports/label_studio_tasks_v1/tasks.json) · [Export](../../artifacts/label_studio/exports/human_review_export_v1.json) · [Changes](../../artifacts/label_studio/review_changes/review_changes.jsonl) · [Comparison](../../reports/human_review/human_review_comparison_v1/human_review_comparison.md)

## Review screenshots

### Completed tasks

![Completed review tasks](01_completed_dashboard.webp)

The dashboard shows a portion of the completed development review tasks.

### Reviewed invoice

![Reviewed invoice with field bounding boxes](02_reviewed_invoice.webp)

Task 8 (`mtvb0105`) shows the invoice image with three final annotated regions: invoice number, invoice date and total amount.

### Field values

![Reviewed field values](03_reviewed_fields.webp)

The region panel shows the labels and transcriptions associated with the selected invoice.

### Annotation export

![Label Studio JSON export](04_export_interface.webp)

The full JSON export preserves the review regions and their values for conversion into the shared prediction format.

These screenshots show the completed review and export workflow. Individual accept, reject, correct and add changes are recorded in the [review change records](../../artifacts/label_studio/review_changes/review_changes.jsonl); the screenshots are not a recording of each action.
