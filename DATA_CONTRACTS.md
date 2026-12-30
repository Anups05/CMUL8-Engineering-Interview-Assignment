# Data Contracts

## 1. Purpose

This document defines the shared data representation used by the
invoice extraction baseline, improved extraction method, human
annotation review workflow, and evaluation pipeline.

## 2. Dataset

The project uses 350 labeled invoices from the INV-CDIP dataset.

The frozen dataset split contains:

- Development: 200 documents
- Held-out test: 150 documents

The authoritative split manifest is:

`artifacts/dataset_split.json`

Its SHA-256 checksum is recorded in:

`reports/split_validation.json`

Dataset membership is defined by document IDs rather than
physical development and test folders.

Original PDFs and annotations remain unchanged.

## 3. Dataset File Layout

| Resource | Path |
|---|---|
| Original PDFs | `data/pdfs/{document_id}.pdf` |
| Original annotations | `data/annotations/{document_id}.json` |
| Rendered images | `data/images/{document_id}/page_001.png` |
| Image metadata | `artifacts/image_metadata.json` |
| Dataset split | `artifacts/dataset_split.json` |
| Prediction artifacts | `artifacts/predictions/` |

All PDF pages are rendered at 200 DPI.

Original dataset annotations are treated as first-page annotations
based on the dataset format and development inspection.

This page assumption is not a claim that all invoice information
is always located on the first page.

## 4. Selected Fields

| Field | Type | Description |
|---|---|---|
| invoice_date | Date | Invoice issue date |
| invoice_number | Identifier | Invoice identifier |
| total_amount | Monetary amount | Annotated invoice total |
| amount_due | Monetary amount | Outstanding payable amount |
| purchase_order | Identifier | Customer purchase order reference |

Field selection was based exclusively on development annotation
coverage.

The canonical configuration is:

`schemas/field_config.json`

Total amount and amount due remain separate semantic fields,
even when their numerical values are equal.

## 5. Original Annotation Format

The original INV-CDIP annotation contains:

- image_dims
- Fields

Each field can contain a key object and a value object.

The value object contains the original label, text, and bounding box.

Original annotations are preserved without overwriting.

Known semantic annotation issues and invalid bounding boxes are
recorded in development quality reports.

## 6. Coordinate System

Bounding boxes use:

- Top-left origin
- Pixel units
- One-based page numbers
- XYXY coordinate ordering

The four coordinates are:

- xmin
- ymin
- xmax
- ymax

The bounding box must satisfy:

0 <= xmin < xmax <= image_width

0 <= ymin < ymax <= image_height

Predictions use the rendered page image coordinate space.

Bounding boxes represent field values rather than their key labels.

## 7. Coordinate Transformation

When annotation dimensions match rendered image dimensions,
the original coordinates are retained.

For minor rendering dimension mismatches:

scale_x = rendered_width / annotation_width

scale_y = rendered_height / annotation_height

Each horizontal coordinate is multiplied by scale_x.

Each vertical coordinate is multiplied by scale_y.

Floating-point coordinates are preserved until visualization or
an operation explicitly requires integer pixels.

Large or unexplained aspect-ratio mismatches require investigation.

The development dataset contains two one-pixel width mismatches.
Both were visually inspected after scaling.

Visual verification is sample-based and does not establish
complete dataset-wide alignment.

## 8. Prediction Contract

The authoritative prediction schema is:

`schemas/prediction.schema.json`

Each prediction record contains:

- schema_version
- document_id
- dataset_split
- method
- status
- processing_time_seconds
- pages_processed
- fields
- errors

Each extracted field contains:

- field_name
- raw_text
- normalized_text
- page_number
- bbox
- confidence

Confidence is optional in meaning and represented as null when
a meaningful confidence score is unavailable.

A confidence score is not assumed to be a calibrated probability.

## 9. Missing and Repeated Fields

Missing fields are omitted from the prediction field list.

Values must not be invented to populate missing fields.

Multiple occurrences are supported when they represent distinct
candidate instances.

Exact duplicate predictions are rejected by the validator.

## 10. Normalization

Shared normalization is implemented in:

`src/normalize_fields.py`

Dates are normalized to ISO YYYY-MM-DD when parsing succeeds.

Ambiguous numeric dates default to month/day/year.

Numeric dates with a first component greater than 12 are treated
as day/month/year when valid.

Two-digit years use a fixed 1950-2049 interpretation window.

Monetary values are represented as decimal strings using
US-style decimal and thousands separator conventions.

No currency conversion is performed.

Identifiers preserve leading zeros and meaningful punctuation.

Original extracted text is always retained.

Unparseable values retain raw text for evaluation fallback.

## 11. Prediction Validation

Validation is implemented in:

`src/validate_predictions.py`

The validator checks:

- JSON Schema compliance
- Frozen split integrity
- Correct document membership
- Selected field names
- Page validity
- Bounding box geometry
- Image boundaries
- Confidence range
- Duplicate prediction records
- Complete split coverage when required

Validation does not require ground-truth annotation access.

## 12. Human Annotation Review

Machine-generated proposals and human-reviewed annotations must
be stored separately.

Original annotations must remain unchanged.

Human review decisions may accept, reject, correct, or add
field instances.

Review records must preserve the source proposal identifier,
original proposal, reviewed result, decision, and review timing
where available.

Reviewed development annotations may support method improvement.

Held-out test annotations must not be used for method tuning.

## 13. Evaluation Contract

Evaluation settings are recorded in:

`schemas/evaluation_config.json`

The evaluation reports text, localization, and joint extraction
precision, recall, and F1.

Localization requires the correct page and an IoU of at least 0.50.

Joint correctness requires both normalized text correctness and
localization correctness.

Matching is one-to-one within each document and field.

Unmatched predictions are false positives.

Unmatched ground-truth instances are false negatives.

Invalid original ground-truth bounding boxes remain eligible for
text evaluation when their text and label are valid.

Unscorable localization instances must be counted and reported
separately with their handling policy.

Failed documents must retain a prediction record and remain
included in evaluation coverage.

## 14. Held-Out Test Integrity

The final extraction method must be frozen before held-out
test evaluation.

Baseline and final predictions must be generated for all
150 test documents before test annotation evaluation begins.

Test annotations must not be used to select fields, tune rules,
select models, or modify normalization after test evaluation.

## 15. Known Limitations

- Original dataset annotations may contain semantic errors.
- Some key bounding boxes are invalid or unavailable.
- Development visual alignment verification is sample-based.
- First-page annotation scope is an explicit assumption.
- Date normalization includes historical dataset assumptions.
- Monetary normalization does not resolve currency ambiguity.
- Field coverage represents annotation availability rather than
  extraction accuracy.


## 16. Final Schema Registry

The project uses JSON Schema Draft 2020-12 for machine-readable prediction and submission contracts.

| File | Purpose |
|---|---|
| `schemas/field_config.json` | Selected fields, aliases and normalization configuration |
| `schemas/prediction.schema.json` | Internal document prediction records |
| `schemas/evaluation_config.json` | Frozen evaluation and matching rules |
| `schemas/extraction.schema.json` | Document-level submission JSONL |
| `schemas/grounded_proposal.schema.json` | Individual grounded field occurrences |

Additional review change records, processing logs, selection provenance and page extension records are validated through their respective Python implementations.

The original schemas and evaluation configuration remain unchanged after the final pipeline freeze.

Field selection rationale is recorded in:

[`artifacts/chosen_fields.json`](artifacts/chosen_fields.json)

## 17. Document-Level Extraction Contract

The required submission format contains one JSON object per PDF in a JSONL file.

The authoritative schema is:

[`schemas/extraction.schema.json`](schemas/extraction.schema.json)

### Required Properties

| Property | Type | Description |
|---|---|---|
| `id` | String | Original INV-CDIP document identifier |
| `filename` | String | Original PDF filename |
| `fileurl` | String | Original dataset PDF URL |
| `fields` | Object | Exactly five selected field properties |

Every selected field must be present in the `fields` object.

Each field contains either a nonempty string or JSON null.

Additional properties are not permitted.

### Actual Extraction Example

The following record is from the development baseline submission for document `ffcy0002`.

```json
{
  "id": "ffcy0002",
  "filename": "ffcy0002.pdf",
  "fileurl": "https://ucsf-idl-dataset.s3.amazonaws.com/f/f/c/y/ffcy0002/ffcy0002.pdf",
  "fields": {
    "invoice_date": null,
    "invoice_number": "17795",
    "total_amount": null,
    "amount_due": "15726.56",
    "purchase_order": "ERMS__7"
  }
}
```

This example represents actual machine extraction output, not a claim that every extracted value is correct.

JSONL files store each object on a single line. The example is formatted across multiple lines for readability.

### Source URL Provenance

Original document URLs are reconstructed using the upstream dataset downloader's URL template:

```python
prefix = "/".join(document_id[:4])

fileurl = (
    "https://ucsf-idl-dataset.s3.amazonaws.com/"
    f"{prefix}/{document_id}/{document_id}.pdf"
)
```

The source mapping contains 350 unique document identifiers and URLs.

Source provenance is recorded in:

[`artifacts/submission/source_urls.json`](artifacts/submission/source_urls.json)

The upstream repository is:

https://github.com/salesforce/inv-cdip

Upstream repository commit:

`80a7c2cfb6838f4a02d04257444b528837d6fda9`

URL construction and document membership were verified against the original downloader and source identifiers. Live URL availability was not independently checked during submission packaging.

## 18. Grounded Proposal Contract

The grounded proposal format preserves every retained extracted field occurrence, including repeated fields and occurrences on additional pages.

The authoritative schema is:

[`schemas/grounded_proposal.schema.json`](schemas/grounded_proposal.schema.json)

### Required Properties

| Property | Type | Description |
|---|---|---|
| `proposal_id` | String | Deterministic unique occurrence identifier |
| `document_id` | String | Source document identifier |
| `dataset_split` | String | Development or test |
| `method` | String | Baseline or improved |
| `field` | String | Canonical selected field name |
| `value` | String | Normalized value or raw-text fallback |
| `raw_text` | String | Original extracted transcription |
| `normalized_text` | String or null | Normalization result |
| `page_number` | Integer | One-based PDF page number |
| `bbox` | Array of four numbers | Pixel coordinates in XYXY order |
| `image_width` | Integer | Source page width in pixels |
| `image_height` | Integer | Source page height in pixels |
| `confidence` | Number or null | Available extraction confidence |
| `model_version` | String | OCR model or engine version |
| `rule_version` | String | Extraction run and rule provenance |
| `source_prediction_path` | String | Original prediction artifact path |
| `source_record_index` | Integer | Zero-based source record index |
| `source_field_index` | Integer | Zero-based source field index |
| `post_evaluation_extension` | Boolean | Whether the occurrence came from additional-page processing |
| `original_evaluation_scope` | Boolean | Whether the occurrence belongs to the original first-page scoring scope |

### Actual Grounded Proposal Example

The following is a retained invoice-number proposal from the development baseline.

```json
{
  "proposal_id": "development-baseline-ffcy0002-p001-ef7b722289466415f650b7e3b6cc7b9683e7e78d5db08f593adfe5460a18a82a",
  "document_id": "ffcy0002",
  "dataset_split": "development",
  "method": "baseline",
  "field": "invoice_number",
  "value": "17795",
  "raw_text": "17795",
  "normalized_text": "17795",
  "page_number": 1,
  "bbox": [1243, 276, 1313, 296],
  "image_width": 1600,
  "image_height": 2100,
  "confidence": 0.959167,
  "model_version": "Tesseract 5.5.6.20261219",
  "rule_version": "baseline_dev_v1@f9c9090",
  "source_prediction_path": "artifacts/predictions/baseline/development/baseline_dev_v1/predictions.json",
  "source_record_index": 0,
  "source_field_index": 0,
  "post_evaluation_extension": false,
  "original_evaluation_scope": true
}
```

The authoritative serialized record is retained in:

`artifacts/submission/grounded_proposals/development_baseline.jsonl`

The rule version identifies extraction run and commit provenance. It is not necessarily the exact Git commit checked out when every historical prediction was originally generated.

### Bounding Box Requirements

Grounded proposal bounding boxes use an array rather than the internal prediction dictionary representation.

Internal representation:

```json
{
  "xmin": 1243,
  "ymin": 276,
  "xmax": 1313,
  "ymax": 296
}
```

Submission representation:

```json
[1243, 276, 1313, 296]
```

Both representations refer to the same original rendered page-image coordinate space.

The independent submission validator checks coordinate ordering, image boundaries, page identity, dimensions and exact correspondence with the source prediction.

## 19. Document-Level Field Selection

The grounded proposal format preserves multiple occurrences, while the document-level extraction format requires one string or null per selected field.

A deterministic selection policy resolves multiple candidate occurrences.

Candidates are prioritized in the following order:

1. Availability of a nonempty normalized value.
2. Original first-page occurrence.
3. Higher available confidence.
4. Earlier page number.
5. Top-to-bottom and left-to-right bounding-box position.
6. Lexicographic proposal identifier as the final tie-breaker.

Unavailable confidence is ranked below available confidence.

The selected proposal's normalized value is used when available. Otherwise, its raw text is retained.

If no proposal exists, the document-level field is null.

No arithmetic inference, invented values, currency conversion or merging of total amount and amount due is performed.

### Selection Provenance

Every document-level record has a corresponding selection provenance record containing:

- `document_id`
- `dataset_split`
- `method`
- `selected_proposal_ids`
- `candidate_proposal_count`
- `selection_policy_version`

The `selected_proposal_ids` object contains all five selected field names, with either a grounded proposal identifier or null.

Selection provenance files are stored in:

`artifacts/submission/selection_provenance/`

This document-level aggregation policy was introduced during post-evaluation submission packaging. It has not been independently scored against ground truth and does not replace the original occurrence-level evaluation.

## 20. Missing, Unknown and Repeated Values

The internal prediction representation omits fields that were not extracted.

The submission representation explicitly includes all selected fields, using null where no proposal was selected.

A null value does not distinguish between:

- A field genuinely absent from the invoice.
- A field missed by OCR or extraction.
- A field present but unreadable.
- A field for which no valid proposal was retained.

These cases must not be interpreted as confirmed absence without additional evidence.

An unparseable but nonempty extracted value may remain available through the raw-text fallback.

Repeated occurrences remain separate grounded proposals. Document-level aggregation does not delete these underlying occurrences.

During evaluation, repeated predictions are matched one-to-one against ground-truth occurrences. Additional unmatched predictions are counted as false positives.

## 21. Additional-Page Extraction Contract

The original frozen experiment processed and scored the first page of each invoice.

A subsequent coverage audit identified additional pages that had been rendered but not processed by the original extraction pipeline.

| Split | Documents | Total pages | Original pages | Additional pages |
|---|---:|---:|---:|---:|
| Development | 200 | 310 | 200 | 110 |
| Test | 150 | 231 | 150 | 81 |
| Total | 350 | 541 | 350 | 191 |

A separate additional-page extraction extension was implemented in:

`src/additional_page_extractor.py`

Each additional-page record contains:

- `schema_version`
- `document_id`
- `dataset_split`
- `method`
- `page_number`
- `image_width`
- `image_height`
- `image_sha256`
- `status`
- `fields`
- `errors`
- `post_evaluation_extension`
- `scored`

Additional-page records use actual PDF page numbers starting from page 2.

The `post_evaluation_extension` property is true, and the `scored` property is false.

The original first-page predictions remain unchanged.

The extension was developed using additional development pages and frozen before processing additional test pages.

However, the original held-out first-page evaluation had already been completed. Therefore, the extension cannot retroactively satisfy the original requirement to freeze a complete all-page solution before any held-out evaluation.

All 541 pages were subsequently processed successfully by both extraction methods.

The final submission contains 1,082 successful method-page records.

Additional-page predictions are included in submission artifacts but excluded from the original reported accuracy metrics.

Coverage verification:

[`reports/page_coverage_extension/complete_page_coverage_v1.json`](reports/page_coverage_extension/complete_page_coverage_v1.json)

## 22. Processing Status and Failure Records

Internal prediction records support the following statuses:

| Status | Meaning |
|---|---|
| `success` | Processing completed without recorded errors |
| `partial` | Some processing completed, but errors were recorded |
| `failed` | Processing failed and no valid extracted fields were retained |

A successful document may contain no extracted fields.

Success indicates processing completion, not extraction correctness.

Failed documents must retain a document prediction record and associated error information.

The submission extraction format retains one record per PDF even when no fields were extracted.

### Processing Logs

Page-level processing logs are stored in:

`artifacts/submission/processing_logs/`

Each log contains:

- Document identifier, dataset split and extraction method.
- Actual page number.
- Processing status and errors.
- Retained proposal count.
- Source prediction path and record index.
- Additional-page extension indicator.
- Available processing time.

Unavailable page-level processing times are represented as null rather than estimated or fabricated.

Original baseline and improved processing times have different measurement scopes and should not be directly interpreted as equivalent end-to-end runtime benchmarks.

## 23. Label Studio Review Change Contract

Human review was performed on 20 selected development documents.

Original machine predictions and final human-reviewed annotations remain separate.

The structured change records are stored in:

[`artifacts/label_studio/review_changes/review_changes.jsonl`](artifacts/label_studio/review_changes/review_changes.jsonl)

### Record Properties

| Property | Description |
|---|---|
| `schema_version` | Review change contract version |
| `change_id` | Unique reconstructed change identifier |
| `document_id` | Reviewed document identifier |
| `dataset_split` | Development |
| `task_id` | Label Studio task identifier |
| `annotation_id` | Final annotation identifier |
| `selection_category` | Review sampling category |
| `proposal_id` | Original grounded proposal identifier or null |
| `original_region_id` | Original Label Studio region identifier or null |
| `reviewed_region_id` | Final Label Studio region identifier or null |
| `field` | Relevant canonical field name |
| `page_number` | Reviewed PDF page number |
| `image_width` | Original image width |
| `image_height` | Original image height |
| `action` | Accept, reject, correct or add |
| `before` | Original region and proposal information or null |
| `after` | Reviewed region information or null |
| `field_changed` | Field label change indicator or null |
| `value_changed` | Transcription change indicator or null |
| `bbox_changed` | Bounding-box change indicator or null |
| `annotation_created_at` | Available annotation creation timestamp |
| `annotation_updated_at` | Available annotation update timestamp |
| `action_timestamp` | Null when individual action timing is unavailable |
| `record_type` | Retrospective region comparison |
| `matching_method` | Region identity or region presence comparison |

The before and after objects preserve field labels, raw and normalized text, values, pixel bounding boxes and available region provenance.

### Reviewer Action Semantics

| Action | Before | After |
|---|---|---|
| `accept` | Present | Present and unchanged |
| `reject` | Present | Null |
| `correct` | Present | Present and modified |
| `add` | Null | Present |

Original proposal identifiers are retained for accepted, rejected and corrected regions.

Newly added regions have no original proposal identifier.

Bounding-box comparisons use an absolute tolerance of 0.001 pixels to accommodate percentage-coordinate conversion.

### Review Accounting

| Metric | Count |
|---|---:|
| Reviewed documents | 20 |
| Original proposals | 47 |
| Final reviewed fields | 67 |
| Accepted regions | 18 |
| Rejected regions | 24 |
| Corrected regions | 5 |
| Added regions | 44 |
| Total change records | 91 |

The accounting identities are:

```text
Original proposals = accept + reject + correct
47 = 18 + 24 + 5

Reviewed fields = accept + correct + add
67 = 18 + 5 + 44
```

These records reconstruct before-and-after region changes. They are not historical Label Studio click events.

Deleted and recreated regions are counted as reject and add rather than assumed corrections.

Individual action timestamps were unavailable and were not fabricated.

Human review was AI-assisted and restricted to the development subset.

Validation and generation are implemented in:

`src/export_review_changes.py`

Supporting evidence:

[`evidence/label_studio/README.md`](evidence/label_studio/README.md)

## 24. Evaluation Metric Definitions

The original evaluation is occurrence-based and restricted to the first-page annotation scope.

### Text Correctness

A text match requires exact equality after applying the shared field normalization policy, with raw-text fallback when normalization is unavailable.

### Localization Correctness

A localization match requires the correct page and bounding-box intersection over union of at least 0.50.

```text
IoU = intersection_area / union_area
```

### Joint Correctness

A joint match requires both text correctness and localization correctness for the same matched occurrence.

Matching is performed independently for each metric within the same document and field.

### Metric Calculation

```text
Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × Precision × Recall / (Precision + Recall)
```

True positives are matched occurrences.

False positives are unmatched predictions.

False negatives are unmatched ground-truth occurrences.

Micro averages aggregate occurrence counts across selected fields.

Macro averages give equal weight to the five selected fields.

Unscorable localization groups are reported separately. Their exclusion policy is recorded in the evaluation configuration and machine-readable summaries.

### Evaluation Artifacts

The final held-out evaluation is stored in:

`reports/evaluation/test/held_out_evaluation_v1/`

It contains:

- `baseline_summary.json`
- `baseline_matching_details.json`
- `improved_summary.json`
- `improved_matching_details.json`
- `evaluation_manifest.json`

Summary files provide aggregate and per-field metrics, occurrence counts and evaluation coverage.

Matching details provide document-level disagreements and matching information.

The final comparison is stored in:

`reports/comparison/test/held_out_comparison_v1/`

The original held-out evaluation covers 150 invoices and 494 ground-truth field occurrences.

| Metric | Baseline micro F1 | Improved micro F1 |
|---|---:|---:|
| Text | 50.12% | 52.28% |
| Localization | 40.96% | 51.66% |
| Joint | 36.14% | 46.68% |

These metrics do not measure the additional-page extension or document-level aggregation policy.

## 25. Final Submission Artifact Layout

The submission directory contains four groups of JSONL files:

```text
artifacts/submission/
    extractions/
        development_baseline.jsonl
        development_improved.jsonl
        test_baseline.jsonl
        test_improved.jsonl

    grounded_proposals/
        development_baseline.jsonl
        development_improved.jsonl
        test_baseline.jsonl
        test_improved.jsonl

    processing_logs/
        development_baseline.jsonl
        development_improved.jsonl
        test_baseline.jsonl
        test_improved.jsonl

    selection_provenance/
        development_baseline.jsonl
        development_improved.jsonl
        test_baseline.jsonl
        test_improved.jsonl

    source_urls.json
    export_manifest_v1.json
    validation_report_v1.json
```

### Expected Record Counts

| Split and method | Document records | Grounded proposals | Page logs |
|---|---:|---:|---:|
| Development baseline | 200 | 577 | 310 |
| Development improved | 200 | 750 | 310 |
| Test baseline | 150 | 428 | 231 |
| Test improved | 150 | 612 | 231 |
| Total | 700 | 2367 | 1082 |

There are also 700 selection provenance records.

The submission represents 350 unique documents, each processed by both methods.

The 2,367 grounded proposals consist of:

- 1,820 original first-page proposals.
- 547 additional-page proposals.

The 700 document records contain 3,500 selected field slots.

Of these, 1,686 contain extracted values and 1,814 contain null.

These counts describe extraction coverage and output volume, not accuracy.

## 26. Validation and Reproducibility Commands

Commands are executed from the repository root using PowerShell and uv.

### Environment Validation

```powershell
uv sync --locked
uv pip check
```

Tesseract must also be installed and available to the extraction environment.

### Original Prediction Validation

Development baseline:

```powershell
uv run python .\src\validate_predictions.py --split development --method baseline --require-complete .\artifacts\predictions\baseline\development\baseline_dev_v1\predictions.json
```

Development improved:

```powershell
uv run python .\src\validate_predictions.py --split development --method improved --require-complete .\artifacts\predictions\improved\development\field_policy_integrated_dev_v1\predictions.json
```

Held-out baseline:

```powershell
uv run python .\src\validate_predictions.py --split test --method baseline --require-complete .\artifacts\predictions\held_out\held_out_inference_v1\baseline\predictions.json
```

Held-out improved:

```powershell
uv run python .\src\validate_predictions.py --split test --method improved --require-complete .\artifacts\predictions\held_out\held_out_inference_v1\improved\predictions.json
```

### Held-Out Integrity Verification

```powershell
uv run python .\src\held_out_evaluation_guard.py
```

This checks frozen experiment fingerprints and finalized held-out prediction coverage without loading test ground truth.

### Complete Page Coverage Verification

```powershell
uv run python .\src\verify_complete_page_coverage.py
```

This verifies the original and additional-page prediction artifacts without rerunning OCR.

### Submission Export Validation

```powershell
uv run python .\src\validate_submission_exports.py
```

The independent validator checks:

- JSON Schema compliance.
- Complete document and page coverage.
- Unique proposal identifiers.
- Exact source occurrence correspondence.
- Bounding-box and image-dimension consistency.
- Document-level selection provenance.
- Processing log correspondence.
- Source URL mapping.
- Protected input and output fingerprints.

The permanent validation report is:

[`artifacts/submission/validation_report_v1.json`](artifacts/submission/validation_report_v1.json)

### Review Change Validation

```powershell
uv run python .\src\export_review_changes.py
```

The default mode reconstructs and validates the review records without overwriting existing outputs.

### Git Byte-Level Verification

```powershell
uv run python .\src\preserve_protected_bytes.py --verify-head
```

This checks original local SHA256 fingerprints and the corresponding tracked Git blobs.

Untracked protected artifacts are reported separately.

### Regression Tests

```powershell
uv run pytest .\tests -q
```

The most recent full regression run before review change packaging passed 882 tests and 21 subtests.

### Reproduction Considerations

Validation commands require their referenced input artifacts to be available locally.

Original dataset files, rendered images, OCR caches and other large or restricted artifacts may require separate preparation.

Generation commands use explicit write modes and reject existing output locations to prevent accidental overwriting.

The existing historical experiment artifacts must not be deleted or regenerated merely to bypass fingerprint verification.

## 27. Freeze and Integrity Records

The original final extraction pipeline was frozen before first-page held-out inference.

Original final freeze:

`artifacts/freezes/final_pipeline_v1.json`

SHA256:

`5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f`

Original final solution commit:

`50c5bb5`

The frozen split SHA256 is:

`3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`

The additional-page extension was frozen separately:

`artifacts/page_coverage_extension/extension_freeze_v1.json`

SHA256:

`93aca95ff45ea7a7a14077de63a2b894566a69c4efe96eab38e01e838019812a`

The original held-out predictions were finalized before held-out annotation evaluation.

The original prediction files, scoring configuration and evaluation results were not modified during additional-page extraction or submission packaging.

## 28. Final Limitations and Interpretation

The following limitations apply to the final submission:

- Original dataset annotations may contain semantic or localization inconsistencies.
- The original evaluation assumes first-page annotation coordinates.
- Additional-page extraction was completed after the original held-out evaluation.
- Additional-page predictions and document-level aggregation have not been independently scored.
- Complete all-page extraction coverage does not establish complete field recall.
- OCR confidence is not a calibrated probability of extraction correctness.
- Null values do not distinguish confirmed absence from missed or unreadable fields.
- Human review was AI-assisted and performed on a selected development subset.
- Review change records are retrospective comparisons rather than historical interaction logs.
- Source URLs were verified structurally against upstream provenance but not checked for current availability.
- Runtime measurements have different processing scopes.
- Public redistribution of original invoice imagery and related artifacts is subject to applicable permissions and privacy requirements.
- Complete fresh-clone reproducibility depends on the availability of the required local and packaged artifacts.

The original first-page held-out evaluation remains the authoritative reported accuracy experiment. All-page extraction artifacts are provided separately through explicitly identified post-evaluation coverage and submission packaging.
