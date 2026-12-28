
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
