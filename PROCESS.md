# Project Process and Engineering Decisions

## Project Overview

This project implements a reproducible invoice information extraction pipeline using the Salesforce INV-CDIP dataset.

The objective is to develop a baseline extraction method, implement an improved extraction approach, incorporate human annotation review, and evaluate both methods using a frozen held-out test dataset.

The pipeline is designed to extract structured invoice values together with their corresponding bounding boxes while maintaining consistent data contracts, reproducible experiments and strict separation between development and test data.

## Step 1 — Project Initialization

### Objective

Establish a reproducible Python development environment and an organized repository structure.

### Implementation

The project was initialized using Python 3.11 and the `uv` package manager.

Git was initialized for source control and experiment tracking.

The repository was organized into dedicated directories for source code, dataset files, schemas, reports, predictions, notebooks, evidence and AI-assisted development traces.

### Repository Structure

```text
src/
data/
    pdfs/
    annotations/
    images/
schemas/
artifacts/
    predictions/
reports/
notebooks/
tests/
evidence/
agent_traces/
README.md
PROCESS.md
DATA_CONTRACTS.md
pyproject.toml
uv.lock
.gitignore
```

### Engineering Decisions

- Use `uv` for dependency management and reproducible environments.
- Maintain modular Python scripts instead of placing the entire pipeline in a single notebook.
- Separate configuration, implementation, generated artifacts and evaluation reports.
- Use Git to preserve important implementation milestones.
- Exclude local environments, caches, credentials and raw dataset files from public source control.

### Outcome

The project environment and repository structure were established successfully.

## Step 2 — Dataset Acquisition

### Objective

Acquire the labeled invoice documents and their corresponding annotations required for the extraction assignment.

### Dataset

The project uses the Salesforce INV-CDIP dataset.

Dataset source:

https://github.com/salesforce/inv-cdip

### Implementation

A Windows-compatible download workflow was used to acquire the invoice PDF files.

The acquisition workflow included:

- Reading the source document identifiers.
- Downloading invoice PDFs.
- Retrying unsuccessful download attempts.
- Checking downloaded file validity.
- Preserving the correspondence between invoice documents and annotation files.

The original PDF documents and annotation JSON files were maintained separately.

### Results

| Dataset component | Count |
|---|---:|
| Expected documents | 350 |
| Successfully downloaded PDFs | 350 |
| Annotation JSON files | 350 |
| Failed downloads | 0 |

### Engineering Decisions

Original dataset files are preserved without modification.

Dataset files are maintained locally and excluded from the public repository. Users reproducing the project should obtain the dataset through its original distribution source and follow applicable dataset terms.

### Outcome

All 350 required invoice documents and corresponding annotation files were acquired.

## Step 3 — Dataset Preparation and Validation

### Objective

Convert invoice documents into a consistent image representation and generate the metadata required for extraction, coordinate validation and duplicate analysis.

### Implementation

Dataset preparation was implemented in:

`src/prepare_dataset.py`

PyMuPDF was used to render PDF pages into PNG images at 200 DPI.

The preparation workflow performed the following operations:

- Validate expected document identifiers.
- Check PDF and annotation file availability.
- Render available PDF pages.
- Record page dimensions and page numbers.
- Record image paths and rendering information.
- Calculate SHA-256 checksums for PDF files.
- Identify exact duplicate PDF files.
- Record preparation failures and processing times.

Rendered images follow the naming convention:

```text
data/images/<document_id>/page_001.png
```

Additional pages use sequential page numbers.

### Results

| Preparation statistic | Result |
|---|---:|
| Documents processed | 350 |
| Successfully processed documents | 350 |
| Failed documents | 0 |
| Total rendered pages | 541 |
| Single-page documents | 276 |
| Multi-page documents | 74 |
| Exact duplicate PDF groups | 0 |

### Generated Artifacts

- `artifacts/image_metadata.json`
- `artifacts/exact_duplicate_groups.json`
- `reports/dataset_validation.json`

### Engineering Decisions

All available PDF pages were rendered to preserve document completeness.

Image metadata was generated independently of annotation values.

The original PDFs and annotation files were not modified.

PNG was selected as a lossless image representation suitable for OCR, visual inspection and bounding box processing.

### Outcome

All 350 documents were successfully prepared and validated.

## Step 4 — Duplicate Analysis and Frozen Dataset Split

### Objective

Create a reproducible development and held-out test split while reducing the risk of duplicate-related data leakage.

### Implementation

Dataset splitting and duplicate analysis were implemented in:

- `src/split_dataset.py`
- `src/review_duplicates.py`

The duplicate analysis workflow combined:

1. Exact duplicate detection using SHA-256 checksums.
2. Perceptual image hashing for visually similar document detection.
3. Candidate pair generation using perceptual hash distances.
4. Manual visual review of candidate document pairs.
5. Group-aware dataset splitting.

Perceptual hashing was performed using rendered document pages.

A perceptual hash distance threshold of 5 was used to identify candidate pairs requiring review.

A manual review interface was used to inspect candidate documents and record duplicate decisions.

### Duplicate Analysis Results

| Statistic | Result |
|---|---:|
| Documents analyzed | 350 |
| Document pairs compared | 61,075 |
| Exact duplicate groups | 0 |
| Potential near-duplicate pairs | 43 |
| Manually reviewed candidate pairs | 43 |
| Confirmed duplicate pairs | 0 |
| Unresolved candidate pairs | 0 |

The absence of confirmed duplicate pairs reflects the implemented detection procedure and recorded manual review decisions. It does not establish that every possible near-duplicate relationship has been detected.

### Dataset Splitting Strategy

A deterministic group-aware splitting procedure was used with a fixed random seed of 42.

Candidate splits were compared using document page-count distribution to improve balance between development and test datasets.

The final split was frozen before annotation analysis and extraction experiments.

### Frozen Split Results

| Statistic | Development | Held-out test |
|---|---:|---:|
| Documents | 200 | 150 |
| Rendered pages | 310 | 231 |
| Single-page documents | 159 | 117 |
| Multi-page documents | 41 | 33 |

Additional validation confirmed:

- No document identifier overlap between the two splits.
- No unassigned documents.
- No confirmed duplicate groups crossing the split boundary.
- Exactly 350 assigned documents.

### Generated Artifacts

- `artifacts/perceptual_hashes.json`
- `artifacts/duplicate_candidates.json`
- `artifacts/duplicate_review.json`
- `artifacts/document_groups.json`
- `artifacts/dataset_split.json`
- `reports/split_validation.json`

### Engineering Decisions

The frozen split manifest is treated as the authoritative source of dataset membership.

A SHA-256 checksum is maintained to detect unintended changes to the split.

Annotation values were not used to construct the split.

Page-count distribution was used as a balancing criterion. Vendor distribution and scan-quality distribution were not independently verified.

### Outcome

A reproducible split containing 200 development documents and 150 held-out test documents was established.

## Step 5 — Development Annotation Analysis and Data Contracts

### Objective

Analyze development annotations, investigate annotation quality, finalize extraction fields and establish consistent data contracts before implementing extraction methods.

### 5.1 Development Annotation Analysis

Development annotation analysis was implemented in:

`src/analyze_annotations.py`

Only the 200 development documents were inspected.

The analysis examined:

- Original annotation labels.
- Canonical field mappings.
- Field occurrence counts.
- Document-level field coverage.
- Annotation coordinate validity.
- Image dimension consistency.
- Repeated fields.
- Annotation parsing errors.

A total of 709 original field annotations were identified.

### 5.2 Field Selection

Five extraction fields were selected based on development annotation coverage.

| Canonical field | Documents | Coverage |
|---|---:|---:|
| invoice_date | 196 | 98% |
| invoice_number | 190 | 95% |
| total_amount | 116 | 58% |
| amount_due | 94 | 47% |
| purchase_order | 44 | 22% |

The selected fields account for 641 of the 709 original development annotations, corresponding to approximately 90.41% annotation coverage.

The remaining fields, total tax and due date, were excluded from the initial extraction scope.

Field selection was based exclusively on development data.

These coverage statistics describe the original dataset annotations and do not represent extraction accuracy.

### 5.3 Annotation Alignment Verification

Annotation alignment verification was implemented in:

`src/verify_annotations.py`

Annotation overlays were generated to inspect the relationship between original bounding boxes and rendered invoice images.

An initial sample of ten development documents was inspected.

Additional inspection was performed for documents with image dimension mismatches.

Eleven unique development documents were visually reviewed in total.

The inspected samples supported the selected coordinate transformation approach.

Full dataset annotation alignment was not independently verified.

### 5.4 Annotation Quality Investigation

Additional annotation quality checks were implemented in:

- `src/inspect_annotation_issues.py`
- `src/audit_annotation_quality.py`

The development annotation analysis identified:

| Annotation quality statistic | Count |
|---|---:|
| Original annotations | 709 |
| Invalid bounding boxes | 20 |
| Image dimension mismatches | 2 |
| Repeated-field cases | 1 |
| Annotation parsing errors | 0 |
| Heuristic quality flags | 8 |
| Manually confirmed semantic annotation errors | 1 |

Both image dimension mismatches involved a one-pixel width difference between the original annotation coordinate space and rendered page images.

Independent horizontal and vertical scaling was visually inspected for the affected documents.

The heuristic quality flags were treated as potential issues rather than automatically confirmed errors.

One semantic annotation error was manually confirmed, demonstrating that original dataset labels may occasionally contain incorrect field assignments.

Original dataset annotations were not modified.

Detailed issue records and annotation overlays are maintained locally where they contain original invoice information.

### 5.5 Final Field Configuration

Field selection was finalized using:

`src/finalize_fields.py`

The authoritative field configuration is stored in:

`schemas/field_config.json`

The configuration defines:

- Selected canonical fields.
- Original label mappings.
- Field descriptions.
- Data types.
- Key aliases.
- Extraction policies.

Missing fields are permitted.

Multiple occurrences of the same field are supported.

The extraction system must not invent missing values or derive missing annotated fields through unsupported arithmetic assumptions.

Total amount and amount due remain separate semantic fields.

### 5.6 Prediction Data Contract

The prediction schema is maintained in:

`schemas/prediction.schema.json`

A shared prediction format was established for baseline extraction, improved extraction and human-reviewed development results.

Each prediction record includes:

- Schema version.
- Document identifier.
- Dataset split.
- Extraction method.
- Processing status.
- Processing time.
- Processed page numbers.
- Extracted fields.
- Processing errors.

Each extracted field includes:

- Canonical field name.
- Raw extracted text.
- Normalized text.
- Page number.
- Value bounding box.
- Confidence value, when available.

The bounding box representation uses XYXY coordinates in rendered image pixels with a top-left origin.

Missing fields are omitted rather than represented using invented values.

### 5.7 Text Normalization

Text normalization was implemented in:

`src/normalize_fields.py`

The normalization module provides consistent comparison behavior for invoice dates, monetary amounts and document identifiers.

The normalization approach includes:

- Whitespace cleanup.
- Monetary formatting normalization.
- Decimal-based amount comparison.
- Date normalization to ISO format where parsing succeeds.
- Preservation of identifier leading zeros.
- Consistent identifier case handling.
- Cleaned raw-text fallback for unsupported formats.

Raw extracted text is preserved independently of normalized values.

The normalization rules use explicit assumptions for ambiguous dates and monetary formatting. These assumptions are documented in `DATA_CONTRACTS.md`.

### 5.8 Prediction Validation

Prediction validation was implemented in:

`src/validate_predictions.py`

The validator checks:

- JSON Schema compliance.
- Frozen dataset split integrity.
- Document membership.
- Selected field membership.
- Image metadata consistency.
- Bounding box ordering and boundaries.
- Page number validity.
- Confidence range.
- Duplicate predictions.
- Complete dataset coverage when required.

Failed processing records are retained rather than silently discarded.

### 5.9 Automated Testing

Automated tests were implemented in:

`tests/test_data_contracts.py`

The tests cover normalization and prediction contract validation.

| Test category | Passed |
|---|---:|
| Normalization tests | 12 |
| Prediction contract tests | 12 |
| Total tests | 24 |
| Failed tests | 0 |

All 24 automated tests passed successfully.

Testing evidence is stored in:

`reports/data_contract_tests.txt`

These tests establish selected data contract behaviors. They do not measure actual invoice extraction accuracy or provide exhaustive input coverage.

### 5.10 Evaluation Configuration

The evaluation configuration is maintained in:

`schemas/evaluation_config.json`

Evaluation policies were defined before extraction experiments.

Three correctness categories will be evaluated independently:

1. Text extraction correctness.
2. Bounding box localization correctness.
3. Joint text and localization correctness.

Text correctness uses normalized exact matching with cleaned raw-text fallback.

Localization correctness requires matching page numbers and an Intersection over Union threshold of 0.50.

Joint correctness requires both text and localization correctness.

Matching is one-to-one within the same document and canonical field, maximizing valid matches independently for each metric.

The planned evaluation reports include:

- Precision.
- Recall.
- F1 score.
- Per-field metrics.
- Micro-averaged metrics.
- Macro-averaged metrics.
- Ground-truth and prediction support.
- Document failure rates.
- Processing time statistics.

All selected fields are included in macro averaging. Zero-denominator metric cases return zero with support reported explicitly.

Unscorable ground-truth bounding boxes are retained for text evaluation. Affected document-field groups are excluded from localization and joint evaluation, with exclusion counts reported explicitly.

Both extraction methods will use the same first-page extraction scope.

These evaluation policies have been configured but must still be implemented and enforced by the evaluation pipeline.

### 5.11 Data Contracts Documentation

The shared data representation and evaluation conventions are documented in:

`DATA_CONTRACTS.md`

This document describes the dataset layout, selected fields, annotation representation, coordinate system, prediction contract, normalization, validation, human review and evaluation policies.

### 5.12 Development and Test Separation

Development annotations were used for field selection, annotation quality investigation and data contract development.

Held-out test annotations were not inspected during these activities.

The frozen split checksum was verified and remained unchanged.

Original annotations were preserved without modification.

The final extraction approach must be frozen before held-out test inference.

Both extraction methods must generate complete prediction records for all 150 held-out documents before test annotations are opened for evaluation.

### 5.13 Generated Reports

The development analysis and validation workflow produced:

- `reports/development_annotation_analysis.json`
- `reports/annotation_alignment.json`
- `reports/annotation_dimension_issues.json`
- `reports/manual_alignment_review.json`
- `reports/annotation_quality_audit.json`
- `reports/confirmed_annotation_issues.json`
- `reports/field_selection.json`
- `reports/data_contract_tests.txt`

Reports containing original invoice information are retained locally unless appropriately sanitized and permitted for redistribution.

### Outcome

The extraction fields, prediction schema, normalization rules, validation requirements and evaluation configuration have been established.

All 24 automated data contract tests passed.

The project is ready to proceed to baseline extraction implementation following final repository verification.

## Data Privacy and Responsible Repository Publication

The project separates reproducible implementation artifacts from original invoice content.

The following information must not be published without appropriate review and authorization:

- Original invoice PDFs.
- Original annotation JSON files.
- Rendered invoice images.
- Invoice numbers, purchase order numbers and other original extracted values.
- Names, addresses, contact details and financial account information appearing in source documents.
- Annotation overlays containing original invoice content.
- Detailed reports containing unsanitized invoice information.
- Credentials, access tokens and API keys.
- Personal computer paths and environment-specific information.

Public repository documentation should use aggregate statistics, synthetic examples and sanitized evidence wherever possible.

Dataset redistribution must comply with the applicable source dataset terms.

Generated predictions and human review artifacts must also be inspected before publication.

## AI-Assisted Development

AI assistance was used during implementation planning, code development, debugging, validation design and documentation.

Generated suggestions were incorporated into the local development workflow and checked through execution, automated tests and manual inspection where applicable.

AI-generated suggestions are not treated as independently verified experimental results.

Actual implementation results are based on executed scripts, generated reports and recorded manual review decisions.

Relevant development traces should be retained in a sanitized form without exposing credentials, personal information or original invoice content.

## Known Limitations

- Near-duplicate detection is limited by perceptual hashing and manual review coverage.
- Vendor and scan-quality distributions were not independently verified during dataset splitting.
- Original annotations may contain semantic and localization errors.
- Visual alignment verification covers a development sample rather than the complete dataset.
- First-page extraction is an explicit implementation assumption.
- Date and monetary normalization rely on documented formatting assumptions.
- Automated contract tests do not establish extraction accuracy.
- Evaluation policies require implementation in the subsequent evaluator.
- No baseline or improved extraction performance results are available at this stage.


## Step 6 — Baseline OCR, Extraction and Evaluation

### Objective

Establish a reproducible OCR-based invoice extraction baseline before implementing an improved extraction method.

### Implementation

- Used the frozen dataset split of 200 development documents and 150 held-out test documents.
- Generated OCR results with word-level text, confidence scores and bounding boxes.
- Cached OCR outputs to support reproducible experiments without unnecessary OCR execution.
- Implemented rule-based extraction for the five target invoice fields.
- Evaluated text accuracy, bounding-box localization and joint extraction performance.
- Conducted development-only failure analysis.
- Generated visual evidence containing ground-truth boxes, predicted boxes and OCR tokens.
- Completed an AI-assisted root-cause review of 24 selected failure cases across 16 unique documents.

### Baseline Performance

Development dataset: 200 invoices.

| Metric | Micro F1 |
|---|---:|
| Text extraction | 49.21% |
| Bounding-box localization | 38.95% |
| Joint text and localization | 33.30% |

### Failure Analysis

| Root cause | Selected cases |
|---|---:|
| Bounding-box coverage error | 5 |
| Normalization difference | 5 |
| Wrong field association | 5 |
| OCR character error | 3 |
| Ambiguous document | 2 |
| OCR missed value | 2 |
| Unknown | 2 |
| Total | 24 |

The expected value was reported as fully available in OCR for 13 cases, partially available for 4 cases, unavailable for 2 cases and uncertain for 5 cases.

### Proposed Improvements

**Priority 1**

- Improve spatial association between field labels and candidate values.
- Improve candidate selection and ranking.
- Refine bounding-box construction using relevant OCR tokens.
- Align text normalization with the frozen evaluation contract.

**Priority 2**

- Investigate OCR character recognition errors.
- Investigate missing OCR values.
- Improve extraction diagnostics for unresolved failure mechanisms.

**Priority 3**

- Document annotation and document ambiguity without modifying the original ground truth.

### AI Assistance and Limitations

The selected failure cases were analyzed using AI-assisted review. All 24 review records passed structural and compatibility validation. No independent human verification was recorded.

The root-cause classifications are diagnostic hypotheses rather than independently confirmed findings. The selected cases are not a representative statistical sample of all development failures.

The original AI-assisted review, category mappings, review provenance and initial review backup were preserved.

### Reproducibility and Integrity

- Baseline predictions preserved.
- Frozen dataset split checksum verified.
- Frozen field configuration checksum verified.
- Review and provenance checksums verified.
- No OCR rerun during failure analysis.
- No held-out test annotations accessed during failure analysis.
- Private evidence and prediction artifacts excluded from Git.

### Outcome

The baseline implementation and development failure analysis are complete. The next phase will implement and evaluate an improved extraction method using the same development dataset and evaluation contract.

## Remaining Implementation Stages

| Step | Planned activity | Status |
| 7 | Improved extraction approach | Pending |
| 8 | Human annotation review using Label Studio | Pending |
| 9 | Freeze final extraction approach | Pending |
| 10 | Complete held-out test inference | Pending |
| 11 | Evaluation and error analysis | Pending |
| 12 | Final documentation and repository preparation | Pending |
| 13 | Demonstration recording | Pending |

This process document will be updated as each implementation stage is completed. Planned activities will not be represented as completed experiments until execution results are available.