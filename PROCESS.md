# Project Process and Engineering Decisions

## Project Overview

This project implements a reproducible invoice information extraction pipeline using the Salesforce INV-CDIP dataset.

The objective is to develop a baseline extraction method, implement an improved extraction approach, incorporate human annotation review, and evaluate both methods using a frozen held-out test dataset.

The pipeline is designed to extract structured invoice values together with their corresponding bounding boxes while maintaining consistent data contracts, reproducible experiments and strict separation between development and test data.

## Step 1 â€” Project Initialization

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

## Step 2 â€” Dataset Acquisition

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

## Step 3 â€” Dataset Preparation and Validation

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

## Step 4 â€” Duplicate Analysis and Frozen Dataset Split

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

## Step 5 â€” Development Annotation Analysis and Data Contracts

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


## Step 6 â€” Baseline OCR, Extraction and Evaluation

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

## Step 7 â€” Improved Extraction Approach

### 7.1 Objective

Improve the baseline invoice extraction system using enhanced OCR, spatially aware candidate generation, candidate scoring, bounding-box refinement and field-specific extraction policies.

The improved approach was developed and evaluated exclusively on the frozen 200-document development split. The 150-document held-out test split remained isolated.

### 7.2 Baseline observations

The baseline achieved the following development micro-average F1 scores:

- Text extraction: 49.21%.
- Bounding-box localization: 38.95%.
- Joint text and localization: 33.30%.

Baseline failure analysis identified OCR recognition errors, missed text, incorrect field associations, normalization differences, bounding-box coverage errors and annotation ambiguity.

The failure analysis informed the improved architecture without modifying the original annotations or evaluation policy.

### 7.3 Improved extraction architecture

The improved system consists of the following components:

| Component | Implementation |
|---|---|
| Image preprocessing | `src/image_preprocessing.py` |
| Enhanced OCR | `src/enhanced_ocr.py` |
| Spatial candidate generation | `src/spatial_candidates.py` |
| Candidate scoring and selection | `src/candidate_scoring.py` |
| Bounding-box refinement | `src/bbox_refinement.py` |
| Integrated extraction | `src/improved_extractor.py` |
| Development batch execution | `src/run_improved.py` |

The architecture preserves original image dimensions, supports multiple field occurrences, retains missing fields as missing and validates predictions against the existing prediction schema.

### 7.4 Image preprocessing experiments

Eight preprocessing methods were implemented:

- Original image.
- Grayscale.
- Autocontrast.
- Median denoising.
- Local contrast enhancement.
- Otsu thresholding.
- Adaptive thresholding.
- Sharpening.

Preprocessing preserved the original image coordinate system.

Four development invoices were used for initial visual and OCR experiments. The experiments demonstrated that preprocessing does not consistently improve recognition and should not be applied indiscriminately.

### 7.5 Enhanced OCR experiments

The enhanced OCR engine evaluated seven OCR configurations, including the original control configuration, contrast enhancement, thresholding, sharpening, sparse-text segmentation and uniform-text segmentation.

Initial experiments covered four development documents and 28 OCR configurations.

The original OCR cache was preserved. Sparse-text OCR using Tesseract PSM 11 was selected as the most useful additional recognition source for subsequent development experiments.

### 7.6 Spatial candidate generation

Spatial candidate generation improved field extraction by incorporating OCR token geometry, reconstructed rows, label-value relationships and candidates originating from different OCR sources.

The implementation preserves distinct field occurrences and rejects invalid OCR geometry and incompatible document identities.

### 7.7 Candidate scoring and selection

Candidate scoring combines baseline extraction evidence, OCR confidence, label specificity, spatial relationships and agreement across recognition sources.

The selection process includes duplicate handling, conflicting candidate resolution, penalties for weak candidates and ambiguity diagnostics.

Candidate accounting is validated throughout the extraction pipeline.

### 7.8 Bounding-box refinement

Bounding-box refinement uses OCR token geometry to improve predicted field boundaries.

The implementation includes:

- Source-specific token unions.
- Adaptive horizontal and vertical padding.
- Maximum padding limits.
- Image boundary clipping.
- Neighboring word protection.
- Conditional inclusion of adjacent currency symbols.
- Preservation of normalized field values.

The refinement process does not modify the original invoice image or original OCR cache.

### 7.9 Integrated improved pipeline

The improved extraction components were integrated into a unified development pipeline.

The pipeline supports the following OCR modes:

- `all`
- `control`
- `contrast`
- `sparse_text`
- `field_policy`

The pipeline supports configurable bounding-box refinement, prediction schema validation, complete document coverage checks, per-document diagnostics and atomic artifact publication.

The original baseline extraction implementation remains unchanged.

### 7.10 Full improved development execution

The initial full improved pipeline processed all 200 development invoices successfully.

| Measure | Result |
|---|---:|
| Successful documents | 200 |
| Partial documents | 0 |
| Failed documents | 0 |
| Predicted fields | 629 |
| Generated candidates | 1780 |
| Selected candidates | 629 |
| Rejected candidates | 1151 |
| Baseline OCR cache hits | 200 |
| Additional OCR executions | 400 |
| Total recorded processing time | 235.821 seconds |

Prediction run: `improved_dev_v1`.

Evaluation run: `improved_eval_v1`.

### 7.11 Initial improved evaluation

| Micro-average F1 | Baseline | Full improved |
|---|---:|---:|
| Text | 49.21% | 50.71% |
| Localization | 38.95% | 49.40% |
| Joint | 33.30% | 43.67% |

The initial improved pipeline increased aggregate F1 but reduced text precision and introduced additional false-positive purchase order predictions.

These regressions motivated further development-only ablation experiments.

### 7.12 Development ablation study

Eight configurations were evaluated under the same development evaluation policy.

| Configuration | Text F1 | Localization F1 | Joint F1 | Processing seconds |
|---|---:|---:|---:|---:|
| Baseline | 49.21% | 38.95% | 33.30% | 0.616 |
| Control only | 48.28% | 46.78% | 41.22% | 17.384 |
| Control + contrast | 48.54% | 47.05% | 41.49% | 110.200 |
| Control + sparse | 50.71% | 49.40% | 43.67% | 126.146 |
| Full improved | 50.71% | 49.40% | 43.67% | 235.821 |
| Full without bounding-box refinement | 50.71% | 39.36% | 34.74% | 218.004 |
| Offline field policy | 52.17% | 50.46% | 44.81% | Not measured |
| Integrated field policy | 52.17% | 50.46% | 44.81% | 132.572 |

Key findings:

1. Bounding-box refinement increased joint F1 by approximately 8.93 percentage points in the full improved configuration.
2. Contrast OCR provided no additional aggregate metric improvement when sparse OCR was already included.
3. Sparse OCR and full improved extraction achieved identical aggregate and per-field evaluation metrics, although their individual predictions were not completely identical.
4. Field-specific extraction improved the aggregate accuracy-runtime trade-off.
5. Purchase order extraction remained challenging.

The ablation study was consolidated using `src/report_ablation.py`.

Ablation run: `ablation_dev_v1`.

The generated report contains eight aggregate configuration rows and 120 per-field metric rows.

### 7.13 Field-specific extraction optimization

The offline field-policy experiment combined existing development predictions using the following policy:

| Field | Selected extraction branch |
|---|---|
| Invoice date | Control + sparse OCR |
| Invoice number | Control + sparse OCR |
| Total amount | Control OCR |
| Amount due | Control OCR |
| Purchase order | Control OCR |

The offline experiment was implemented in `src/experiment_field_policy.py`.

The selected policy was subsequently integrated into the actual extraction pipeline and executed across all 200 development documents.

The integrated pipeline reproduced the offline experiment's prediction fields and evaluation metrics across the complete development split.

The offline experiment did not provide a valid production runtime measurement. Runtime measurements were obtained separately from the integrated pipeline.

### 7.14 Selected development candidate

The selected candidate is the integrated field-policy pipeline with bounding-box refinement enabled.

Prediction run: `field_policy_integrated_dev_v1`.

Evaluation run: `field_policy_integrated_eval_v1`.

Comparison run: `integrated_policy_comparison_v1`.

#### Operational results

| Measure | Result |
|---|---:|
| Development documents | 200 |
| Successful documents | 200 |
| Partial documents | 0 |
| Failed documents | 0 |
| Predicted fields | 578 |
| Retained-family candidates | 927 |
| Selected candidates | 578 |
| Rejected candidates | 349 |
| Changed bounding boxes | 560 |
| Baseline cache hits | 200 |
| Sparse OCR executions | 200 |
| Contrast OCR executions | 0 |
| Total recorded processing time | 132.572 seconds |
| Mean recorded processing time | 0.663 seconds |

#### Predicted field distribution

| Field | Predictions |
|---|---:|
| Invoice date | 151 |
| Invoice number | 195 |
| Total amount | 86 |
| Amount due | 44 |
| Purchase order | 102 |
| Total | 578 |

#### Final development evaluation

| Micro-average metric | Baseline | Integrated field policy |
|---|---:|---:|
| Text precision | 60.78% | 55.02% |
| Text recall | 41.34% | 49.61% |
| Text F1 | 49.21% | 52.17% |
| Localization precision | 48.25% | 53.24% |
| Localization recall | 32.65% | 47.95% |
| Localization F1 | 38.95% | 50.46% |
| Joint precision | 41.26% | 47.29% |
| Joint recall | 27.92% | 42.59% |
| Joint F1 | 33.30% | 44.81% |

The selected pipeline improved joint micro-average F1 by approximately 11.51 percentage points.

Recorded processing time decreased by 43.78% relative to the full improved pipeline. Additional OCR executions decreased from 400 to 200.

These runtime measurements represent the recorded development processing conditions and are not cold-start end-to-end OCR benchmarks.

#### Per-field joint F1

| Field | Baseline | Integrated field policy |
|---|---:|---:|
| Invoice date | 48.18% | 60.47% |
| Invoice number | 36.59% | 54.21% |
| Total amount | 20.11% | 30.15% |
| Amount due | 27.07% | 35.29% |
| Purchase order | 13.33% | 12.33% |

Four of the five selected fields improved in joint F1. Purchase order text and joint F1 regressed relative to the baseline.

### 7.15 Automated testing and validation

The improved implementation introduced tests covering:

- Image preprocessing.
- Enhanced OCR.
- Spatial candidate generation.
- Candidate scoring.
- Bounding-box refinement.
- Integrated extraction.
- Development batch execution.
- Field-policy integration.

The complete regression suite passed all 474 automated tests.

Dependency lock validation and installed package compatibility checks passed.

The original baseline extractor, OCR engine, normalization implementation, ground-truth loader, evaluation implementation and schemas remained unchanged.

### 7.16 Reproducibility and development freeze

The selected development candidate was frozen using `src/freeze_development_candidate.py`.

Freeze ID: `development_candidate_v1`.

Freeze type: `development_candidate`.

Selected OCR mode: `field_policy`.

Manifest location:

`artifacts/freezes/development_candidate_v1.json`

Manifest SHA256:

`96D3AE5B24E996B83FB03909552DA415B0A2BBDB67120F4DA03C5925E8520E0C`

Dataset split SHA256:

`3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`

Field configuration SHA256:

`3df82ae63c0a85697bd962898953b0475b33a5e38f2df24489e82afded972a37`

The freeze records the complete selected configuration, development evaluation metrics, input artifact fingerprints, 56 source/configuration fingerprints and 200 baseline OCR cache fingerprints.

Freeze validation passed.

The development freeze is not the final held-out test freeze.

### 7.17 Reproduction commands

Run the selected development configuration:

```powershell
uv run python .\src\run_improved.py --run-id field_policy_integrated_dev_v1 --all-development --ocr-mode field_policy
```

Evaluate the selected configuration:

```powershell
uv run python .\src\evaluate_predictions.py --split development --method improved --run-id field_policy_integrated_eval_v1 ".\artifacts\predictions\improved\development\field_policy_integrated_dev_v1\predictions.json"
```

Generate the baseline comparison:

```powershell
uv run python .\src\compare_methods.py --baseline-run-id baseline_eval_v1 --improved-run-id field_policy_integrated_eval_v1 --run-id integrated_policy_comparison_v1
```

Generate the ablation report:

```powershell
uv run python .\src\report_ablation.py --run-id ablation_dev_v1
```

Create the development freeze:

```powershell
uv run python .\src\freeze_development_candidate.py --run-id development_candidate_v1
```

Run automated tests:

```powershell
uv run python -m unittest discover -s tests -v
```

Existing run IDs are protected against accidental overwriting. Reproduction should use a clean artifact workspace or appropriate new run IDs where supported.

### 7.18 Data isolation and artifact protection

All extraction optimization and configuration selection were performed using development documents only.

The 150 held-out test documents were not used for extraction tuning or evaluation.

The original annotations, frozen dataset split, selected field configuration and evaluation policy were preserved.

Raw predictions, OCR caches, private evaluation reports, diagnostic artifacts and freeze manifests remain excluded from Git.

### 7.19 Limitations

- Development results do not establish held-out generalization.
- Text precision decreased relative to the baseline.
- Purchase order extraction remains weak.
- Independent extraction branch merging may introduce cross-field conflicts.
- Seven document-field groups were excluded from localization and joint evaluation because of unresolved annotation dimension mismatches.
- Recorded processing times are not directly comparable to cold-start baseline OCR timings.
- Human annotation review remains pending.
- The reporting and freeze scripts passed actual execution checks but do not yet have dedicated automated test suites.
- The final held-out inference implementation and final freeze remain pending.

### 7.20 Completion status

Step 7 implementation, development evaluation, ablation experiments, configuration selection and development candidate freeze have been completed.

The next stage is human annotation review using Label Studio, followed by final extraction freeze and held-out test inference.

## Step 8 â€” Human-in-the-Loop Annotation Review

### 8.1 Objective

The objective of this stage was to implement a human-in-the-loop invoice extraction workflow using Label Studio and quantify the effect of human corrections on automated extraction quality.

Human review was restricted to development documents. The original dataset annotations and held-out test partition were preserved.

### 8.2 Label Studio Environment

Label Studio 1.23.2 was installed in an isolated environment using uv tool.

A compatibility issue involving sentry-sdk 3.x was resolved by restricting sentry-sdk to versions greater than or equal to 2 and below 3.

The Label Studio server was configured to listen on localhost (127.0.0.1:8080), with local image serving restricted to the designated review image directory.

Label Studio was not added as a runtime dependency of the extraction pipeline.

### 8.3 Development Review Subset

A deterministic 20-document development subset was selected using five selection categories:

| Selection category | Documents |
|---|---:|
| Low-confidence predictions | 4 |
| Sparse predictions | 4 |
| Purchase-order predictions | 4 |
| Ambiguous candidates | 4 |
| Random development documents | 4 |
| Total | 20 |

The selected documents were unique and belonged exclusively to the development partition.

The review manifest recorded document identifiers, selection categories, image dimensions, image fingerprints and machine prediction counts.

Original page images were copied without resizing or coordinate transformations.

The subset was intentionally targeted toward extraction difficulties and is not representative of the complete dataset.

### 8.4 Labeling Interface and Machine Predictions

A Label Studio project was created for invoice field review.

The labeling interface supported bounding-box annotations and associated text transcription for the five selected fields:

- invoice_date
- invoice_number
- total_amount
- amount_due
- purchase_order

Machine predictions were converted into Label Studio-compatible rectangle and transcription regions.

The frozen integrated field-policy development predictions were used as the machine prediction source.

The selected subset contained 47 automated field predictions across 20 documents. Sixteen documents contained machine predictions and four contained no machine predictions.

### 8.5 Human Review

All 20 selected documents were reviewed through the Label Studio interface.

Review activities included:

- Correcting incorrect field labels.
- Correcting transcription errors.
- Adjusting inaccurate bounding boxes.
- Removing irrelevant predictions.
- Adding missing visible fields.
- Reviewing documents with no automated predictions.

The review was performed manually with AI assistance. It was not an independently blinded annotation study.

The original dataset annotations were not replaced by the reviewed predictions.

### 8.6 Annotation Export and Conversion

The completed Label Studio annotations were exported in standard JSON format.

The export contained 20 annotated tasks with 67 field regions and their associated transcriptions.

Export SHA-256:

3029c07b0f5bf03051e8ebbf212b64f247ed843c43ee66b37e39d4890718ab0e

The conversion implementation validated task identities, development membership, region pairing, image dimensions, image fingerprints and bounding-box coordinates.

Label Studio percentage coordinates were converted to original image pixel coordinates.

Reviewed values were normalized using the existing frozen normalization implementation.

Human-reviewed predictions used the same prediction schema as the automated extraction methods, with method set to human_reviewed and confidence set to null.

The conversion produced 20 successful document records and 67 field predictions.

| Field | Reviewed occurrences |
|---|---:|
| invoice_date | 19 |
| invoice_number | 18 |
| total_amount | 12 |
| amount_due | 9 |
| purchase_order | 9 |
| Total | 67 |

The reviewed prediction count increased from 47 to 67. This represents a net increase of 20 field occurrences, not an independent accuracy measurement.

The recorded total annotation lead time was 4336.61 seconds, approximately 72 minutes and 17 seconds. This is not necessarily equivalent to active editing time.

### 8.7 Independent Validation

The converted predictions were independently checked for:

- Exact document coverage.
- Unique document identifiers.
- Development-only membership.
- Manifest and provenance consistency.
- Original image fingerprint consistency.
- Image dimension consistency.
- Valid bounding-box coordinates.
- Prediction schema compliance.
- Field-count reconciliation.
- Protected input integrity.

All validation checks passed.

### 8.8 Fair Subset Evaluation

A dedicated subset evaluator was implemented to evaluate baseline, improved and human-reviewed predictions on exactly the same 20 development documents.

The existing frozen metric functions, normalization implementation and evaluation policy were reused.

The original dataset annotations served as the evaluation reference for all three methods.

The evaluation included 62 original ground-truth field occurrences.

The localization IoU threshold remained 0.5. Matching remained one-to-one, and all five selected fields were included in macro averaging.

The remaining 180 development documents were excluded from this subset evaluation rather than treated as missing predictions.

### 8.9 Aggregate Evaluation Results

| Metric | Baseline | Improved | Human reviewed |
|---|---:|---:|---:|
| Text micro precision | 60.00% | 42.55% | 79.10% |
| Text micro recall | 29.03% | 32.26% | 85.48% |
| Text micro F1 | 39.13% | 36.70% | 82.17% |
| Text macro F1 | 34.76% | 33.54% | 79.37% |
| Localization micro precision | 53.33% | 44.68% | 83.58% |
| Localization micro recall | 25.81% | 33.87% | 90.32% |
| Localization micro F1 | 34.78% | 38.53% | 86.82% |
| Localization macro F1 | 26.53% | 31.04% | 84.43% |
| Joint micro precision | 46.67% | 40.43% | 76.12% |
| Joint micro recall | 22.58% | 30.65% | 82.26% |
| Joint micro F1 | 30.43% | 34.86% | 79.07% |
| Joint macro F1 | 23.33% | 28.54% | 76.00% |

Relative to the improved automated method, human review increased text micro F1 by 45.47 percentage points, localization micro F1 by 48.29 percentage points and joint micro F1 by 44.21 percentage points.

### 8.10 Per-Field Joint F1

| Field | Baseline | Improved | Human reviewed |
|---|---:|---:|---:|
| invoice_date | 50.00% | 48.28% | 94.74% |
| invoice_number | 40.00% | 43.75% | 74.29% |
| total_amount | 0.00% | 26.67% | 81.82% |
| amount_due | 0.00% | 0.00% | 62.50% |
| purchase_order | 26.67% | 24.00% | 66.67% |

Human review improved joint F1 for all five selected fields.

### 8.11 Error Reduction

| Metric | Improved TP | Reviewed TP | Improved FP | Reviewed FP | Improved FN | Reviewed FN |
|---|---:|---:|---:|---:|---:|---:|
| Text | 20 | 53 | 27 | 14 | 42 | 9 |
| Localization | 21 | 56 | 26 | 11 | 41 | 6 |
| Joint | 19 | 51 | 28 | 16 | 43 | 11 |

Joint false positives decreased by 42.86%, and joint false negatives decreased by 74.42%.

Field counts increased in 14 documents, decreased in three documents and remained unchanged in three documents.

All four documents with previously empty automated predictions received reviewed fields.

### 8.12 Regression Analysis

The improved automated method improved 11 of 18 aggregate metrics relative to the baseline on the targeted subset, while seven metrics regressed.

In particular, text micro F1 decreased from 39.13% to 36.70%.

Human review improved all 18 aggregate metrics relative to the improved automated method.

Of the 45 per-field precision, recall and F1 comparisons, 44 improved and one regressed.

The remaining regression was amount_due text precision, which decreased from 100.00% to 55.56%. The automated method produced one correct prediction, while human review produced five correct and four incorrect predictions against the original annotations.

These disagreements were retained rather than removed from evaluation.

### 8.13 Reproducible Implementation

The following scripts support the human review workflow:

- src/select_review_documents.py
- src/prepare_label_studio_tasks.py
- src/convert_label_studio_annotations.py
- src/evaluate_review_subset.py
- src/compare_human_review.py

Dedicated subset evaluation and comparison tests were implemented.

Pytest was added as a development-only dependency to support the new tests.

The complete test suite passed 528 tests and 21 additional subtests at the conclusion of the comparison stage.

Independent evaluation verification passed nine aggregate metric groups, 45 per-field metric groups and 45 fingerprint checks.

### 8.14 Generated Artifacts

Review manifest:

`artifacts/label_studio/imports/review_manifest_v1.json`

Human annotation export:

`artifacts/label_studio/exports/human_review_export_v1.json`

Converted reviewed predictions:

`artifacts/label_studio/reviewed/human_review_dev_v1/`

Subset evaluation:

`reports/human_review/subset_evaluation_v1/`

Three-method comparison:

`reports/human_review/human_review_comparison_v1/`

The comparison directory contains aggregate comparison, per-field comparison, error analysis, document comparison, structured JSON results and a Markdown report.

All generated evaluation and comparison artifacts were verified and protected from accidental Git staging.

### 8.15 Limitations and Final Decision

The human review subset is small and intentionally targeted toward challenging documents. Its results should not be generalized to the entire development or held-out test population.

Human corrections were AI-assisted and were not independently blinded.

Disagreements with original annotations may reflect review errors, transcription differences, semantic ambiguity or annotation limitations.

Human-reviewed performance is not equivalent to automated inference performance.

No model training or additional OCR tuning was performed during this stage.

The integrated field-policy extraction approach selected in Step 7 remains the automated candidate for final freezing.

Human-reviewed predictions will not be substituted for automated predictions during held-out evaluation.

The held-out test annotations were not accessed during Step 8.

The human review workflow and comparison stage are complete. Final repository verification and the final automated extraction freeze follow in subsequent steps.

### 8.16 Final Integrity and Dependency Reconciliation

The development candidate freeze was independently revalidated after completing the human review workflow.

All 263 recorded fingerprints were checked:

- 56 source and configuration fingerprints.
- 7 input artifact fingerprints.
- 200 baseline OCR cache fingerprints.

A total of 261 fingerprints remained unchanged.

The only two expected changes were pyproject.toml and uv.lock, resulting from the addition of pytest as a development-only dependency.

No unexpected fingerprint changes or missing files were detected.

The original development candidate freeze was preserved without modification.

The automated extraction implementation, dataset partition, field configuration, normalization policy, evaluation metrics and baseline OCR cache remained unchanged.

Dependency compatibility and lock consistency checks passed.

The complete test suite passed 528 tests and 21 additional subtests.

The Label Studio configuration and review guidelines were retained as reproducible implementation artifacts.

The integrated field-policy extraction approach remains selected for the final automated extraction freeze.



## Step 9 â€” Final Pipeline Freeze and Held-Out Inference Preparation

### 9.1 Objective

Prepare and freeze the selected improved invoice extraction
pipeline before accessing the held-out test partition.

The objective was to preserve the development-selected
configuration, prevent test-driven tuning, verify implementation
equivalence, and establish a reproducible and controlled
held-out inference workflow.

The frozen dataset contains:

- Total documents: 350
- Development documents: 200
- Held-out test documents: 150

No held-out images were processed for extraction and no
held-out annotations were accessed during Step 9.

### 9.2 Final Candidate Selection

The integrated field-specific OCR policy developed in Step 7
was selected as the final improved extraction candidate.

Selected candidate: integrated_field_policy

Development prediction run:
field_policy_integrated_dev_v1

Development evaluation run:
field_policy_integrated_eval_v1

Selected OCR mode: field_policy

The final field policy is:

| Field | OCR sources |
|---|---|
| invoice_date | control+sparse_text |
| invoice_number | control+sparse_text |
| total_amount | control |
| amount_due | control |
| purchase_order | control |

Bounding-box refinement remains enabled.

The control OCR configuration uses Tesseract PSM 3.
The sparse-text OCR configuration uses PSM 11.

The final candidate was selected exclusively using
development-set evidence.

### 9.3 Development Performance of the Final Candidate

All results below were measured on the 200-document
development partition.

| Metric | Baseline F1 | Final candidate F1 | Improvement |
|---|---:|---:|---:|
| Text extraction | 49.21% | 52.17% | +2.96 pp |
| Localization | 38.95% | 50.46% | +11.51 pp |
| Joint extraction | 33.30% | 44.81% | +11.51 pp |

The final candidate produced 578 field predictions,
compared with 436 baseline field predictions.

The selected candidate achieved improved development
performance while avoiding the unnecessary contrast OCR
variant identified during ablation.

Purchase-order extraction remained a comparatively weak
field and was retained as a documented limitation.

These results are development metrics and must not be
presented as held-out test performance.

### 9.4 Held-Out Authorization and Isolation

Implemented:

- src/held_out_guard.py

The authorization guard verifies:

- Frozen dataset split fingerprint.
- Exact development and held-out partition membership.
- Unique and disjoint document identifiers.
- Final pipeline freeze identity.
- Final freeze validation status.
- Human annotation review completion.
- Frozen OCR mode and field-specific policy.
- Source and configuration fingerprints.
- Input artifact fingerprints.
- Development OCR cache fingerprints.

Held-out inference is blocked when the final freeze is
missing or fails validation.

The complete held-out batch must contain exactly the
150 frozen test document identifiers.

Incomplete batches, duplicate identifiers, unknown
documents and mixed development/test batches are rejected.

### 9.5 Held-Out OCR and Extraction Adapters

Implemented:

- src/held_out_ocr.py
- src/held_out_baseline.py
- src/held_out_enhanced_ocr.py
- src/held_out_spatial.py
- src/held_out_improved.py

Separate held-out adapters were introduced to preserve
the original development extraction implementation.

The original extraction algorithms, normalization rules,
spatial candidate generation, scoring configuration and
bounding-box refinement behavior remain unchanged.

The held-out OCR adapter preserves the original control
and sparse-text OCR configurations.

Held-out OCR results use a separate cache namespace:

artifacts/ocr_cache/test/

The existing 200-document development OCR cache is
protected against modification.

The improved held-out pipeline requires reuse of the
control OCR result and performs the additional sparse-text
OCR pass according to the frozen field policy.

### 9.6 Held-Out Batch Runner

Implemented:

- src/run_held_out.py

The batch runner executes the baseline phase before the
improved extraction phase.

The complete run is designed to produce:

- 150 baseline prediction records.
- 150 improved prediction records.
- 300 total prediction records.
- Per-document diagnostics for both methods.
- Separate method summaries.
- A consolidated inference manifest.
- SHA256 fingerprints of both prediction files.

Failed documents are retained as explicit failed
prediction records rather than silently excluded.

Prediction coverage and schema validation are checked
before publishing the completed batch.

Temporary output directories are cleaned up when an
authorization, integrity, validation or execution-level
failure prevents successful batch publication.

Existing completed run directories cannot be overwritten.

The batch runner does not load held-out ground-truth
annotations.

### 9.7 Development Equivalence Verification

Implemented:

- src/verify_held_out_equivalence.py
- src/verify_held_out_ocr.py

Extraction equivalence was first verified using four
development documents:

- fflb0108
- ffcy0002
- fklk0189
- qzmg0129

The verification was then expanded to the complete
200-document development partition.

Verified equivalence included:

- Baseline candidate generation.
- Baseline extracted fields.
- Per-source spatial candidate generation.
- Combined spatial candidates.
- Improved candidate scoring and selection.
- Bounding-box refinement.
- Final field-specific extraction policy.
- Preservation of OCR input objects.

Full development equivalence results:

| Verification | Result |
|---|---:|
| Development documents | 200/200 |
| Baseline candidates | 532 |
| Baseline extracted fields | 436 |
| Combined spatial candidates | 1205 |
| Final improved extracted fields | 578 |

All 200 development documents produced equivalent
extraction results between the original implementation
and the held-out adapter logic.

Actual OCR execution equivalence was separately verified
on four development documents using both OCR sources.

| OCR verification | Result |
|---|---:|
| Development documents | 4 |
| OCR sources | 2 |
| OCR equivalence checks | 8/8 |
| Cache verification checks | 40/40 |
| Control OCR words | 632 |
| Sparse-text OCR words | 668 |

OCR cache checks included cache misses, valid cache
round trips, incorrect cache identities, checksum
corruption and malformed JSON.

The OCR verification exercised OCR execution and cache
components using development inputs and temporary
cache fixtures.

Verification reports:

- reports/final_freeze/equivalence_sample_v1.json
- reports/final_freeze/equivalence_full_v1.json
- reports/final_freeze/ocr_equivalence_v1.json

The original development OCR cache remained unchanged.

### 9.8 Authorization, Inference and Integration Tests

Implemented:

- tests/test_held_out_guard.py
- tests/test_held_out_inference.py
- tests/test_held_out_batch_integration.py

Dedicated tests verify:

- Dataset partition isolation.
- Authorization safeguards.
- Fingerprint validation.
- Path traversal protection.
- OCR configuration and image preparation.
- Prediction schema requirements.
- Failed prediction handling.
- Complete batch coverage.
- Run identifier validation.
- Batch publication and execution ordering.
- Duplicate run protection.
- Integrity failure rollback.
- Cache and freeze modification detection.
- Record and batch validation failures.
- Output-writing failures.
- Interrupted execution cleanup.

Synthetic batch integration tests execute the actual
batch runner using synthetic document identifiers and
temporary output directories.

OCR, extraction, authorization and dataset-aware
validation are mocked during synthetic integration.

The integration tests verify orchestration behavior
without accessing actual held-out invoices.

Final test results:

| Test category | Passed |
|---|---:|
| Existing regression tests | 528 |
| Held-out guard tests | 37 |
| Held-out inference tests | 47 |
| Synthetic batch integration tests | 16 |
| Total regression tests | 628 |
| Additional subtests | 21 |
| Failed tests | 0 |

The original extraction implementation remained unchanged.

### 9.9 Consolidated Pre-Freeze Verification

Implemented:

- src/build_verification_report.py

The consolidated verification generator validates the
existing equivalence evidence, reruns the dedicated
and complete regression test suites, verifies source
and cache fingerprints, and checks held-out isolation.

The actual held-out runner was executed before freeze
creation to confirm that authorization was blocked.

The pre-freeze runner returned exit code 2 because
the required final pipeline freeze did not exist.

Generated report:

reports/final_freeze/verification_v1.json

Report size: 7948 bytes

SHA256:

a0060ff5a5c921ae569ff2ad3efd0604abbf0dd4f4e161d1442352cdc14169cc

All required verification flags passed.

The consolidated report includes fingerprints for:

- 11 held-out implementation and verification files.
- 3 dedicated test files.
- 3 equivalence evidence reports.

The original development candidate freeze was preserved.

Of its 56 original source/configuration fingerprints,
54 remained unchanged and two approved dependency
changes were reconciled.

The approved changes were limited to pyproject.toml
and uv.lock following the development test dependency
installation.

### 9.10 Final Pipeline Freeze

Implemented:

- src/freeze_final_pipeline.py

The final freeze generator validates:

- Original development candidate freeze.
- Original development source and configuration files.
- Approved dependency changes.
- Original development input artifacts.
- Development OCR cache.
- Completed Label Studio human review evidence.
- Consolidated pre-freeze verification report.
- Held-out implementation and test fingerprints.
- Absence of premature held-out processing artifacts.

The freeze dry run completed successfully with exit code 0.

The actual final freeze was then generated using:

    uv run python src/freeze_final_pipeline.py --apply

Generated artifact:

artifacts/freezes/final_pipeline_v1.json

Freeze ID: final_pipeline_v1

Freeze type: final_pipeline

File size: 55182 bytes

SHA256:

5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f

Final freeze fingerprint inventory:

| Category | Count |
|---|---:|
| Source and configuration files | 70 |
| Input artifacts | 19 |
| Development OCR cache files | 200 |
| Total protected fingerprints | 289 |

All 289 fingerprints passed independent validation.

The final freeze records the selected field-specific
OCR policy, development-selected configuration,
development evaluation evidence and completed
human annotation review.

### 9.11 Post-Freeze Authorization Verification

After successful freeze creation, authorization was
verified without opening held-out images or annotations.

| Authorization check | Result |
|---|---|
| Complete 150-document batch | Authorized |
| Incomplete batch | Rejected |
| Duplicate document batch | Rejected |
| Mixed development/test batch | Rejected |
| Unknown document batch | Rejected |

A second freeze creation attempt was rejected with
exit code 2 because the final freeze already existed.

The final freeze remained unchanged.

At completion of Step 9:

- Final pipeline freeze exists.
- Held-out OCR cache does not exist.
- Held-out predictions do not exist.
- Held-out evaluation reports do not exist.
- No held-out invoices have been processed.
- No held-out ground-truth annotations have been accessed.

### 9.12 Reproduction Commands

Run development extraction equivalence:

    uv run python src/verify_held_out_equivalence.py
    uv run python src/verify_held_out_equivalence.py --all-development

Run development OCR equivalence:

    uv run python src/verify_held_out_ocr.py

Run dedicated held-out tests:

    uv run python -m pytest tests/test_held_out_guard.py tests/test_held_out_inference.py tests/test_held_out_batch_integration.py -q

Run the complete regression suite:

    uv run python -m pytest tests -q

Generate consolidated verification:

    uv run python src/build_verification_report.py

Validate the proposed final freeze:

    uv run python src/freeze_final_pipeline.py

Apply the final freeze:

    uv run python src/freeze_final_pipeline.py --apply

These commands describe the original pre-freeze workflow.

Existing verification reports and final freeze artifacts
are protected against overwriting. They should not be
deleted or regenerated merely to repeat these commands
after the freeze has been completed.

### 9.13 Limitations and Reproducibility Considerations

- Development equivalence does not establish actual
  held-out extraction accuracy.

- Actual OCR equivalence was verified on four
  development documents rather than the complete dataset.

- Synthetic integration tests verify orchestration but
  do not exercise actual held-out OCR and extraction.

- Full real-data held-out execution remains pending.

- The authorization guard and SHA256 fingerprints provide
  local integrity protection rather than adversarial
  security or absolute filesystem immutability.

- Human review was performed on a selected development
  subset and was AI-assisted rather than independently
  blinded.

- Purchase-order extraction remains a known weakness.

- Some generated artifacts are Git-ignored and must be
  preserved separately or reproduced using the documented
  workflow for submission.

- The final configuration must not be tuned using
  held-out evaluation results.

### 9.14 Completion Status

Step 9: COMPLETED

The final improved extraction pipeline has been selected,
verified, documented and frozen.

All 628 regression tests and 21 additional subtests passed.

All 289 final freeze fingerprints were verified.

The 150-document held-out partition is authorized for
controlled inference.

The next step is Step 10: Complete Held-Out Inference.


## Step 10 â€” Complete Held-Out Inference

### 10.1 Objective

Execute the baseline and frozen improved invoice
extraction pipelines on the complete 150-document
held-out test partition.

The objective was to generate and finalize both
prediction sets before accessing held-out ground-truth
annotations.

No extraction algorithms, normalization rules,
scoring thresholds or OCR configurations were
modified after the final pipeline freeze.

### 10.2 Pre-Inference Verification

The execution environment was verified before
starting held-out inference.

Environment:

- Python: 3.11.6
- Tesseract: 5.5.6.20261219
- Available OCR languages: eng, osd
- Installed packages checked: 32
- Locked packages resolved: 38
- Dependency compatibility: Passed
- Lockfile verification: Passed

The final pipeline freeze was independently
validated before inference.

Final freeze ID:

final_pipeline_v1

Final freeze SHA256:

5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f

The authorization guard confirmed that the
complete 150-document held-out batch was permitted.

No previous held-out OCR cache, predictions or
evaluation reports existed before execution.

### 10.3 Held-Out Inference Execution

The existing held-out batch runner implemented
during Step 9 was used without modification.

Implementation:

src/run_held_out.py

Execution command:

    uv run python src/run_held_out.py --run-id held_out_inference_v1 --all-test

Run ID:

held_out_inference_v1

Dataset split: test

Documents: 150

Methods:

- baseline
- improved

Selected improved OCR mode:

field_policy

The baseline phase was executed before the
improved extraction phase.

The baseline pipeline generated control OCR
results for the complete held-out partition.

The improved pipeline reused control OCR and
performed additional sparse-text OCR according
to the frozen field-specific policy.

Execution completed successfully with exit code 0.

Total elapsed execution time:

198.097287 seconds

Approximately 3 minutes and 18 seconds.

### 10.4 Inference Results

| Metric | Baseline | Improved |
|---|---:|---:|
| Documents processed | 150 | 150 |
| Successful documents | 150 | 150 |
| Partial documents | 0 | 0 |
| Failed documents | 0 | 0 |
| Total predicted fields | 336 | 470 |
| Documents without predictions | 7 | 3 |
| Documents with predictions | 143 | 147 |
| Document prediction coverage | 95.33% | 98.00% |
| Average predicted fields per document | 2.24 | 3.13 |
| Prediction validation errors | 0 | 0 |

Both extraction methods achieved 100% execution
success across the held-out partition.

Execution success indicates that the extraction
pipeline completed without a recorded processing
failure. It does not establish extraction accuracy.

The improved pipeline generated 134 additional
field predictions, representing a 39.88% increase
relative to the baseline prediction count.

The number of documents without predictions
decreased from seven to three.

### 10.5 Field-Wise Prediction Counts

| Field | Baseline | Improved | Difference |
|---|---:|---:|---:|
| invoice_date | 83 | 120 | +37 |
| invoice_number | 103 | 165 | +62 |
| total_amount | 55 | 63 | +8 |
| amount_due | 30 | 34 | +4 |
| purchase_order | 65 | 88 | +23 |
| Total | 336 | 470 | +134 |

Invoice number and invoice date produced the
largest increases in prediction counts.

The increased prediction counts are descriptive
inference statistics rather than evidence of
improved precision, recall or F1 score.

The correctness of these predictions will be
determined during held-out evaluation.

Multiple occurrences of a field are permitted
under the existing prediction schema.

### 10.6 Runtime Statistics

| Runtime metric | Baseline | Improved |
|---|---:|---:|
| Recorded processing total | 0.484045 s | 108.705387 s |
| Mean per document | 0.003227 s | 0.724703 s |
| Maximum per document | 0.027485 s | 3.227586 s |

The baseline processing-time statistics measure
extraction after control OCR has been obtained.

The improved processing-time statistics include
its additional OCR and extraction operations.

These measurements have different timing scopes
and must not be interpreted as a direct
end-to-end speed comparison.

The complete inference run, including both
methods and batch-level operations, required
198.097287 seconds.

The baseline OCR phase recorded 150 cache misses,
as expected for the first held-out inference run.

### 10.7 Generated Artifacts

Output directory:

artifacts/predictions/held_out/held_out_inference_v1/

Generated structure:

    held_out_inference_v1/
        baseline/
            predictions.json
            summary.json
            diagnostics/
        improved/
            predictions.json
            summary.json
            diagnostics/
        inference_manifest.json

Generated JSON files: 305

Prediction records:

- Baseline: 150
- Improved: 150
- Total: 300

Artifact sizes:

| Artifact | Size |
|---|---:|
| baseline/predictions.json | 142446 bytes |
| improved/predictions.json | 183042 bytes |
| inference_manifest.json | 4438 bytes |

The inference manifest records the complete
document inventory, prediction fingerprints,
execution statistics, integrity checks and
prediction finalization status.

### 10.8 Finalized Prediction Fingerprints

Baseline predictions:

artifacts/predictions/held_out/held_out_inference_v1/baseline/predictions.json

SHA256:

15f35752ef9a84576c12d59ef0b70e69385be934331238bfdcfd568f9892ba1f

Improved predictions:

artifacts/predictions/held_out/held_out_inference_v1/improved/predictions.json

SHA256:

5f2b42c1c62a11930defee808b809f361108a5ba2d6223ca77b75700fff3f019

Both prediction fingerprints were independently
recomputed and matched the inference manifest.

The prediction files must remain unchanged
throughout held-out evaluation.

### 10.9 Independent Prediction Validation

Both prediction sets were independently validated
using the existing prediction validator.

Validation included:

- Exact held-out partition membership.
- Complete 150-document coverage.
- Unique document identifiers.
- Correct dataset split.
- Correct extraction method.
- Prediction schema compliance.
- Field and bounding-box validation.
- Prediction fingerprint verification.

Baseline validation:

- Records: 150
- Validation errors: 0
- Complete split required: True
- Ground-truth annotations accessed: False
- Validation passed: True

Improved validation:

- Records: 150
- Validation errors: 0
- Complete split required: True
- Ground-truth annotations accessed: False
- Validation passed: True

Both methods contain exactly the same frozen
150-document held-out partition.

### 10.10 Post-Inference Integrity Verification

The final pipeline freeze remained unchanged
after held-out inference.

Final freeze SHA256:

5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f

The original development OCR cache containing
200 cached documents remained unchanged.

The inference manifest confirmed:

- development_cache_unchanged: true
- frozen_inputs_unchanged: true
- complete_coverage_verified: true
- batch_validation_passed: true
- ground_truth_used: false
- test_annotations_accessed: false
- held_out_test_accessed: true
- predictions_finalized: true

At completion of inference:

- Held-out OCR cache exists.
- Held-out predictions exist.
- Final pipeline freeze exists.
- Held-out evaluation reports do not exist.

The prediction-generation phase is complete.

Held-out ground-truth access remains reserved
for the subsequent evaluation phase.

### 10.11 Limitations

- Successful execution does not establish
  extraction correctness.

- Increased prediction counts may include
  additional false-positive predictions.

- Multiple occurrences of the same field are
  permitted and prediction counts can exceed
  the number of documents.

- Runtime measurements for the two methods
  have different scopes.

- Precision, recall, text extraction F1,
  localization F1 and joint extraction F1
  remain unmeasured on the held-out partition.

- No configuration tuning will be performed
  using held-out evaluation results.

- Generated inference artifacts are preserved
  separately from tracked source code.

### 10.12 Completion Status

Step 10: COMPLETED

Both extraction pipelines successfully processed
all 150 held-out invoices.

All 300 prediction records passed validation.

Both prediction sets were finalized and
fingerprinted before ground-truth access.

The final pipeline freeze and development OCR
cache remained unchanged.

The next step is Step 11: Final Held-Out
Evaluation and Error Analysis.


---

## Step 11 â€” Final Held-Out Evaluation and Error Analysis

### 11.1 Objective

Evaluate the finalized baseline and improved extraction pipelines on the frozen 150-document held-out test partition.

The objectives of this step are to:

- Measure text extraction, bounding-box localization and joint extraction performance.
- Compare baseline and improved extraction methods using identical evaluation conditions.
- Assess whether development-stage improvements generalize to held-out invoices.
- Quantify remaining extraction errors.
- Investigate representative diagnostic failure examples.
- Generate reproducible experimental reports and visualizations.
- Preserve the final pipeline freeze and finalized prediction artifacts.

No extraction configuration changes or post-test tuning are permitted.

### 11.2 Evaluation Methodology

The evaluation uses the original development-stage evaluation methodology and selected field definitions.

Selected fields:

- invoice_date
- invoice_number
- total_amount
- amount_due
- purchase_order

Evaluation configuration:

| Parameter | Configuration |
|---|---|
| Development documents | 200 |
| Held-out documents | 150 |
| Selected fields | 5 |
| Evaluated page | First page |
| Bounding-box coordinate space | Original image pixels |
| Coordinate convention | Top-left origin, xyxy |
| Text matching | Normalized exact match |
| Normalization fallback | Raw text when normalization is unavailable |
| Localization threshold | IoU >= 0.50 |
| Matching strategy | One-to-one occurrence matching |
| Aggregate metrics | Micro and macro precision, recall and F1 |

Text matching evaluates normalized field values.

Localization matching evaluates bounding-box overlap independently of text correctness.

Joint matching requires both text correctness and sufficient bounding-box overlap.

Multiple occurrences of the same field are permitted. Predictions are matched independently for each evaluation metric to prevent duplicate credit.

The original evaluation implementation remains unchanged.

### 11.3 Held-Out Evaluation Authorization

Implemented:

`src/held_out_evaluation_guard.py`

The evaluation authorization layer verifies that both prediction sets were finalized before held-out ground-truth access.

Authorization requirements include:

- Valid final pipeline freeze.
- Frozen dataset split integrity.
- Valid held-out inference manifest.
- Baseline prediction fingerprint verification.
- Improved prediction fingerprint verification.
- Complete coverage of all 150 held-out documents.
- Exactly 300 finalized prediction records.
- Prediction schema validation.
- Frozen source, configuration and development cache integrity.

Final pipeline freeze:

`artifacts/freezes/final_pipeline_v1.json`

Final freeze SHA256:

`5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f`

Baseline prediction SHA256:

`15f35752ef9a84576c12d59ef0b70e69385be934331238bfdcfd568f9892ba1f`

Improved prediction SHA256:

`5f2b42c1c62a11930defee808b809f361108a5ba2d6223ca77b75700fff3f019`

Inference manifest SHA256:

`ae06164f3ab9c355f00f631776ffe6b39a4d4d99624b82fbe88d261c62566781`

Authorization command:

```powershell
uv run python .\src\held_out_evaluation_guard.py
```

The authorization check does not read original held-out annotations.

### 11.4 Controlled Held-Out Ground-Truth Loading

Implemented:

`src/held_out_ground_truth.py`

The ground-truth loader permits held-out annotation access only after successful evaluation authorization.

The implementation:

- Validates the requested dataset partition.
- Confirms exact held-out document membership.
- Verifies dataset and field configuration fingerprints.
- Resolves annotation paths within the expected annotation directory.
- Reuses the original ground-truth parsing implementation.
- Validates annotation dimensions and bounding boxes.
- Preserves multiple field occurrences.
- Records annotation SHA256 fingerprints.
- Verifies that annotations and finalized predictions remain unchanged.

The loader processes exactly 150 held-out annotation files.

No development annotation changes are introduced.

The standalone loader preflight does not read held-out annotations.

### 11.5 Held-Out Evaluation Runner

Implemented:

`src/evaluate_held_out.py`

The evaluation runner provides separate preflight and execution modes.

Preflight:

```powershell
uv run python .\src\evaluate_held_out.py --run-id held_out_evaluation_v1
```

Actual evaluation:

```powershell
uv run python .\src\evaluate_held_out.py --run-id held_out_evaluation_v1 --apply
```

The execution mode evaluates both finalized prediction sets using the same ground truth and evaluation configuration.

The runner verifies:

- Exact document coverage.
- Prediction and ground-truth occurrence accounting.
- Comparable reference support.
- Original evaluation implementation integrity.
- Annotation fingerprints.
- Finalized prediction fingerprints.
- Frozen pipeline integrity.

Output creation is atomic, and existing evaluation runs cannot be silently overwritten.

### 11.6 Evaluation Safeguards and Testing

Implemented:

`tests/test_held_out_evaluation.py`

Dedicated tests cover evaluation authorization, ground-truth loading, metric accounting, invalid inputs, integrity failures and evaluation output handling.

Synthetic fixtures are used for safeguard testing without requiring premature held-out annotation access.

The actual held-out evaluation was performed only after the evaluation safeguards were verified.

### 11.7 Final Held-Out Evaluation

Evaluation run:

`held_out_evaluation_v1`

Inference run:

`held_out_inference_v1`

Output directory:

`reports/evaluation/test/held_out_evaluation_v1/`

Generated files:

- baseline_summary.json
- baseline_matching_details.json
- improved_summary.json
- improved_matching_details.json
- evaluation_manifest.json

Evaluation execution time:

4.685748 seconds.

This is evaluation processing time, not OCR or extraction runtime.

#### 11.7.1 Evaluation Coverage

| Quantity | Count |
|---|---:|
| Held-out documents | 150 |
| Evaluated methods | 2 |
| Finalized prediction records | 300 |
| Ground-truth occurrences | 494 |
| Baseline predicted occurrences | 336 |
| Improved predicted occurrences | 470 |
| Selected field types | 5 |

Both methods were evaluated against the same held-out ground truth.

#### 11.7.2 Final Micro F1 Results

| Metric | Baseline | Improved | Change |
|---|---:|---:|---:|
| Text F1 | 50.12% | 52.28% | +2.16 pp |
| Localization F1 | 40.96% | 51.66% | +10.70 pp |
| Joint F1 | 36.14% | 46.68% | +10.54 pp |

The improved pipeline achieves higher aggregate F1 for all three evaluation metrics.

The largest improvements are observed in localization and joint extraction.

Percentage-point changes are presented using rounded displayed metrics.

#### 11.7.3 Joint Matching Results

| Metric | Baseline | Improved |
|---|---:|---:|
| True positives | 150 | 225 |
| False positives | 186 | 245 |
| False negatives | 344 | 269 |
| Precision | 44.64% | 47.87% |
| Recall | 30.36% | 45.55% |
| F1 | 36.14% | 46.68% |

The improved pipeline produces:

- 75 additional joint true positives.
- 59 additional joint false positives.
- 75 fewer joint false negatives.
- Approximately 29.15% relative joint F1 improvement.
- Approximately 21.80% relative false-negative reduction.

The increase in correct extraction occurrences is accompanied by additional false-positive predictions.

The improved method is not universally correct and requires further work on candidate discrimination.

#### 11.7.4 Per-Field Joint F1

| Field | Baseline | Improved |
|---|---:|---:|
| Invoice date | 49.78% | 67.67% |
| Invoice number | 41.60% | 54.49% |
| Total amount | 27.16% | 35.29% |
| Amount due | 24.10% | 25.29% |
| Purchase order | 16.98% | 13.95% |

Four of the five selected fields improve.

Invoice date achieves the highest improved joint F1.

Purchase order remains the weakest field and regresses relative to the baseline.

This regression is retained in the final reports rather than excluded from the comparison.

#### 11.7.5 Evaluation Integrity

The evaluation manifest records:

- 4 evaluation input fingerprints.
- 150 annotation fingerprints.
- 11 original evaluation source fingerprints.
- 3 new evaluation implementation fingerprints.
- 4 generated evaluation output fingerprints.

Verified flags:

- authorization_passed: true
- complete_coverage_verified: true
- metric_accounting_passed: true
- comparable_ground_truth_verified: true
- annotations_unchanged: true
- finalized_predictions_unchanged: true
- frozen_inputs_unchanged: true
- original_evaluation_unchanged: true
- ground_truth_used: true
- test_annotations_accessed: true
- held_out_test_accessed: true
- prediction_tuning_performed: false
- evaluation_completed: true

Held-out annotation access occurred during evaluation after both prediction sets were finalized.

### 11.8 Comparative Performance Analysis

Implemented:

`src/compare_held_out.py`

Comparison run:

`held_out_comparison_v1`

Output directory:

`reports/comparison/test/held_out_comparison_v1/`

Generated files:

- aggregate_comparison.csv
- per_field_comparison.csv
- generalization_comparison.csv
- error_count_comparison.csv
- held_out_comparison.md
- comparison.json

The comparative analysis contains:

| Comparison category | Records |
|---|---:|
| Aggregate metric comparisons | 18 |
| Per-field comparisons | 45 |
| Generalization comparisons | 18 |
| Error count comparisons | 9 |

Seven input fingerprints and five generated output fingerprints are recorded.

#### 11.8.1 Development Versus Held-Out Performance

| Split | Baseline joint F1 | Improved joint F1 | Change |
|---|---:|---:|---:|
| Development | 33.30% | 44.81% | +11.51 pp |
| Held-out | 36.14% | 46.68% | +10.54 pp |

The improvement observed during development is retained on the held-out partition.

This supports the usefulness of the development-selected integrated field policy.

However, development and held-out partitions contain different documents and field distributions.

Development localization and joint evaluation also exclude seven reference occurrences and seven prediction occurrences associated with unresolved annotation dimension mismatches.

Therefore, cross-split results should not be interpreted as a perfectly controlled comparison of identical document populations.

#### 11.8.2 Comparison Integrity

The comparison uses saved evaluation reports.

No additional original annotation access, OCR, extraction or configuration tuning is required.

The comparison manifest confirms that inputs and finalized predictions remained unchanged.

### 11.9 Final Held-Out Failure Analysis

Implemented:

- src/analyze_held_out_failures.py
- src/generate_held_out_failure_evidence.py
- src/finalize_held_out_failures.py

Analysis run:

`held_out_failures_v1`

Finalization run:

`held_out_final_analysis_v1`

The failure analysis uses finalized matching details, saved predictions, existing OCR cache records and extraction diagnostics.

No new OCR or extraction runs are performed.

#### 11.9.1 Quantitative Failure Analysis

The analysis covers:

- 150 held-out invoices.
- 750 document-field groups.
- 494 ground-truth occurrences.
- Five selected field types.

Joint error count is defined as the sum of false-positive and false-negative matching outcomes.

| Outcome | Baseline | Improved |
|---|---:|---:|
| Joint false positives | 186 | 245 |
| Joint false negatives | 344 | 269 |
| Total joint error count | 530 | 514 |

The improved pipeline reduces the total joint error count by 16, corresponding to a 3.018868% relative reduction.

False-positive and false-negative counts represent matching outcomes and do not necessarily correspond to distinct underlying mistakes.

#### 11.9.2 Document-Level Performance

| Direction | Documents | Percentage |
|---|---:|---:|
| Improved | 57 | 38.00% |
| Unchanged | 65 | 43.33% |
| Regressed | 28 | 18.67% |
| Total | 150 | 100.00% |

Aggregate performance improvement does not imply improvement on every invoice.

The improved pipeline regresses on 28 held-out documents.

#### 11.9.3 Qualitative Failure Evidence

Twelve diagnostic cases from twelve unique held-out invoices were reviewed.

Evidence includes invoice images, ground-truth and prediction bounding boxes, target failure overlays, OCR tokens and available extraction diagnostics.

The evidence distinguishes observed evaluation failures from inferred underlying root causes.

Review method:

AI-assisted visual and diagnostic review.

The qualitative review is not independently human-verified and is not statistically representative of all held-out failures.

#### 11.9.4 Root-Cause Distribution

| Root cause | Reviewed cases |
|---|---:|
| Wrong field association | 5 |
| OCR recognition failure | 2 |
| Bounding-box mismatch | 1 |
| Candidate generation failure | 1 |
| Candidate selection failure | 1 |
| Extraction rule failure | 1 |
| Normalization failure | 1 |
| Total | 12 |

Wrong field association is the most frequent root cause among the selected diagnostic examples.

One observed failure involves postal-box identifiers being incorrectly associated with purchase order fields.

The presence of correct OCR text does not guarantee correct semantic field association.

These findings identify possible future improvements but do not establish population-wide failure frequencies.

#### 11.9.5 Future Improvement Directions

Potential future improvements include:

1. Stronger semantic field association and negative contextual patterns.
2. Improved OCR recognition and source selection.
3. More selective candidate generation and candidate ranking.
4. Improved bounding-box extent estimation.
5. More robust field-specific normalization.

These are retrospective recommendations only.

None of these changes are applied to the frozen pipeline.

Any subsequent tuning would require a new development experiment and an appropriate independent evaluation partition.

#### 11.9.6 Final Failure Analysis Artifacts

Output directory:

`reports/failure_analysis/held_out_final_analysis_v1/`

Generated files:

- field_root_cause_distribution.csv
- final_failure_analysis.md
- future_work.json
- ocr_availability_distribution.csv
- reviewed_cases.csv
- root_cause_distribution.csv
- secondary_cause_distribution.csv
- summary.json

The finalization summary records 103 protected input fingerprints and seven generated output fingerprints.

Independent verification confirmed that protected inputs, finalized predictions and the frozen pipeline remained unchanged.

The qualitative review is complete, with all twelve selected cases reviewed.

### 11.10 Final Results and Visualizations

Implemented:

`src/generate_final_visualizations.py`

Visualization run:

`final_results_v1`

The visualization generator reads saved experimental reports and produces high-resolution charts.

Matplotlib was installed in an isolated execution environment to preserve the frozen project dependency files.

Visualization configuration:

| Parameter | Value |
|---|---|
| Matplotlib version | 3.11.2 |
| Rendering backend | Agg |
| Output format | PNG |
| Resolution | 300 DPI |
| Generated charts | 9 |
| Protected input fingerprints | 314 |

Execution command:

```powershell
uv run --no-project --python 3.11 --with matplotlib==3.11.2 python .\src\generate_final_visualizations.py --run-id final_results_v1
```

Output directory:

`reports/visualizations/final_results_v1/`

Generated charts:

1. 01_held_out_micro_metrics.png
2. 02_held_out_macro_f1.png
3. 03_per_field_joint_f1.png
4. 04_development_vs_test.png
5. 05_ablation_study.png
6. 06_human_review_comparison.png
7. 07_joint_error_comparison.png
8. 08_root_cause_distribution.png
9. 09_document_improvement.png

Additional metadata:

`summary.json`

#### 11.10.1 Ablation Visualization

The ablation chart compares eight development-stage configurations.

The integrated field policy remains the selected configuration.

Offline and integrated policy results are equivalent and should not be interpreted as independent experiments.

Runtime comparisons are excluded from the ablation visualization because recorded processing scopes differ.

#### 11.10.2 Human Review Visualization

The human review chart compares baseline, improved and human-reviewed extraction on the same 20-document development subset.

The subset contains 62 reference field occurrences.

| Micro F1 | Baseline | Improved | Human reviewed |
|---|---:|---:|---:|
| Text | 39.13% | 36.70% | 82.17% |
| Localization | 34.78% | 38.53% | 86.82% |
| Joint | 30.43% | 34.86% | 79.07% |

Human review improves joint F1 by 44.21 percentage points relative to the automated improved method on this subset.

The subset is purposively selected and is not statistically representative.

The human review process was AI-assisted and was not an independent blinded assessment.

These results demonstrate the potential value of human-in-the-loop correction without establishing the same improvement across the entire dataset.

#### 11.10.3 Visualization Verification

All nine generated PNG files passed independent verification of:

- PNG file integrity.
- Image dimensions.
- 300 DPI resolution.
- Output SHA256 fingerprints.
- Expected output inventory.

Image dimensions range from 3300 x 1950 pixels to 4500 x 1800 pixels, with other chart-specific dimensions.

All 314 protected input fingerprints were independently rechecked locally.

Overwrite protection was verified by repeating the same visualization run identifier.

The repeated run was correctly rejected with exit code 2.

The original visualization artifacts remained unchanged.

The main project dependency files were not modified.

No new annotation access, OCR execution, evaluation execution or prediction tuning was performed during visualization.

### 11.11 Final Regression Testing and Integrity Verification

Final regression test command:

```powershell
uv run python -m pytest .\tests -q --tb=short
```

Final regression results:

| Verification | Result |
|---|---|
| Tests passed | 687 |
| Subtests passed | 21 |
| Tests failed | 0 |
| Execution time | 15.91 seconds |
| Exit code | 0 |

All nine Step 11 implementation and test files exist and are nonempty.

All 314 protected input fingerprints were independently verified before the implementation commit.

Final evaluation authorization passed both before and after the commit.

The final pipeline freeze SHA256 remains:

`5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f`

The finalized baseline and improved prediction fingerprints remain unchanged.

The frozen dependency files and original development OCR cache remain unchanged.

Implementation commit:

`1d73a9c`

Commit message:

Complete held-out evaluation, failure analysis and final visualizations

The implementation commit contains 11 changed files and 10,622 inserted lines.

### 11.12 Limitations

- Evaluation covers 150 held-out invoices and five selected field types.
- Only the first page of each invoice is evaluated.
- The improved pipeline remains imperfect despite higher aggregate F1.
- Purchase order extraction regresses relative to the baseline.
- False-positive predictions increase.
- Twenty-eight held-out invoices regress in document-level joint F1.
- Development and held-out document distributions differ.
- Development localization and joint evaluation contain documented dimension-related exclusions.
- OCR and extraction runtime measurements have different processing scopes.
- The human review subset is purposively selected and not statistically representative.
- Qualitative root-cause findings are AI-assisted and not independently human-verified.
- The twelve diagnostic cases cannot establish population-wide root-cause frequencies.
- Failure analysis and visualization scripts were verified through execution and artifact checks but have limited dedicated unit-test coverage.
- Local integrity checks provide reproducibility and accidental-modification protection rather than an adversarial security boundary.

### 11.13 Completion Status

Step 11: COMPLETED

Both finalized extraction pipelines were evaluated against the same frozen 150-document held-out partition.

The improved pipeline achieves:

- Text micro F1: 52.28%.
- Localization micro F1: 51.66%.
- Joint micro F1: 46.68%.

Joint micro F1 improves from 36.14% to 46.68%, corresponding to approximately 10.54 percentage points.

The comparative analysis, quantitative failure analysis, twelve-case qualitative review and nine final visualizations are complete.

All 687 regression tests and 21 subtests passed.

No post-test prediction tuning was performed.

The final pipeline freeze, finalized predictions and protected experimental artifacts remain unchanged.

The next step is Step 12: Final Documentation, Reproducibility and Submission Packaging.


## Step 12.3 — Complete Multi-Page Extraction Coverage Extension

### Objective

Complete extraction coverage across every page of all 350
invoices while preserving the original frozen extraction
experiment and held-out evaluation results.

### Dataset Coverage Audit

The submission audit identified that the original extraction
and evaluation pipelines processed only the first page of
each invoice, although all PDF pages had already been rendered.

| Dataset | Documents | Single-page documents | Multi-page documents | Total pages | Additional pages |
|---|---:|---:|---:|---:|---:|
| Development | 200 | 159 | 41 | 310 | 110 |
| Held-out test | 150 | 117 | 33 | 231 | 81 |
| Total | 350 | 276 | 74 | 541 | 191 |

### Implementation Decision

A separate post-evaluation page coverage extension was
implemented rather than modifying the original frozen
extraction pipeline. Existing OCR, candidate generation,
scoring, field-specific selection and bounding-box refinement
logic were reused without additional accuracy tuning.

The extension restores actual PDF page numbers after
page-local extraction, validates field coordinates, retains
repeated occurrences and records explicit provenance for
unscored additional-page predictions.

### Implementation and Verification

- src/additional_page_extractor.py: additional-page extraction,
  validation, authorization and extension freezing.
- src/verify_additional_page_equivalence.py: first-page
  equivalence checks against original development predictions.
- tests/test_additional_page_extractor.py: 68 dedicated tests.
- src/verify_complete_page_coverage.py: consolidated document
  and page coverage verification.
- Eight equivalence comparisons passed across four development
  documents, covering 23 original field records.
- Additional test extraction was blocked until the extension
  freeze was created.

### Additional Development Extraction

Run ID: additional_dev_v1

Command:

    uv run python src/additional_page_extractor.py run --split development --run-id additional_dev_v1 --apply

All 110 additional development pages were processed
successfully by both methods. Baseline produced 141 field
proposals and improved extraction produced 172.

All 220 method-page records were successful, with zero
partial or failed records. All 112 output fingerprints
were verified.

### Extension Freeze

Command:

    uv run python src/additional_page_extractor.py freeze --development-run-id additional_dev_v1

Freeze artifact:
artifacts/page_coverage_extension/extension_freeze_v1.json

Freeze SHA256:
93aca95ff45ea7a7a14077de63a2b894566a69c4efe96eab38e01e838019812a

Implementation SHA256:
078cb6422ab56a3b15504ed6ebeeb366600460df8b68a3d11afefca56c1cee30

Freeze commit:
aa81bfff715685ef38f6a060c5bfa92fab5b6a98

The extension implementation and freeze manifest were
committed before additional test inference. Freeze overwrite
protection and test preflight authorization passed.

### Additional Held-Out Extraction

Run ID: additional_test_v1

Command:

    uv run python src/additional_page_extractor.py run --split test --run-id additional_test_v1 --apply

All 81 additional test pages were processed successfully
by both methods in 144.610952 seconds.

Baseline produced 92 field proposals and improved extraction
produced 142. All 162 method-page records were successful,
with zero partial or failed records. All 83 output
fingerprints were verified.

### Complete Extraction Results

| Scope | Pages | Baseline proposals | Improved proposals |
|---|---:|---:|---:|
| Development first pages | 200 | 436 | 578 |
| Additional development pages | 110 | 141 | 172 |
| Complete development | 310 | 577 | 750 |
| Test first pages | 150 | 336 | 470 |
| Additional test pages | 81 | 92 | 142 |
| Complete test | 231 | 428 | 612 |
| Entire dataset | 541 | 1005 | 1362 |

| Field | Baseline proposals | Improved proposals |
|---|---:|---:|
| Invoice number | 312 | 453 |
| Invoice date | 244 | 348 |
| Total amount | 175 | 210 |
| Amount due | 98 | 112 |
| Purchase order | 176 | 239 |
| Total | 1005 | 1362 |

Baseline produced fields on 451 pages, while improved
extraction produced fields on 467 pages.

Both methods successfully processed all 541 pages.

The improved method produced 357 additional proposals,
representing a 35.52% increase in extraction volume,
not a measured accuracy improvement.

### Consolidated Coverage Verification

Commands:

    uv run python src/verify_complete_page_coverage.py
    uv run python src/verify_complete_page_coverage.py --write-report

Report:
reports/page_coverage_extension/complete_page_coverage_v1.json

Report SHA256:
f14ec774711f03a0b7b06bfa261452a091ee641e2a2f4882ffe43e5801565089

Verified results:

- 350 unique documents.
- 541 unique pages.
- 1082 successful method-page records.
- 203 directly registered input fingerprints verified.
- Complete document and page coverage.
- No duplicate page records within a method.
- Original experiment unchanged.
- No OCR rerun or ground-truth access during verification.
- Report overwrite protection passed.

### Final Regression and Integrity Checks

Command:

    uv run python -m pytest tests -q --tb=short

Result:
755 tests passed, 21 subtests passed in 19.18 seconds.

Command:

    uv run python src/held_out_evaluation_guard.py

Result:
EVALUATION AUTHORIZATION: PASSED.

Original final pipeline freeze SHA256:
5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f

Both freeze fingerprints remained unchanged.
No project dependency modifications were made.

### Limitations and Scope Disclosure

The original development and held-out accuracy evaluations
were first-page-only experiments. The additional 191 pages
were processed after the original held-out evaluation
and remain unscored.

The original held-out joint F1 scores of 36.14% for baseline
and 46.68% for improved extraction are preserved and must
not be represented as all-page accuracy metrics.

The extension did not use original annotations or perform
additional prediction tuning.

Although its implementation was frozen before additional
test inference, this does not retroactively satisfy the
original assignment requirement to freeze an all-page
pipeline before initial held-out inference and evaluation.

Complete page coverage establishes processing completeness,
not extraction correctness. Empty successful pages are
retained, and repeated field proposals are not interpreted
as distinct correct values.

### Outcome and Next Steps

Step 12.3 completed on 30 December 2026.

Complete extraction coverage was established across all
350 invoices and 541 pages. The original evaluation
experiment remains unchanged.

Next: generate assignment-required document-level
extraction JSONL files and grounded field proposal exports,
preserving page provenance and the distinction between
scored and unscored predictions.

## Step 12.4 — Mandatory Submission Extraction Artifacts

**Date:** 30 December 2026

**Status:** Completed

### 12.4.1 — Submission Format Requirements

The assignment requires document-level extraction JSONL files and separate grounded field proposals containing extracted values, page numbers, bounding boxes, image dimensions, and implementation provenance.

The existing internal prediction format was retained without modification. A separate submission export layer was implemented to satisfy the required external data contracts.

The export layer operates exclusively on previously generated predictions and verified metadata. It does not execute OCR, access ground-truth annotations, or modify extraction rules.

### 12.4.2 — Source URL Recovery and Verification

The original INV-CDIP repository and Windows download script were inspected to recover the actual PDF source URL construction rule.

Dataset repository:

`https://github.com/salesforce/inv-cdip`

Upstream repository commit:

`80a7c2cfb6838f4a02d04257444b528837d6fda9`

The original source document identifiers were compared with the local dataset identifiers and image metadata.

Results:

- Original source identifiers: 350
- Local document identifiers: 350
- Unique source URLs: 350
- Missing identifiers: 0
- Unexpected identifiers: 0
- Total document pages: 541

The recovered source URLs follow the original download rule:

`https://ucsf-idl-dataset.s3.amazonaws.com/{prefix}/{document_id}/{filename}`

The prefix consists of the first four characters of the document identifier separated by forward slashes.

Source URLs were verified against the original downloader and metadata. Live network availability was not tested during submission preparation.

### 12.4.3 — Chosen Fields and Submission Schemas

The original five selected invoice fields were preserved:

- invoice_date
- invoice_number
- total_amount
- amount_due
- purchase_order

The field selection rationale, development coverage, aliases, and document-level aggregation policy were recorded in:

`artifacts/chosen_fields.json`

The following JSON Schema Draft 2020-12 contracts were created:

- `schemas/extraction.schema.json`
- `schemas/grounded_proposal.schema.json`

The document extraction schema requires one record per PDF containing the document identifier, filename, actual source URL, and all five selected fields.

Field values are represented as nonempty strings or null.

The grounded proposal schema preserves individual extracted occurrences, including raw and normalized values, page number, bounding box, image dimensions, confidence, implementation version, and source prediction references.

### 12.4.4 — Deterministic Document-Level Aggregation

A deterministic aggregation policy was introduced to convert multiple grounded field occurrences into one document-level value per selected field.

The selection priorities are:

1. Prefer candidates containing a nonempty normalized value.
2. Prefer candidates from the original first page.
3. Prefer higher available confidence.
4. Prefer the earlier page.
5. Prefer the uppermost bounding-box position.
6. Prefer the leftmost bounding-box position.
7. Resolve remaining ties using the lexicographically smallest proposal identifier.

The normalized value is used when available; otherwise, the raw extracted value is retained.

Fields without candidates are represented as null.

All original grounded occurrences are preserved separately. The aggregation policy does not invent values, perform arithmetic reconstruction, merge total amount with amount due, or discard alternative grounded occurrences.

This policy was introduced during submission preparation and has not been independently scored against ground truth.

### 12.4.5 — Implementation

The following implementation files were created:

- `src/prepare_submission_metadata.py`
- `src/export_submission.py`
- `src/validate_submission_exports.py`
- `tests/test_export_submission.py`

The metadata preparation script generates the chosen-field artifact, source URL mapping, and submission schemas.

The submission exporter combines the original first-page predictions with the separately frozen additional-page extraction outputs.

The exporter preserves source prediction paths, source record indices, source field indices, original page dimensions, and deterministic proposal identifiers.

Additional-page proposals are explicitly marked as belonging to the post-evaluation extension.

Separate page processing logs and document selection provenance records were generated.

Input and output fingerprints are recorded in the export manifest. Existing finalized artifacts cannot be overwritten.

### 12.4.6 — Automated Testing

The dedicated submission exporter test suite contained 127 tests.

All 127 dedicated tests passed.

An initial full regression invocation encountered duplicate test discovery because historical source inspection directories contained copies of existing test modules.

The duplicate directories contained 16 and 19 copied test files respectively.

The issue was resolved by explicitly restricting pytest discovery to the authoritative `tests/` directory.

No frozen configuration, dependency, or existing test implementation was modified.

Final regression command:

```powershell
uv run pytest .\tests -q
```

Final regression result:

- Tests passed: 882
- Subtests passed: 21
- Failed tests: 0
- Execution time: 18.41 seconds

### 12.4.7 — Submission Artifact Generation

Generation command:

```powershell
uv run python .\src\export_submission.py --apply
```

The export completed successfully.

| Dataset | Method | Extraction records | Grounded proposals | Page logs |
|---|---|---:|---:|---:|
| Development | Baseline | 200 | 577 | 310 |
| Development | Improved | 200 | 750 | 310 |
| Test | Baseline | 150 | 428 | 231 |
| Test | Improved | 150 | 612 | 231 |
| Total | | 700 | 2367 | 1082 |

The 2367 grounded proposals consist of 1820 original first-page occurrences and 547 additional-page occurrences.

The following output categories were generated:

- Four document extraction JSONL files.
- Four grounded proposal JSONL files.
- Four page processing log JSONL files.
- Four document selection provenance JSONL files.
- One export manifest.

The previously generated source URL mapping was preserved.

All 1082 method-page records had successful processing status.

All 219 registered input fingerprints and all 16 output fingerprints were independently verified.

A repeated export attempt was rejected with exit code 1. All 18 existing submission files remained byte-for-byte unchanged.

### 12.4.8 — Independent Semantic Validation

A separate validator was implemented without importing the submission exporter.

Validation commands:

```powershell
uv run python .\src\validate_submission_exports.py

uv run python .\src\validate_submission_exports.py --write-report
```

The validator independently checked:

- JSON Schema compliance.
- Frozen dataset membership.
- Complete document and page coverage.
- Source URL and filename correspondence.
- Source occurrence preservation.
- Raw and normalized value correspondence.
- Bounding-box coordinates and page dimensions.
- Deterministic proposal identifiers.
- Implementation version provenance.
- Page processing status and source references.
- Document aggregation policy.
- Selected proposal identifiers.
- Null-field accounting.
- Input and output fingerprints.

Both read-only validation and permanent report generation passed.

| Validation metric | Result |
|---|---:|
| Unique documents | 350 |
| Unique pages | 541 |
| Source URLs verified | 350 |
| Extraction records | 700 |
| Grounded proposals | 2367 |
| Unique proposal identifiers | 2367 |
| Source occurrences verified | 2367 |
| Page processing logs | 1082 |
| Selection provenance records | 700 |
| Document field slots | 3500 |
| Selected values | 1686 |
| Null values | 1814 |
| Additional-page selected values | 64 |
| Input fingerprints verified | 219 |
| Output fingerprints verified | 16 |

The permanent validation report is:

`artifacts/submission/validation_report_v1.json`

Report size: 42139 bytes.

Report SHA256:

`bd624a0b0d3375f340935033dabc19eda097a68c7eb43a944c53f963a3440307`

Export manifest SHA256:

`439d1f4e20f402a7300e8d5d7e842322c235211817b1df8831acc89acae5b969`

Independent validator SHA256:

`1ec65121cb7adbc36450a2244010206629a095da290925122fa463cc0d427462`

A repeated validation report generation attempt was rejected with exit code 1. The original validation report fingerprint remained unchanged.

### 12.4.9 — Final Submission Extraction Statistics

| Metric | Baseline | Improved |
|---|---:|---:|
| Documents | 350 | 350 |
| Pages covered | 541 | 541 |
| Original first-page proposals | 772 | 1048 |
| Additional-page proposals | 233 | 314 |
| Total grounded proposals | 1005 | 1362 |
| Selected document-level values | 806 | 880 |
| Null field slots | 944 | 870 |
| Documents without selected values | 20 | 11 |
| Additional-page selected values | 34 | 30 |

The improved method generated 357 more grounded proposals, representing a 35.52% increase in proposal volume.

The improved method populated 74 additional document-level field slots, representing a 9.18% relative increase in selected values.

Document-level field availability increased from 46.06% to 50.29%.

These statistics describe prediction volume and availability, not independently measured extraction accuracy.

### 12.4.10 — Final Artifact Inventory

The submission directory contains 19 files:

- 4 extraction JSONL files.
- 4 grounded proposal JSONL files.
- 4 processing log JSONL files.
- 4 selection provenance JSONL files.
- `source_urls.json`
- `export_manifest_v1.json`
- `validation_report_v1.json`

All four JSONL categories contain the following dataset-method combinations:

- `development_baseline.jsonl`
- `development_improved.jsonl`
- `test_baseline.jsonl`
- `test_improved.jsonl`

The original held-out evaluation guard passed after export generation, independent validation, overwrite protection checks, and regression testing.

The original pipeline freeze and additional-page extension freeze remained unchanged.

No previously tracked implementation files or dependencies were modified during submission export preparation.

### Decisions, Observations, and Limitations

The submission export was implemented as a separate compatibility and provenance layer rather than changing the frozen extraction pipeline.

The independent validator verifies semantic correspondence to existing predictions. It does not establish whether the extracted values are correct against invoice ground truth.

The original held-out evaluation remains restricted to first-page annotations and predictions.

The additional-page extraction extension was implemented after the original held-out evaluation. Although all 541 pages are now covered, the extension cannot retroactively satisfy the original requirement to freeze the complete all-page pipeline before held-out evaluation.

Additional-page predictions and document-level aggregation remain unscored.

Null values indicate that no candidate was selected; they do not establish verified field absence.

Source URL construction was verified against the original download rule, but current network availability was not tested.

The independent validator passed against the complete generated dataset. Dedicated unit tests for the new independent validator were not added in this step; the 882 regression tests include the 127 dedicated exporter tests.

No OCR was executed, no ground-truth annotations were accessed, and no prediction tuning was performed during submission export preparation or validation.

### Next Steps

- Produce Label Studio review change records and captioned evidence.
- Complete the final data contracts documentation.
- Prepare reproducible Jupytext exploration scripts.
- Organize authentic coding-agent traces and process logs.
- Complete the README and architecture documentation.
- Package and verify the public GitHub submission.
- Prepare the live Zoom demonstration and recording evidence.

## Step 12.4.11 — Git Byte-Level Reproducibility Correction

**Date:** 30 December 2026

### Objective

Ensure that fingerprint-protected experiment files retain their exact original bytes when committed to Git and subsequently checked out.

The experiment uses SHA256 fingerprints to protect frozen source code, configurations, predictions, evaluation artifacts, and OCR caches. Git line-ending conversion can invalidate these fingerprints without changing the logical contents of a file.

### Initial Reproducibility Issue

The repository was configured with `core.autocrlf=true` and a default `text=auto` Git attribute.

An initial comparison of local files against committed Git blobs identified three Python source files with different byte-level fingerprints.

A subsequent submission artifact audit verified 238 local fingerprints and identified nine tracked files affected by line-ending normalization.

All differences were confirmed to be exclusively related to CRLF and LF line endings.

No original local fingerprint mismatches or non-line-ending content differences were identified.

### Implementation

A dedicated reproducibility utility was implemented:

`src/preserve_protected_bytes.py`

The utility supports:

- Read-only protected-file auditing.
- Windows and POSIX manifest path normalization.
- Deduplication of canonical repository-relative paths.
- Conflicting fingerprint detection.
- Exact local SHA256 verification.
- Path-specific Git attribute configuration.
- Direct staging of original file bytes without Git text conversion.
- Git index fingerprint verification.
- Committed Git blob fingerprint verification.
- Restoration of attributes and staged entries if preservation fails.

The utility registers fingerprints from the original final pipeline freeze, additional-page extension freeze, submission export manifest, and independent submission validation report.

### Initial Implementation Blocker

Version 1.0 incorrectly rejected Windows-style backslash-separated paths stored in earlier experiment manifests.

The read-only audit, apply operation, and staged verification stopped during fingerprint registration.

No protected files were modified.

Version 1.1 corrected this issue by normalizing Windows and POSIX paths before fingerprint registration.

Thirteen targeted path compatibility checks passed, including valid relative paths and rejection of absolute paths, traversal paths, drive-relative paths, and unsupported wildcard paths.

### Expanded Protected-File Audit

The corrected utility identified 521 unique protected files after combining and deduplicating the registered fingerprint groups.

| Verification metric | Before correction | After correction |
|---|---:|---:|
| Registered protected files | 521 | 521 |
| Verified local fingerprints | 521 | 521 |
| Tracked protected files | 101 | 101 |
| Exact tracked byte matches | 28 | 101 |
| Line-ending mismatches | 73 | 0 |
| Other content mismatches | 0 | 0 |
| Untracked protected files | 420 | 420 |

All 521 local fingerprints matched their original registered values.

### Exact-Byte Preservation

The following command applied the correction:

```powershell
uv run python .\src\preserve_protected_bytes.py --apply
```

The existing `.gitattributes` file was extended with path-specific `-text` attributes for all 521 protected files.

The original raw bytes of 73 affected tracked files were stored directly in Git objects using Git's unfiltered object-writing mechanism.

The corresponding Git index entries were updated while preserving their existing file modes.

Results:

- Protected paths configured: 521
- Tracked files repaired: 73
- Files staged by preservation utility: 74
- Protected local files modified: 0
- Previously untracked artifacts staged: 0

The 74 staged files consisted of the 73 byte-preservation repairs and the `.gitattributes` update.

### Independent Staged Verification

Verification command:

```powershell
uv run python .\src\preserve_protected_bytes.py --verify-staged
```

Results:

- Local fingerprints verified: 521
- Exact-byte Git attributes verified: 521
- Exact tracked Git index matches: 101
- Remaining line-ending mismatches: 0
- Other content mismatches: 0
- Verification passed: True

The three initially affected submission Python files were independently confirmed to have CRLF line endings in both the Git index and working tree, with Git text conversion disabled.

### Original Experiment Integrity

The held-out evaluation guard passed after the Git correction.

The independent submission validator also passed, confirming:

- Unique documents: 350
- Unique pages: 541
- Grounded proposals: 2367
- Document field slots: 3500
- Submission input fingerprints verified: 219
- Submission output fingerprints verified: 16
- Original experiment unchanged: True

The original final pipeline freeze fingerprint remained:

`5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f`

The additional-page extension freeze fingerprint remained:

`93aca95ff45ea7a7a14077de63a2b894566a69c4efe96eab38e01e838019812a`

The permanent submission validation report fingerprint remained:

`bd624a0b0d3375f340935033dabc19eda097a68c7eb43a944c53f963a3440307`

No existing freeze, prediction, evaluation report, dependency, or registered SHA256 fingerprint was regenerated.

### Decisions and Limitations

Path-specific Git attributes were chosen instead of changing the global Windows Git configuration.

The correction preserves original experiment bytes rather than weakening the integrity checks or replacing historical fingerprints.

The large staged Git diff reflects line-ending changes, not modifications to extraction logic.

The 420 untracked protected files remain subject to final repository packaging, redistribution permissions, privacy review, and artifact size considerations.

The preservation utility passed targeted path checks and actual repository execution. A dedicated comprehensive unit test suite for this utility was not created.

Complete fresh-clone reproducibility has not yet been established and will be checked during final repository packaging.

The correction does not change the original first-page scoring scope or resolve the previously documented post-evaluation additional-page limitation.

No new OCR, annotation access, extraction tuning, or evaluation was performed.

## Step 12.5 — Label Studio Review Change Records and Evidence

**Date:** 30 December 2026

### Objective

Produce structured reviewer change records linking original machine-generated proposals to final human-reviewed annotations.

### Implementation

Implemented `src/export_review_changes.py` using the existing Label Studio import tasks, exported annotations, review provenance, and grounded machine proposals.

Original and reviewed regions were linked using Label Studio region identifiers. Original machine proposals were matched using field labels, transcription values, and bounding-box coordinates.

A coordinate comparison tolerance of 0.001 pixels was used.

### Execution

```powershell
uv run python .\src\export_review_changes.py --apply
```

### Results

| Metric | Count |
|---|---:|
| Reviewed documents | 20 |
| Original machine proposals | 47 |
| Final reviewed fields | 67 |
| Total change records | 91 |
| Accepted regions | 18 |
| Rejected regions | 24 |
| Corrected regions | 5 |
| Added regions | 44 |
| Value corrections | 4 |
| Bounding-box corrections | 4 |
| Field label corrections | 1 |
| Net additional fields | 20 |

Correction categories may overlap because a single corrected region can contain multiple changes.

### Generated Artifacts

- `artifacts/label_studio/review_changes/review_changes.jsonl`
- `artifacts/label_studio/review_changes/summary.json`

Change record SHA256:

`f5533406dddba67efdcc5f1f85baea45224329c0ed29aad19e255329303fbc38`

### Validation

- All 10 input fingerprints verified.
- Complete original proposal coverage verified.
- Complete reviewed region coverage verified.
- Reviewer action accounting verified.
- Original input artifacts unchanged.
- Output serialization and round-trip validation passed.
- No held-out test access.
- No ground-truth access.
- No additional OCR or prediction tuning.

### Human Review Evaluation

The existing development review subset evaluation produced the following joint F1 scores:

| Method | Joint F1 |
|---|---:|
| Baseline | 30.43% |
| Improved automated extraction | 34.86% |
| Human-reviewed extraction | 79.07% |

Human review improved joint F1 by 44.21 percentage points over the improved automated extraction on this selected subset.

### Limitations

The change records are retrospective comparisons of original and final regions, not historical Label Studio click events.

Deleted and recreated regions are represented as reject and add actions. Therefore, additions do not necessarily represent previously missed fields.

Human review was AI-assisted and restricted to 20 selected development documents. The subset was not representative of the complete dataset.

Individual action timestamps were not available and were not fabricated.

The original frozen extraction pipeline and held-out evaluation results remain unchanged.

## Step 12.7 — Development Exploration Notebook

**Date:** 30 December 2026

Created `notebooks/01_development_exploration.py` using Jupytext percent-format Python cells.

The notebook consolidates:

- Frozen dataset integrity.
- Development document and page characteristics.
- Selected field annotation coverage.
- Baseline and improved prediction statistics.
- Development evaluation metrics.
- Per-field joint extraction performance.
- Ablation study results.
- Baseline failure analysis.
- Label Studio human review results.

Execution command:

```powershell
uv run python .\notebooks\01_development_exploration.py
```

The notebook executed successfully using existing development artifacts and recorded historical experiment results.

No new OCR, ground-truth evaluation, held-out annotation access, prediction tuning, or dependency changes were required.

The notebook was created retrospectively during submission packaging. It does not represent a contemporaneous exploration notebook created before the original experiments. Historical experiment chronology remains documented in the earlier PROCESS.md sections.

The original frozen extraction pipeline and evaluation results remain unchanged.

## Step 12.8 — AI Agent Trace Documentation

**Date:** 30 December 2026

Documented the AI-assisted engineering workflow in `agent_traces/README.md`.

Requested the official ChatGPT account data export and received confirmation that the export was being prepared.

### Blocker

The official export may take several days to become available, potentially exceeding the assignment deadline.

### Decision

Continue with final repository documentation, artifact packaging and demonstration preparation rather than waiting for the export.

Genuine conversation records remain available in ChatGPT. Manual preservation of original conversation content is an alternative if the official export is delayed.

No synthetic agent traces or fabricated conversation records were generated.

### Status

Agent trace documentation is completed. The genuine JSONL conversation export remains pending.

No extraction code, frozen predictions, evaluation results or dependencies were modified.
