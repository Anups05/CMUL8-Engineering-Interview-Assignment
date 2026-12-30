# CMUL8 — AI Engineering Assignment

## Invoice Field Extraction with OCR, Spatial Reasoning and Human-in-the-Loop Review

An end-to-end invoice information extraction system developed using the INV-CDIP dataset, local OCR, spatial candidate generation, confidence-based ranking, bounding-box refinement and human annotation review.

The project emphasizes reproducible experimentation, dataset isolation, grounded predictions, measurable improvements and transparent failure analysis.

## 1. Results at a Glance

| Metric | Baseline | Improved | Improvement |
|---|---:|---:|---:|
| Held-out text micro F1 | 50.12% | 52.28% | +2.16 pp |
| Held-out localization micro F1 | 40.96% | 51.66% | +10.70 pp |
| Held-out joint micro F1 | 36.14% | 46.68% | +10.54 pp |
| Development joint micro F1 | 33.30% | 44.81% | +11.51 pp |
| Human review subset joint F1 | 34.86% (automated improved) | 79.07% (human reviewed) | +44.21 pp |

The improved automated pipeline achieved approximately 29.2% relative improvement in held-out joint F1 over the baseline.

The original evaluation covers first-page annotations. Additional-page extraction and document-level aggregation were completed separately during final packaging and remain unscored.

![Held-out evaluation results](reports/visualizations/final_results_v1/01_held_out_micro_metrics.png)

## 2. Problem Statement

Invoices contain important financial and procurement information in diverse layouts, often with degraded scan quality, inconsistent typography and ambiguous field labels.

The objective is to extract selected invoice fields while preserving their source locations and evaluating both textual correctness and spatial localization.

The implementation addresses:

- OCR-based document understanding.
- Field-specific information extraction.
- Bounding-box localization.
- Confidence-based candidate selection.
- Missing and repeated field occurrences.
- Human-in-the-loop annotation correction.
- Reproducible development and held-out evaluation.
- Structured extraction and grounded proposal exports.

## 3. Dataset

The project uses the Salesforce INV-CDIP dataset.

Dataset repository: https://github.com/salesforce/inv-cdip

Upstream repository commit:

`80a7c2cfb6838f4a02d04257444b528837d6fda9`

### Dataset Distribution

| Property | Development | Held-out test | Total |
|---|---:|---:|---:|
| Documents | 200 | 150 | 350 |
| PDF pages | 310 | 231 | 541 |
| Single-page documents | 159 | 117 | 276 |
| Multipage documents | 41 | 33 | 74 |
| Additional pages beyond page 1 | 110 | 81 | 191 |

The dataset was split before extraction experiments. Exact and perceptual duplicate analysis was used to support document grouping and reduce potential leakage.

The frozen split is available at:

[`artifacts/dataset_split.json`](artifacts/dataset_split.json)

Split commit: `b36b28a`

Split SHA256:

`3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`

The held-out test annotation values were not used for original pipeline development or configuration selection.

## 4. Selected Invoice Fields

Five fields were selected based on development annotation coverage and practical invoice processing relevance.

| Field | Development documents | Coverage | Reason |
|---|---:|---:|---|
| `invoice_date` | 196 | 98% | Accounting periods and invoice chronology |
| `invoice_number` | 190 | 95% | Invoice identification and reconciliation |
| `total_amount` | 116 | 58% | Financial transaction value |
| `amount_due` | 94 | 47% | Outstanding payment obligation |
| `purchase_order` | 44 | 22% | Procurement matching and reconciliation |

Total amount and amount due are treated as distinct fields.

The system does not invent missing values or derive financial values through unsupported arithmetic.

Field definitions and selection rationale:

- [Chosen fields](artifacts/chosen_fields.json)
- [Field configuration](schemas/field_config.json)
- [Data contracts](DATA_CONTRACTS.md)

## 5. System Architecture

```mermaid
flowchart TD
    A[Invoice PDFs] --> B[PDF Rendering and Metadata]
    B --> C[Local Tesseract OCR]
    C --> D[Baseline Rule-Based Extraction]
    C --> E[Alternative Sparse-Text OCR]
    C --> F[Spatial Candidate Generation]
    E --> F
    F --> G[Candidate Scoring and Ranking]
    G --> H[Field-Specific Selection]
    H --> I[Bounding-Box Refinement]
    I --> J[Improved Grounded Predictions]
    D --> K[Evaluation]
    J --> K
    J --> L[Development Label Studio Review]
    L --> M[Human-Reviewed Predictions]
    M --> K
    D --> N[Submission Export]
    J --> N
    N --> O[Extraction JSONL and Grounded Proposals]
```

### Baseline Pipeline

The baseline implementation uses:

- Tesseract OCR word-level text and coordinates.
- Field aliases and rule-based matching.
- Spatial relationships between field labels and values.
- Field-specific normalization.
- Source-grounded bounding boxes.
- Prediction schema validation.

### Improved Pipeline

The improved implementation introduces:

- Alternative OCR configurations.
- Spatial candidate generation.
- Candidate confidence scoring.
- Label and value relationship scoring.
- Cross-source candidate agreement.
- Field-specific OCR selection.
- Bounding-box refinement.
- Candidate deduplication.

The final configuration was selected using development experiments and ablation results.

| Field | Selected OCR policy |
|---|---|
| Invoice date | Control + sparse-text OCR |
| Invoice number | Control + sparse-text OCR |
| Total amount | Control |
| Amount due | Control |
| Purchase order | Control |

Bounding-box refinement remains enabled.

## 6. Models, Tools and Computational Requirements

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Environment management | uv |
| OCR engine | Tesseract 5.5.6.20261219 |
| OCR integration | pytesseract |
| PDF rendering | PyMuPDF |
| Image processing | Pillow, NumPy and SciPy |
| Duplicate analysis | ImageHash |
| Data analysis | pandas |
| Schema validation | jsonschema |
| Human review | Label Studio 1.23.2 |
| Testing | pytest |
| Visualization | Matplotlib |
| Version control | Git |

The extraction pipeline runs locally on CPU and does not require a GPU or paid inference API.

Tesseract uses its trained OCR recognition model rather than a general-purpose large language model. The English traineddata parameter count was not independently established; no unsupported numerical parameter-count claim is made.

Tesseract is distributed under the Apache 2.0 license.

ChatGPT was used for engineering assistance, debugging, documentation and AI-assisted visual review. It is not an inference dependency of the automated extraction pipeline.

## 7. Development Experiments

All original configuration selection and ablation experiments were performed using the 200-document development split.

### Development Micro F1

| Configuration | Text F1 | Localization F1 | Joint F1 |
|---|---:|---:|---:|
| Baseline | 49.21% | 38.95% | 33.30% |
| Control-only improved | 48.28% | 46.78% | 41.22% |
| Contrast OCR | 48.54% | 47.05% | 41.49% |
| Sparse-text OCR | 50.71% | 49.40% | 43.67% |
| All OCR sources | 50.71% | 49.40% | 43.67% |
| Without bounding-box refinement | 50.71% | 39.36% | 34.74% |
| Final integrated field policy | 52.17% | 50.46% | 44.81% |

### Key Observations

- Sparse-text OCR improved candidate recovery.
- Contrast OCR provided no additional aggregate improvement when combined with sparse-text OCR.
- Bounding-box refinement improved localization and joint correctness.
- Field-specific OCR selection reduced unnecessary alternative OCR processing.
- Purchase order extraction remained difficult because unrelated identifiers can resemble valid order references.

![Development ablation results](reports/visualizations/final_results_v1/05_ablation_study.png)

The reproducible retrospective development notebook is available at:

[`notebooks/01_development_exploration.py`](notebooks/01_development_exploration.py)

## 8. Held-Out Evaluation

The original final extraction pipeline was frozen before held-out inference.

Final pipeline freeze commit:

`50c5bb5`

Final freeze SHA256:

`5bc262be0cfc425a14906782800a5f699e43d4ee84d8bf1306b97278c027d88f`

Both baseline and improved predictions were finalized before accessing held-out ground-truth annotations for evaluation.

Held-out inference commit: `20ffe5e`

### Evaluation Coverage

| Property | Baseline | Improved |
|---|---:|---:|
| Attempted documents | 150 | 150 |
| Completed documents | 150 | 150 |
| Failed documents | 0 | 0 |
| Scored documents | 150 | 150 |
| Ground-truth occurrences | 494 | 494 |
| Predicted occurrences | 336 | 470 |

These counts describe the original first-page experiment.

### Joint Extraction Metrics

| Metric | Baseline | Improved |
|---|---:|---:|
| Precision | 44.64% | 47.87% |
| Recall | 30.36% | 45.55% |
| F1 | 36.14% | 46.68% |
| True positives | 150 | 225 |
| False positives | 186 | 245 |
| False negatives | 344 | 269 |

The improved method recovered 75 additional jointly correct occurrences and reduced false negatives by approximately 21.8%.

False positives increased, demonstrating that additional candidate recovery still introduces precision challenges.

### Per-Field Joint F1

| Field | Baseline | Improved |
|---|---:|---:|
| Invoice date | 49.78% | 67.67% |
| Invoice number | 41.60% | 54.49% |
| Total amount | 27.16% | 35.29% |
| Amount due | 24.10% | 25.29% |
| Purchase order | 16.98% | 13.95% |

![Per-field joint F1](reports/visualizations/final_results_v1/03_per_field_joint_f1.png)

The improved method increased joint F1 for four of the five selected fields. Purchase order performance regressed and remains an important improvement opportunity.

### Evaluation Methodology

Three evaluation modes are used:

- **Text:** Exact match after field-specific normalization.
- **Localization:** Correct field and page with bounding-box IoU of at least 0.5.
- **Joint:** Correct normalized text and localization on the correct page.

One-to-one matching prevents repeated predictions from receiving duplicate credit.

Micro and macro precision, recall and F1 are reported. Coordinate-incompatible annotation groups are handled using documented exclusion rules.

See [DATA_CONTRACTS.md](DATA_CONTRACTS.md) for complete evaluation definitions.

## 9. Human-in-the-Loop Review

Label Studio was used to review 20 selected development documents.

The subset included low-confidence predictions, sparse predictions, purchase order cases, ambiguous candidates and randomly selected development documents.

| Review property | Count |
|---|---:|
| Reviewed documents | 20 |
| Original machine proposals | 47 |
| Final reviewed fields | 67 |
| Accepted regions | 18 |
| Rejected regions | 24 |
| Corrected regions | 5 |
| Added regions | 44 |
| Total reconstructed change records | 91 |

### Human Review Evaluation

| Method | Text F1 | Localization F1 | Joint F1 |
|---|---:|---:|---:|
| Baseline | 39.13% | 34.78% | 30.43% |
| Improved automated | 36.70% | 38.53% | 34.86% |
| Human reviewed | 82.17% | 86.82% | 79.07% |

![Human review comparison](reports/visualizations/final_results_v1/06_human_review_comparison.png)

Human review improved joint F1 by 44.21 percentage points over the improved automated extraction on this selected subset.

The review was AI-assisted and not independently blinded. The selected subset is not representative of the complete dataset.

Reviewer change records were reconstructed from original and final regions rather than captured as historical UI events. Deleted and recreated regions are represented as reject and add actions.

Review artifacts:

- [Label Studio evidence documentation](evidence/label_studio/README.md)
- [Review configuration](configs/label_studio/invoice_review.xml)
- [Original review manifest](artifacts/label_studio/imports/review_manifest_v1.json)
- [Annotation export](artifacts/label_studio/exports/human_review_export_v1.json)
- [Reviewer change records](artifacts/label_studio/review_changes/review_changes.jsonl)
- [Review summary](artifacts/label_studio/review_changes/summary.json)

## 10. Complete PDF Page Coverage

During final assignment auditing, the original first-page experiment was identified as incomplete with respect to the requirement to process every PDF page.

A separate additional-page extraction extension was implemented to address this coverage gap.

The original frozen pipeline, predictions and evaluation results were preserved.

| Coverage | Baseline | Improved |
|---|---:|---:|
| Documents processed | 350 | 350 |
| Pages processed | 541 | 541 |
| First-page proposals | 772 | 1,048 |
| Additional-page proposals | 233 | 314 |
| Total grounded proposals | 1,005 | 1,362 |

Across both methods, the final submission contains 1,082 successful method-page processing records.

The additional-page extension was frozen before processing the remaining 81 test pages. However, this occurred after the original held-out evaluation.

Therefore:

- The original first-page evaluation remains the scored experiment.
- Additional-page extraction is an unscored extension.
- Document-level aggregation is unscored.
- The extension does not retroactively satisfy the original all-page freeze-before-test chronology.
- Increased proposal counts are not interpreted as increased accuracy.

[Complete page coverage verification](reports/page_coverage_extension/complete_page_coverage_v1.json)

## 11. Submission Outputs

The final extraction artifacts provide document-level JSONL records and separate grounded proposal records.

### Document-Level Extraction

Each record contains:

- Document ID.
- PDF filename.
- Original source URL.
- All five selected fields as strings or null.

### Grounded Proposals

Every extracted occurrence retains:

- Unique proposal ID.
- Document and field identifiers.
- Raw and normalized values.
- Page number.
- Pixel-coordinate bounding box.
- Image dimensions.
- Confidence.
- Model and rule provenance.
- Source prediction references.

Repeated occurrences are preserved in the grounded proposal artifacts.

### Artifact Inventory

| Artifact type | Records |
|---|---:|
| Document-level extraction records | 700 |
| Grounded proposals | 2,367 |
| Page processing logs | 1,082 |
| Document selection provenance | 700 |
| Human review change records | 91 |

### Extraction Files

| Split and method | Extraction JSONL | Grounded proposals |
|---|---|---|
| Development baseline | [JSONL](artifacts/submission/extractions/development_baseline.jsonl) | [Proposals](artifacts/submission/grounded_proposals/development_baseline.jsonl) |
| Development improved | [JSONL](artifacts/submission/extractions/development_improved.jsonl) | [Proposals](artifacts/submission/grounded_proposals/development_improved.jsonl) |
| Test baseline | [JSONL](artifacts/submission/extractions/test_baseline.jsonl) | [Proposals](artifacts/submission/grounded_proposals/test_baseline.jsonl) |
| Test improved | [JSONL](artifacts/submission/extractions/test_improved.jsonl) | [Proposals](artifacts/submission/grounded_proposals/test_improved.jsonl) |

Additional artifacts:

- [Source URL mapping](artifacts/submission/source_urls.json)
- [Processing logs](artifacts/submission/processing_logs/)
- [Selection provenance](artifacts/submission/selection_provenance/)
- [Export manifest](artifacts/submission/export_manifest_v1.json)
- [Independent validation report](artifacts/submission/validation_report_v1.json)

## 12. Failure Analysis

The final held-out diagnostic review identified several remaining failure categories.

| Root cause | Selected cases |
|---|---:|
| Wrong field association | 5 |
| OCR recognition failure | 2 |
| Normalization failure | 1 |
| Extraction rule failure | 1 |
| Candidate selection failure | 1 |
| Candidate generation failure | 1 |
| Bounding-box extent mismatch | 1 |

These 12 cases were selected for diagnostic inspection and do not represent the statistical distribution of all errors.

The failure analysis was AI-assisted and was not independently human-verified.

![Held-out failure categories](reports/visualizations/final_results_v1/08_root_cause_distribution.png)

Potential future improvements include:

- Stronger field-specific semantic constraints.
- Better distinction between purchase orders and unrelated identifiers.
- Improved handling of degraded scans.
- More robust monetary and date normalization.
- Better candidate ambiguity resolution.
- Page-aware ground-truth annotations and all-page evaluation.
- Confidence calibration and selective human review.

No held-out prediction tuning was performed after inspecting the original test evaluation.

## 13. Repository Structure

```text
.
├── README.md
├── PROCESS.md
├── DATA_CONTRACTS.md
├── pyproject.toml
├── uv.lock
├── src/
├── tests/
├── schemas/
├── configs/
│   └── label_studio/
├── notebooks/
├── artifacts/
│   ├── dataset_split.json
│   ├── chosen_fields.json
│   ├── freezes/
│   ├── predictions/
│   ├── label_studio/
│   ├── page_coverage_extension/
│   └── submission/
├── reports/
├── evidence/
└── agent_traces/
```

Large source documents, rendered invoice images, local databases and other restricted or machine-specific artifacts are not intended for unrestricted public redistribution.

The source URL mapping and documented dataset provenance support dataset reconstruction.

## 14. Installation and Reproducibility

### Prerequisites

- Python 3.11.
- uv.
- Git.
- Tesseract OCR with English traineddata.
- Sufficient local disk space for PDFs, rendered pages and OCR artifacts.

The project was developed and tested using Windows PowerShell.

### Install Python Dependencies

```powershell
uv sync --locked
```

### Verify Environment

```powershell
uv run python --version
uv pip check
uv lock --check
tesseract --version
tesseract --list-langs
```

Tesseract must be installed separately and available to the OCR implementation.

### Execute Development Exploration

```powershell
uv run python .\notebooks\01_development_exploration.py
```

### Run Regression Tests

```powershell
uv run pytest .\tests -q
```

The last full recorded regression run before final documentation and review-change packaging passed 882 tests and 21 subtests.

### Verify Final Submission

```powershell
uv run python .\src\validate_submission_exports.py
```

### Verify Page Coverage

```powershell
uv run python .\src\verify_complete_page_coverage.py
```

### Verify Held-Out Evaluation Authorization

```powershell
uv run python .\src\held_out_evaluation_guard.py
```

### Original Held-Out Inference Command

```powershell
uv run python .\src\run_held_out.py --run-id held_out_inference_v1 --all-test
```

### Original Held-Out Evaluation Command

```powershell
uv run python .\src\evaluate_held_out.py --run-id held_out_evaluation_v1 --apply
```

These original execution commands are recorded for reproducibility. Existing immutable run directories must not be overwritten.

Full experiment replay requires the original dataset, required local caches and fingerprint-protected artifacts. Read-only validation commands also require their referenced inputs to be present.

Fresh-clone reproducibility depends on final artifact packaging and the availability of permitted external dataset resources.

## 15. Processing Time and Resource Usage

| Experiment | Recorded processing time |
|---|---:|
| Full improved development experiment | 235.82 seconds |
| Final integrated development policy | 132.57 seconds |
| Original held-out inference, both methods, end-to-end | 198.10 seconds |
| Additional development page extraction | 201.90 seconds |
| Additional test page extraction | 144.61 seconds |
| Original held-out evaluation | 4.69 seconds |

The integrated development policy reduced recorded processing time by approximately 43.8% compared with the full improved configuration.

Timing scopes differ across experiments. Cached extraction-only timings must not be directly compared with timings that include OCR.

The automated pipeline is CPU-based. GPU inference was not used, and peak GPU memory was not measured.

Vendor-level performance breakdowns were not established because reliable vendor grouping metadata was unavailable.

## 16. Integrity and Experiment Chronology

| Milestone | Git commit |
|---|---|
| Frozen dataset split | `b36b28a` |
| Baseline implementation and evaluation | `f9c9090` |
| Improved development candidate | `2c1510e` |
| Human review | `879982f` |
| Final original pipeline freeze | `50c5bb5` |
| Held-out prediction finalization | `20ffe5e` |
| Held-out evaluation | `1d73a9c` |
| Additional-page extension freeze | `aa81bff` |
| Complete page coverage verification | `5028cd5` |
| Submission artifact export | `77ed3c9` |
| Protected byte preservation | `4ab3988` |
| Reviewer change records | `3220880` |
| Final data contracts | `e8f2173` |
| Development exploration notebook | `4fdd37a` |
| AI trace documentation | `7a05267` |

SHA256 fingerprints, schema validation, frozen configurations, explicit dataset membership checks and immutable output directories were used to protect experiment integrity.

These safeguards support local reproducibility and accidental leakage prevention. They are not an adversarial security boundary.

## 17. Documentation and Evidence

| Deliverable | Location |
|---|---|
| Engineering process and decisions | [PROCESS.md](PROCESS.md) |
| Data contracts and validation | [DATA_CONTRACTS.md](DATA_CONTRACTS.md) |
| Development exploration | [Jupytext notebook](notebooks/01_development_exploration.py) |
| Held-out evaluation | [Evaluation reports](reports/evaluation/test/held_out_evaluation_v1/) |
| Method comparison | [Comparison report](reports/comparison/test/held_out_comparison_v1/held_out_comparison.md) |
| Failure analysis | [Failure report](reports/failure_analysis/held_out_final_analysis_v1/final_failure_analysis.md) |
| Final visualizations | [Visualizations](reports/visualizations/final_results_v1/) |
| Label Studio evidence | [Review documentation](evidence/label_studio/README.md) |
| AI-assisted workflow | [Agent traces](agent_traces/README.md) |
| Demonstration | [Demo documentation](evidence/DEMO.md) |

The demonstration link and recording details will be finalized after recording.

## 18. AI Assistance Disclosure

ChatGPT was used extensively for implementation guidance, code generation, debugging, experiment interpretation and documentation.

The candidate executed commands locally, inspected outputs, reviewed implementations and reported execution results.

The official ChatGPT conversation export was requested on 30 December 2026. The export was still pending during final documentation.

Genuine JSONL conversation traces remain an outstanding requirement until the original conversation records are obtained and packaged.

No synthetic agent conversations or fabricated timestamps are included.

## 19. Known Limitations

- The original scored experiment covers first-page annotations rather than all PDF pages.
- Additional-page extraction was completed after the original held-out evaluation.
- Additional-page predictions and document-level aggregation remain unscored.
- Purchase order extraction performance regressed on the held-out split.
- Human review was AI-assisted and used a selected development subset.
- Reviewer action records are retrospective region comparisons.
- The Jupytext notebook was prepared retrospectively.
- Source URLs were reconstructed and verified against the original download rule but were not checked for current network availability.
- OCR model parameter count was not independently established.
- Genuine AI conversation exports remain pending.
- Public redistribution of original invoice imagery and associated information is subject to applicable permissions.

These limitations are retained to distinguish verified results from untested assumptions and outstanding requirements.

## 20. Conclusion

The project demonstrates a reproducible invoice extraction workflow combining local OCR, spatial reasoning, field-specific candidate selection, grounded predictions and human review.

The improved automated method increased original held-out joint F1 from 36.14% to 46.68%, with substantial improvements in invoice date and invoice number extraction.

Human review further demonstrated the value of targeted correction on a selected development subset.

The final submission provides complete PDF page processing coverage, structured extraction JSONL files, grounded proposals, reviewer change records, evaluation reports and integrity verification artifacts.

The original scored results and subsequent unscored coverage extension are explicitly distinguished throughout the documentation.

## Dataset Attribution

INV-CDIP dataset: Salesforce Research.

https://github.com/salesforce/inv-cdip

The upstream dataset repository identifies its dataset license as Creative Commons Attribution-NonCommercial 4.0. Underlying document imagery may be subject to separate rights and restrictions.

This project was developed for the CMUL8 AI Engineering Internship selection assignment.
