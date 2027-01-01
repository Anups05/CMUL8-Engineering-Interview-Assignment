# CMUL8 — Invoice understanding and extraction

Offline invoice field extraction using Tesseract OCR, spatial rules and human review in Label Studio. The goal is to generate grounded suggestions that reduce manual annotation effort, not to automate payment decisions.

![Held-out F1 comparison](reports/visualizations/final_results_v1/01_held_out_micro_metrics.png)

## Results

| Micro F1 | Development baseline | Development improved | Test baseline | Test improved |
|---|---:|---:|---:|---:|
| Text | 49.21% | 52.17% | 50.12% | 52.28% |
| Localization | 38.95% | 50.46% | 40.96% | 51.66% |
| Joint | 33.30% | 44.81% | 36.14% | 46.68% |

Joint F1 improved by **10.54 percentage points** on 150 held-out invoices. Joint true positives increased from 150 to 225; false positives increased from 186 to 245 and false negatives decreased from 344 to 269.

Label Studio review on a selected 20-document development subset improved joint F1 from 34.86% (automated) to 79.07% (reviewed). This is AI-assisted review performance, not automated test performance.

**Scope:** The original experiment scored first-page occurrences. A separate post-evaluation extension processes the remaining pages, giving 350 invoices / 541 pages of coverage for each method. Additional-page predictions and document-level aggregation are unscored; the original all-page-before-freeze chronology was not met.

## Dataset and selected fields

[INV-CDIP](https://github.com/salesforce/inv-cdip): 350 labeled documents; 200 development (310 pages), 150 held-out test (231 pages).

| Field | Development document coverage | Rationale |
|---|---:|---|
| `invoice_number` | 95% | Identification |
| `invoice_date` | 98% | Accounting chronology |
| `total_amount` | 58% | Invoice total |
| `amount_due` | 47% | Outstanding balance |
| `purchase_order` | 22% | Procurement matching |

[Chosen fields](artifacts/chosen_fields.json) · [Frozen split](artifacts/dataset_split.json) · [Split validation](reports/split_validation.json)

Split commit: `b36b28a`. Group-aware selection used seed 42, SHA-256 duplicate detection, all-page perceptual hashes and visual review of 43 candidate pairs. Page-count balance was the layout proxy. Vendor and scan-quality coverage were not verified; no pairs were classified as duplicates by the review. This does not guarantee absence of near-duplicates. Development and test commands enforce the manifest membership; no test annotations were used to select the original configuration.

Final original solution commit: `50c5bb5`; [freeze manifest](artifacts/freezes/final_pipeline_v1.json). Predictions finalized at `20ffe5e` before scoring; held-out evaluation at `1d73a9c`. See [PROCESS.md](PROCESS.md) for chronology.

## How it works

```mermaid
flowchart LR
    A[PDF pages] --> B[Tesseract OCR]
    B --> C[Baseline: label and nearby value]
    B --> D[Improved: alternate OCR and spatial candidates]
    D --> E[Rank and refine boxes]
    C --> F[Saved predictions]
    E --> F
    F --> G[Evaluation]
    F --> H[Offline Label Studio review]
    F --> I[Extraction JSONL and grounded proposals]
```

Baseline: OCR tokens, field aliases, value patterns and nearby text. Improved: spatial candidates, confidence and label/relation scores, agreement and bounding-box refinement. Use control OCR plus sparse-text OCR for invoice date/number; control OCR for the other fields. See the [ablation report](reports/ablation/development/ablation_dev_v1/ablation_report.md) for the unsuccessful variants and the rationale.

## Reviewer navigation

The repository contains the core extraction pipeline, supporting evaluation utilities, consolidated predictions and essential experimental evidence. Intermediate held-out OCR caches, per-document diagnostics and historical development utilities are retained separately rather than included in the final submission.

| Area | Start here |
|---|---|
| OCR and baseline | [ocr_engine.py](src/ocr_engine.py), [baseline_extractor.py](src/baseline_extractor.py) |
| Improved extraction | [improved_extractor.py](src/improved_extractor.py), [spatial_candidates.py](src/spatial_candidates.py), [candidate_scoring.py](src/candidate_scoring.py), [bbox_refinement.py](src/bbox_refinement.py) |
| Test inference and scoring | [run_held_out.py](src/run_held_out.py), [evaluate_held_out.py](src/evaluate_held_out.py), [evaluation_metrics.py](src/evaluation_metrics.py) |
| Label Studio | [prepare_label_studio_tasks.py](src/prepare_label_studio_tasks.py), [convert_label_studio_annotations.py](src/convert_label_studio_annotations.py) |
| Final exports | [additional_page_extractor.py](src/additional_page_extractor.py), [export_submission.py](src/export_submission.py), [validate_submission_exports.py](src/validate_submission_exports.py) |

`notebooks/`: retrospective development exploration; `schemas/`: contracts/configuration; `artifacts/`: saved predictions and review outputs; `reports/`: evaluation and experiments; `evidence/`: demonstrations; `tests/`: regression tests.

## Setup and replay

Python 3.11.6 and Windows PowerShell were used originally. Automated extraction runs on CPU; no paid inference API or GPU is required. Install Tesseract with English traineddata separately. Original OCR engine: Tesseract 5.5.6.20261219 (Apache-2.0); English traineddata fingerprint is in the freeze artifacts. Its parameter count has not been established. Label Studio 1.23.2 was installed separately. No additional learned extraction model was trained.

```powershell
uv sync --locked
uv run python --version
tesseract --version
uv run python src/held_out_evaluation_guard.py
uv run python notebooks/01_development_exploration.py
uv run pytest tests -q
```

For scoring, obtain the original dataset annotations from the upstream INV-CDIP repository (original upstream commit recorded as `80a7c2cfb6838f4a02d04257444b528837d6fda9`), place the unchanged JSON files under `data/annotations/{id}.json`, and retain the committed manifests. For full inference or visual review, obtain PDFs using [source URL mapping](artifacts/submission/source_urls.json), then prepare the matching rendered pages at 200 DPI in a separate working copy. The original PDFs and rendered pages are not included in the repository. Do not regenerate or overwrite frozen metadata or historical run directories.

Score saved predictions with a **new run ID** (no inference required):

```powershell
uv run python src/evaluate_held_out.py --run-id reviewer_replay_v1 --apply
```

Saved-output validation on the original environment:

```powershell
uv run python src/validate_submission_exports.py
uv run python src/verify_complete_page_coverage.py
```

Portability limitation: the independent submission validator currently reads Windows-style paths; page-coverage validation also compares the live OCR environment with the frozen environment. The submission validator passed in the reduced Windows checkout without the excluded intermediate files. The separate page-coverage verifier requires a compatible OCR environment and its required inputs. A separate Linux audit of committed files passed the held-out guard; replay with original annotations reproduced the saved scores (floating-point rounding only). It did not establish full cross-platform inference reproducibility.

## Outputs and deliverables

| Deliverable | Location |
|---|---|
| Development baseline / improved extraction | [Baseline](artifacts/submission/extractions/development_baseline.jsonl) / [improved](artifacts/submission/extractions/development_improved.jsonl) |
| Held-out baseline / improved extraction | [Baseline](artifacts/submission/extractions/test_baseline.jsonl) / [improved](artifacts/submission/extractions/test_improved.jsonl) |
| Grounded proposals and processing logs | [Proposals](artifacts/submission/grounded_proposals/) / [page logs](artifacts/submission/processing_logs/) / [selection provenance](artifacts/submission/selection_provenance/) |
| Original occurrence-level predictions | [Development baseline](artifacts/predictions/baseline/development/baseline_dev_v1/predictions.json) / [development improved](artifacts/predictions/improved/development/field_policy_integrated_dev_v1/predictions.json) / [test](artifacts/predictions/held_out/held_out_inference_v1/) |
| Evaluation and disagreements | [Held-out results](reports/evaluation/test/held_out_evaluation_v1/) / [comparison](reports/comparison/test/held_out_comparison_v1/held_out_comparison.md) / [failure analysis](reports/failure_analysis/held_out_final_analysis_v1/final_failure_analysis.md) |
| Development exploration and experiments | [Jupytext](notebooks/01_development_exploration.py) / [ablations](reports/ablation/development/ablation_dev_v1/) / [baseline failures](reports/failure_analysis/baseline_failures_v1/review_summary.md) |
| Human review | [Configuration](configs/label_studio/invoice_review.xml) / [tasks](artifacts/label_studio/imports/label_studio_tasks_v1/tasks.json) / [export](artifacts/label_studio/exports/human_review_export_v1.json) / [changes](artifacts/label_studio/review_changes/review_changes.jsonl) / [review evidence](evidence/label_studio/README.md) / [comparison](reports/human_review/human_review_comparison_v1/human_review_comparison.md) |
| Contracts and integrity | [DATA_CONTRACTS.md](DATA_CONTRACTS.md) / [schemas](schemas/) / [export manifest](artifacts/submission/export_manifest_v1.json) / [validation](artifacts/submission/validation_report_v1.json) / [all-page coverage](reports/page_coverage_extension/complete_page_coverage_v1.json) |
| Process, AI use and demonstration | [PROCESS.md](PROCESS.md) / [agent traces status](agent_traces/README.md) / [Project demonstration](evidence/DEMO.md) |

Four extraction files contain 700 document-method records; 2,367 proposals and 1,082 page-method logs are preserved. Original references remain external. Evaluation matches normalized values one-to-one, with joint correctness requiring the correct page and IoU >= 0.50.

## Limitations and next steps

Purchase order joint F1 fell from 16.98% to 13.95%; postal-box labels and unrelated identifiers cause false positives. Handwriting, poor OCR and ambiguous fields still need manual review. Stronger candidate semantics and handwriting recognition are potential improvements.

The exploration notebook is retrospective. The original evaluation is first-page-only; later all-page extraction and aggregation remain unscored. Human review was AI-assisted. The reduced submission was validated from a separate clean checkout using the existing Windows Python environment. The held-out evaluation guard and independent submission validator passed, along with 882 tests and 21 subtests. These checks establish integrity and consistency of the saved outputs, not production accuracy or full regeneration of historical experiments.

The project demonstration has been recorded. The recording link and timestamped outline are provided in evidence/DEMO.md. The official ChatGPT conversation export has been requested and is still pending. Screenshot coverage is incomplete, active working hours were not recorded separately, and the OCR model parameter count is unverified. Invoice-derived text and imagery remain subject to applicable redistribution permissions.

Dataset attribution: Salesforce INV-CDIP. The upstream repository describes its dataset license as CC BY-NC 4.0; verify underlying document permissions separately.
