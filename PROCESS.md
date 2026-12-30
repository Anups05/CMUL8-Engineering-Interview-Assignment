# Engineering process

I developed the baseline and improved extraction methods on the development split before evaluating the original frozen pipeline on the test split. The detailed experiment history is retained in commit `06450b9`.

## Daily log

| Day | Work | Observations and decisions |
|---|---|---|
| 27 Dec 2026 | Set up uv, acquire 350 PDFs and annotations, render pages, review duplicate candidates, freeze the split. | Windows download workflow was needed; 541 pages rendered. Balance page count rather than unverified vendor/quality strata. Next: development analysis. |
| 28 Dec 2026 | Analyze development annotations, select five fields, implement OCR baseline, validate and diagnose failures; start improved OCR and extraction. | Two small annotation dimension mismatches inspected. OCR, field association and localization errors motivated spatial ranking and box refinement. Next: ablations. |
| 29 Dec 2026 | Compare improved variants, select field policy, review 20 development tasks in Label Studio, freeze original pipeline, finalize test predictions and evaluate. | Sparse OCR and box refinement helped; contrast added no aggregate gain. Review subset improved but was AI-assisted. Freeze before original test inference. Next: packaging and coverage audit. |
| 30 Dec 2026 | Complete remaining-page extension, export JSONL and provenance, validate artifacts, prepare documentation, request agent export and simplify the submission repository. | Found original all-page chronology gap; keep original evaluation unchanged and label extension unscored. Agent export and demo pending; reduced submission not yet pushed. |

Active working hours were not tracked separately. Recorded machine runtimes are listed below.

## Dataset and split

- Source: Salesforce INV-CDIP; 350 PDFs and corresponding annotations.
- All pages rendered locally at 200 DPI (541 pages).
- SHA-256 exact duplicate check, 8x8 perceptual hashing (distance threshold 5), visual review of 43 candidate pairs.
- No exact duplicate groups or manually confirmed near-duplicate pairs. Some candidate pairs span the split, because they were classified as different. Duplicate review is not a proof of complete leakage prevention.
- Group-aware selection, seed 42, 100 candidate splits, balanced page-count distribution. Vendor and scan-quality coverage not independently verified.
- Frozen 200/150 split committed at `b36b28a` before extraction experiments. Manifest hash and rationale: [split validation](reports/split_validation.json); [review decisions](artifacts/duplicate_review.json).
- Development annotation analysis selected invoice number/date, total, amount due and purchase order. No held-out annotation values used for original tuning.

### Field selection and annotation quality

I selected the five fields using development-set coverage and practical invoice-processing needs.

| Field | Development invoices containing the field |
|---|---:|
| Invoice date | 196 |
| Invoice number | 190 |
| Total amount | 116 |
| Amount due | 94 |
| Purchase order | 44 |

Total amount and amount due are kept separate because they may represent different values on the same invoice. Repeated values are retained as separate grounded occurrences. I checked annotation dimensions before evaluating bounding boxes and excluded incompatible document-field groups according to the evaluation rules.

## Experiments

### Baseline

I used Tesseract to obtain words, their positions and recognition confidence. The baseline identifies known field labels and searches for plausible nearby values. It normalizes dates, amounts and identifiers before comparison.

The first baseline results showed that recognizing a word correctly does not necessarily mean assigning it to the correct field. Some values were missed because of OCR errors, while others were assigned to unrelated labels or had incomplete bounding boxes.

### Improved method

I retained the same OCR engine and added spatial candidate generation, candidate ranking and bounding-box refinement. The alternative sparse-text OCR configuration helps recover values that the control configuration misses.

I compared the configurations on the development split rather than selecting a configuration using test results.



| Development configuration | Text F1 | Localization F1 | Joint F1 |
|---|---:|---:|---:|
| Baseline | 49.21% | 38.95% | 33.30% |
| Improved control only | 48.28% | 46.78% | 41.22% |
| Contrast | 48.54% | 47.05% | 41.49% |
| Sparse text | 50.71% | 49.40% | 43.67% |
| All sources | 50.71% | 49.40% | 43.67% |
| Without box refinement | 50.71% | 39.36% | 34.74% |
| Integrated field policy | 52.17% | 50.46% | 44.81% |

- Baseline uses OCR words, aliases, nearby values and field-specific rules.
- Improved method adds spatial candidates, confidence-based ranking, alternate recognition and adaptive box refinement.
- Contrast did not add aggregate gain. Removing box refinement hurt joint correctness. Final field-specific policy uses sparse OCR for dates/IDs and control for monetary fields and purchase orders.
- Baseline diagnostic review: 24 selected cases; see [actual root-cause report](reports/failure_analysis/baseline_failures_v1/review_summary.md). The judgments are AI-assisted.
- The [ablation CSV and report](reports/ablation/development/ablation_dev_v1/) preserve the experiment results and timing scopes.
- The [exploration notebook](notebooks/01_development_exploration.py) was assembled retrospectively, not before implementation.

### Why I selected the integrated policy

Using every OCR variant did not improve aggregate results beyond sparse-text OCR. The final policy combines control and sparse-text recognition for invoice dates and numbers, while retaining control recognition for the other three fields. This keeps the final configuration simpler and avoids unnecessary OCR work.

## Label Studio

Selected 20 development invoices including difficult and randomly selected cases. Imported offline predictions and reviewed labels, boxes and values. Original machine proposals: 47; final reviewed regions: 67. Reconstructed actions: 18 accept, 24 reject, 5 correct, 44 add (91 records). A deletion/recreation is reject plus add, not necessarily a newly missed field.

Joint F1 on that same subset: baseline 30.43%, improved 34.86%, reviewed 79.07%. The results apply to this selected subset. Review was AI-assisted, not independently blinded. No automated held-out predictions were replaced using review results.

[Review comparison](reports/human_review/human_review_comparison_v1/human_review_comparison.md) · [review artifacts](evidence/label_studio/README.md)

The workflow starts with automatically generated bounding boxes and values. In Label Studio I reviewed the proposals, removed incorrect regions, corrected existing fields and added missing ones. The exported annotations were converted back into the prediction format so they could be evaluated using the same metrics as the automated methods.

The [review screenshots](evidence/label_studio/README.md#review-screenshots) show the completed tasks, annotated invoice, field panel and export interface.

## Freeze, inference and evaluation chronology

| Milestone | Commit |
|---|---|
| Frozen split | `b36b28a` |
| Baseline and development failure analysis | `f9c9090` |
| Improved experiments | `2c1510e` |
| Human review | `879982f` |
| Final original implementation freeze | `50c5bb5` |
| Original test predictions finalized | `20ffe5e` |
| First held-out evaluation | `1d73a9c` |
| Remaining-page extension freeze | `aa81bff` |
| Complete page coverage | `5028cd5` |
| Final submission export | `77ed3c9` |
| Complete artifact package | `06450b9` |

Original first test inference and evaluation occurred on 29 Dec, after the original code freeze. Some generated freeze and prediction files were committed during later packaging.

Original evaluation: 150 attempted/completed/scored, 0 failed, 494 reference occurrences. Baseline 336 predictions; improved 470. Joint F1 36.14% -> 46.68%; joint TP 150 -> 225, FP 186 -> 245, FN 344 -> 269. Purchase order performance regressed. Twelve later diagnostic cases identified wrong association, OCR, candidate selection and geometry issues. No post-test tuning of the original pipeline was performed.

[Held-out comparison](reports/comparison/test/held_out_comparison_v1/held_out_comparison.md) · [failure analysis](reports/failure_analysis/held_out_final_analysis_v1/final_failure_analysis.md)

### How I evaluated the methods

Text evaluation compares normalized values. Localization evaluates bounding-box overlap using an IoU threshold of 0.5. Joint evaluation requires both the correct value and the correct location. One-to-one matching prevents repeated predictions from receiving duplicate credit.

The increase in joint recall is accompanied by more false positives. Purchase order extraction remains particularly difficult because postal box labels and unrelated identifiers can look like order references. These findings point to better field association as a future improvement, rather than further tuning on the test set.

## Later extension and scope decisions

The original scored pipeline processed page 1. During packaging, the all-page requirement was revisited. A separate extension reused the frozen algorithms for 110 additional development pages and 81 additional test pages, with its own freeze before the latter. This was after original test evaluation; it cannot retroactively satisfy all-page processing before the original freeze. All 541 pages per method have successful processing records. Additional-page results and document aggregation remain unscored.

I chose local OCR and simple extraction rules rather than a trained VLM or deployed service. During development, the project accumulated intermediate OCR outputs, extraction diagnostics, verification utilities and inspection reports. I retained the essential implementation and experimental results in the final repository while preserving the complete development project separately.

The repository was reduced from 2,530 tracked files to 678 files, a reduction of 73.2%. The original frozen implementation, consolidated predictions, evaluation results and final submission outputs remain unchanged. Some historical experiments require the separately retained intermediate files for regeneration.

## Runtime and environment

| Recorded experiment | Machine runtime |
|---|---:|
| Full improved development | 235.82 s |
| Integrated development policy | 132.57 s |
| Original held-out inference | 198.10 s |
| Additional development pages | 201.90 s |
| Additional test pages | 144.61 s |
| Original held-out scoring | 4.69 s |

Some development runs used cached OCR; scopes differ. CPU-only extraction; peak GPU memory not applicable. Vendor/scan-quality stratified results not established. The recorded Label Studio annotation lead time was about 72 minutes, not necessarily active editing time.

## Final checks and outstanding work

The reduced repository was tested from a separate clean checkout using the existing Windows Python environment. The held-out evaluation guard and independent submission validator both passed. Validation covered 350 documents, 541 unique pages, 2,367 grounded proposals and 235 input/output fingerprints. The regression suite passed 882 tests and 21 subtests.

Saved held-out scoring was also independently replayed on a copy of committed files using the original reference annotations, reproducing the recorded scores to floating-point precision. The submission validator has Windows-path dependencies and the separate page-coverage verifier requires a compatible frozen OCR environment. Full fresh-environment inference and complete regeneration of historical experiments have not been independently verified.

The OCR model parameter count is not established. The official ChatGPT export and demonstration recording are pending. The [Label Studio screenshots](evidence/label_studio/README.md#review-screenshots) cover the review interface and final annotations, but not all four actions individually. The [agent export confirmation](agent_traces/README.md#export-confirmation) documents the pending request.
