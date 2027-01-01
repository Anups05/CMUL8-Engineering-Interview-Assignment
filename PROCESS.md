# Engineering process — CMUL8 invoice extraction

I developed the baseline and improved extraction methods on the development split before evaluating the original frozen pipeline on the test split. The detailed experiment history is retained in commit `06450b9`.

## Daily log

| Day | Work | Observations and decisions |
|---|---|---|
| 27 Dec 2026 | Set up uv, acquire 350 PDFs and annotations, render pages, review duplicate candidates, freeze the split. | Windows download workflow was needed; 541 pages rendered. Balance page count rather than unverified vendor/quality strata. Next: development analysis. |
| 28 Dec 2026 | Analyze development annotations, select five fields, implement OCR baseline, validate and diagnose failures; start improved OCR and extraction. | Two small annotation dimension mismatches inspected. OCR, field association and localization errors motivated spatial ranking and box refinement. Next: ablations. |
| 29 Dec 2026 | Compare improved variants, select field policy, review 20 development tasks in Label Studio, freeze original pipeline, finalize test predictions and evaluate. | Sparse OCR and box refinement helped; contrast added no aggregate gain. Review subset improved but was AI-assisted. Freeze before original test inference. Next: packaging and coverage audit. |
| 30 Dec 2026 | Complete remaining-page extension, export JSONL and provenance, validate artifacts, prepare documentation, request agent export and simplify the submission repository. | Found original all-page chronology gap; keep original evaluation unchanged and label extension unscored. Agent export and demo pending; reduced submission not yet pushed. |

Active working hours were not tracked separately. Recorded machine runtimes are listed below.

## Step 1 — Project setup

I initialized a Python 3.11 project with `uv` and Git on Windows. I separated source code, local data, schemas, predictions, reports, tests and review evidence instead of putting the entire workflow into one notebook.

The environment uses the committed `pyproject.toml` and `uv.lock`. Tesseract and Label Studio are installed separately. Raw invoices, rendered pages and the local virtual environment are not part of the submission.

## Step 2 — Dataset acquisition

I used the Salesforce INV-CDIP dataset and a Windows-compatible download workflow. The downloader retrieved the PDFs using their dataset identifiers, with retry and validation checks.

| Acquisition result | Count |
|---|---:|
| Expected invoices | 350 |
| Downloaded PDFs | 350 |
| Annotation JSON files | 350 |
| Failed downloads | 0 |

I retained the original document IDs so that predictions, annotations and source URLs could be linked without renaming or guessing document identities.

## Step 3 — Dataset preparation

I rendered the PDFs at 200 DPI and recorded the page dimensions and document identities in `artifacts/image_metadata.json`. The rendered images provide the coordinate system for OCR boxes and Label Studio regions.

| Partition | Documents | Pages |
|---|---:|---:|
| Development | 200 | 310 |
| Test | 150 | 231 |
| Total | 350 | 541 |

The partition counts above describe the split finalized in the next step. Rendering every page did not mean the original extraction experiment processed every page; that distinction became important during the final coverage audit.

## Step 4 — Duplicate analysis and frozen split

- Source: Salesforce INV-CDIP; 350 PDFs and corresponding annotations.
- All pages rendered locally at 200 DPI (541 pages).
- SHA-256 exact duplicate check, 8x8 perceptual hashing (distance threshold 5), visual review of 43 candidate pairs.
- No exact duplicate groups or manually confirmed near-duplicate pairs. Some candidate pairs span the split, because they were classified as different. Duplicate review is not a proof of complete leakage prevention.
- Group-aware selection, seed 42, 100 candidate splits, balanced page-count distribution. Vendor and scan-quality coverage not independently verified.
- Frozen 200/150 split committed at `b36b28a` before extraction experiments. Manifest hash and rationale: [split validation](reports/split_validation.json); [review decisions](artifacts/duplicate_review.json).
- Development annotation analysis selected invoice number/date, total, amount due and purchase order. No held-out annotation values used for original tuning.

The duplicate pass compared 61,075 document pairs. All 43 flagged pairs were reviewed; none were classified as duplicates. The code loads the committed split rather than resampling on each run. Membership, uniqueness, partition sizes and complete document coverage are checked.

## Step 5 — Development annotation analysis and contracts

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

The historical development annotation audit recorded 709 original annotations, 20 invalid boxes, two dimension mismatches, eight heuristic quality flags and one confirmed semantic annotation error. Both dimension differences were one pixel in width. I inspected alignment visually and retained the original reference files rather than silently correcting the ground truth.

### Shared contracts

I defined canonical field names, prediction structure, normalization and evaluation configuration before comparing extraction methods. Dates are normalized where parseable, amounts use decimal strings, and identifiers preserve meaningful punctuation and leading zeros. Missing document-level extractions are represented as null.

Internal predictions retain repeated occurrences and coordinates. The same contracts are used for baseline, improved and reviewed outputs. See [DATA_CONTRACTS.md](DATA_CONTRACTS.md) for schemas, examples, coordinate conversion and matching rules.

## Step 6 — Baseline OCR, extraction and evaluation

### Baseline

I used Tesseract to obtain words, their positions and recognition confidence. The baseline identifies known field labels and searches for plausible nearby values. It normalizes dates, amounts and identifiers before comparison.

The baseline development micro F1 was 49.21% for text, 38.95% for localization and 33.30% for joint correctness. The first baseline results showed that recognizing a word correctly does not necessarily mean assigning it to the correct field. Some values were missed because of OCR errors, while others were assigned to unrelated labels or had incomplete bounding boxes.

### Baseline failure investigation

I inspected 24 selected development failure cases rather than treating every mismatch as an OCR error.

| Primary root cause | Cases |
|---|---:|
| Bounding-box coverage error | 5 |
| Normalization difference | 5 |
| Wrong field association | 5 |
| OCR character error | 3 |
| Ambiguous document | 2 |
| OCR missed value | 2 |
| Unknown | 2 |

These were selected, AI-assisted diagnostic judgments, not estimated failure frequencies across the whole dataset. The findings motivated better spatial association and box refinement rather than replacing the OCR engine immediately.

## Step 7 — Improved extraction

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

## Step 8 — Human-in-the-loop annotation review

I selected 20 development invoices using five categories: low-confidence predictions, sparse predictions, purchase-order predictions, ambiguous candidates and random development documents (four per category). The subset is deliberately difficulty-oriented and is not representative of all invoices.

I installed Label Studio separately, prepared the labeling configuration, imported machine predictions and linked rectangles to their transcriptions. The original page images were used without resizing. The original proposals, reviewed annotations and change records were kept separate. I reviewed labels, boxes and values. Original machine proposals: 47; final reviewed regions: 67. Reconstructed actions: 18 accept, 24 reject, 5 correct, 44 add (91 records). A deletion/recreation is reject plus add, not necessarily a newly missed field.

Joint F1 on that same subset: baseline 30.43%, improved 34.86%, reviewed 79.07%. The results apply to this selected subset. Review was AI-assisted, not independently blinded. No automated held-out predictions were replaced using review results.

[Review comparison](reports/human_review/human_review_comparison_v1/human_review_comparison.md) · [review artifacts](evidence/label_studio/README.md)

The workflow starts with automatically generated bounding boxes and values. In Label Studio I reviewed the proposals, removed incorrect regions, corrected existing fields and added missing ones. The exported annotations were converted back into the prediction format so they could be evaluated using the same metrics as the automated methods.

The [review screenshots](evidence/label_studio/README.md#review-screenshots) show the completed tasks, annotated invoice, field panel and export interface.

## Step 9 — Final pipeline freeze and held-out preparation

I selected the integrated policy using development results. Before authorizing held-out inference, I prepared separate test adapters and checked their behavior against the development implementation.

The historical equivalence checks covered all 200 development documents for extraction, with separate actual OCR equivalence checks on four development documents and two OCR sources. Cache checks exercised valid round trips, invalid identities, corrupt checksums and malformed JSON.

The original freeze records the selected fields, OCR environment, source/configuration fingerprints and evaluation settings. The held-out guard checks these protected inputs before the authorized test workflow.

### Freeze, inference and evaluation chronology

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

## Step 10 — Held-out inference

I ran the frozen baseline and improved methods on the 150 test invoices and saved their predictions before scoring. Both completed without recorded processing failures.

| Inference result (original page-1 scope) | Baseline | Improved |
|---|---:|---:|
| Documents processed successfully | 150 | 150 |
| Failed documents | 0 | 0 |
| Predicted occurrences | 336 | 470 |
| Documents without predictions | 7 | 3 |

A successfully processed document is not necessarily a correctly extracted document. I preserved the saved predictions and their fingerprints rather than changing them after examining test results.

## Step 11 — Held-out evaluation and findings

Original evaluation: 150 attempted/completed/scored, 0 failed, 494 reference occurrences. Baseline 336 predictions; improved 470. Joint F1 36.14% -> 46.68%; joint TP 150 -> 225, FP 186 -> 245, FN 344 -> 269. Purchase order performance regressed. Twelve later diagnostic cases identified wrong association, OCR, candidate selection and geometry issues. No post-test tuning of the original pipeline was performed.

[Held-out comparison](reports/comparison/test/held_out_comparison_v1/held_out_comparison.md) · [failure analysis](reports/failure_analysis/held_out_final_analysis_v1/final_failure_analysis.md)

### How I evaluated the methods

Text evaluation compares normalized values. Localization evaluates bounding-box overlap using an IoU threshold of 0.5. Joint evaluation requires both the correct value and the correct location. One-to-one matching prevents repeated predictions from receiving duplicate credit.

The increase in joint recall is accompanied by more false positives. Purchase order extraction remains particularly difficult because postal box labels and unrelated identifiers can look like order references. These findings point to better field association as a future improvement, rather than further tuning on the test set.

## Step 12 — Complete-page coverage and submission exports

The original scored pipeline processed page 1. During packaging, the all-page requirement was revisited. A separate extension reused the frozen algorithms for 110 additional development pages and 81 additional test pages, with its own freeze before the latter. This was after original test evaluation; it cannot retroactively satisfy all-page processing before the original freeze. All 541 pages per method have successful processing records. Additional-page results and document aggregation remain unscored.

### Final export design

I consolidated the original predictions and separate additional-page predictions into one extraction record per document per method. Grounded proposals retain every predicted occurrence; selection provenance links each selected document-level field back to its proposal. Page logs record the processing outcomes.

| Final saved output | Count |
|---|---:|
| Document-method extraction records | 700 |
| Grounded proposals | 2,367 |
| Page-method processing logs | 1,082 |
| Selection provenance records | 700 |
| Input fingerprints | 219 |
| Output fingerprints | 16 |

The final exports are under `artifacts/submission/`. Their validation establishes correspondence with the underlying saved predictions and manifests, not correctness against ground truth.

## Step 13 — Documentation and reviewer navigation

I organized the README around results, setup, implementation entry points and deliverable links. DATA_CONTRACTS.md contains real extraction and review examples, geometry rules and evaluation commands. The development exploration is provided in Jupytext percent format, with its retrospective timing disclosed.

I preserved the comparison reports, unsuccessful experiments, human-review evidence and frozen artifacts so reviewers can inspect the decisions as well as the final results.

## Step 14 — Submission cleanup and independent checks

I chose local OCR and simple extraction rules rather than a trained VLM or deployed service. During development, the project accumulated intermediate OCR outputs, extraction diagnostics, verification utilities and inspection reports. I retained the essential implementation and experimental results in the final repository while preserving the complete development project separately.

The repository was reduced from 2,530 tracked files to 678 files, a reduction of 73.2%. The original frozen implementation, consolidated predictions, evaluation results and final submission outputs remain unchanged. Some historical experiments require the separately retained intermediate files for regeneration.

I kept local copies of excluded files and backup Git branches. The reduced tracked tree was validated in a temporary clean checkout before committing the cleanup; the temporary checkout was then removed. All four Label Studio WebP screenshots and their README remain tracked. The original PNG versions remain local.

The final documentation check covered 16 tracked Markdown files. The initial link checker incorrectly flagged 13 directory links because of trailing slashes; a corrected check found zero unresolved internal file or directory paths. External URLs and heading anchors were not verified.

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

### Reproduction commands

Run the saved-output checks and regression tests from the repository root:

```powershell
uv sync --locked
uv run python src/held_out_evaluation_guard.py
uv run python src/validate_submission_exports.py
uv run pytest tests -q
```

Scoring saved predictions requires the original reference annotations. See README.md for the separate scoring command and the limitations of the page-coverage verifier.

## Step 15 — Demonstration and final submission

I prepared and recorded the project demonstration to explain the complete engineering workflow, including dataset preparation, frozen split, OCR baseline, improved extraction, development experiments, Label Studio review, held-out evaluation and final structured outputs.

The demonstration navigates the actual implementation and saved experimental evidence. The recording link and timestamped outline are available in [evidence/DEMO.md](evidence/DEMO.md).

The reduced repository was pushed to GitHub after the clean-checkout validation and documentation review. The submission retains the essential source code, experimental results, frozen artifacts, schemas, tests and annotation review evidence.

### AI-assisted development

I used ChatGPT for implementation guidance, code generation, debugging, experiment analysis, visual annotation review and documentation. I executed the commands locally and reviewed the resulting outputs.

The automated extraction pipeline uses local Tesseract OCR and rule-based extraction.

The official ChatGPT conversation export has been requested and is still pending. The export request confirmation and AI usage details are documented in [agent_traces/README.md](agent_traces/README.md). Genuine exported sessions will be included when available, after removing unrelated private information and credentials.

### Remaining limitations

- The original held-out evaluation covers first-page occurrences.
- Additional-page extraction was completed as a separate post-evaluation extension and remains unscored.
- Vendor and scan-quality coverage was not independently established.
- The OCR model parameter count remains unverified.
- Label Studio review was AI-assisted.
- Review changes were reconstructed from original proposals and reviewed exports rather than individual click events.
- Existing screenshots show the review workflow and final annotations, but not every reviewer action individually.
- Active working hours were not recorded separately.
- Full fresh-environment inference and historical experiment regeneration have not been independently verified.
- Invoice-derived text and imagery remain subject to applicable redistribution permissions.

The final system is intended to generate useful extraction suggestions for human verification rather than operate as a fully autonomous financial document processing system.
