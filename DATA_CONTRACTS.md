# Data contracts

## Dataset and fields

The authoritative [split manifest](artifacts/dataset_split.json) assigns 200 development and 150 test IDs, with seed 42 and no overlap. [Selection rationale](PROCESS.md) and [split validation](reports/split_validation.json) record the method. Split SHA-256: `3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`.

Canonical fields: `invoice_number`, `invoice_date`, `total_amount`, `amount_due`, `purchase_order`. Definitions: [field configuration](schemas/field_config.json) and [chosen fields](artifacts/chosen_fields.json).

Local source files: `data/pdfs/{id}.pdf`, `data/annotations/{id}.json`, `data/images/{id}/page_001.png` (and subsequent pages). [Image metadata](artifacts/image_metadata.json) records page dimensions and PDF identity.

## Schema registry

| Contract | Authority |
|---|---|
| Internal occurrence-level predictions | [prediction.schema.json](schemas/prediction.schema.json) |
| One extraction record per PDF | [extraction.schema.json](schemas/extraction.schema.json) |
| Grounded occurrence proposals | [grounded_proposal.schema.json](schemas/grounded_proposal.schema.json) |
| Field names and evaluation rules | [field_config.json](schemas/field_config.json), [evaluation_config.json](schemas/evaluation_config.json) |

## Extraction JSONL

One complete JSON object per line; one record per PDF for each split/method. Every chosen field is present, with a string or null. An actual baseline record (not a ground-truth claim):

```json
{"fields":{"amount_due":"15726.56","invoice_date":null,"invoice_number":"17795","purchase_order":"ERMS__7","total_amount":null},"filename":"ffcy0002.pdf","fileurl":"https://ucsf-idl-dataset.s3.amazonaws.com/f/f/c/y/ffcy0002/ffcy0002.pdf","id":"ffcy0002"}
```

[Extraction files](artifacts/submission/extractions/) and [source URLs](artifacts/submission/source_urls.json). URLs follow the original INV-CDIP download template; live availability was not checked.

### Grounded proposals

Retain every predicted occurrence, including repetitions across pages. Each record includes a unique ID, document/split/method, canonical field, raw and normalized text, value, one-based page, pixel box, dimensions, confidence, model/rule versions and source prediction indices. Actual example:

```json
{"bbox":[1243,276,1313,296],"confidence":0.959167,"dataset_split":"development","document_id":"ffcy0002","field":"invoice_number","image_height":2100,"image_width":1600,"method":"baseline","model_version":"Tesseract 5.5.6.20261219","normalized_text":"17795","original_evaluation_scope":true,"page_number":1,"post_evaluation_extension":false,"proposal_id":"development-baseline-ffcy0002-p001-ef7b722289466415f650b7e3b6cc7b9683e7e78d5db08f593adfe5460a18a82a","raw_text":"17795","rule_version":"baseline_dev_v1@f9c9090","source_field_index":0,"source_prediction_path":"artifacts/predictions/baseline/development/baseline_dev_v1/predictions.json","source_record_index":0,"value":"17795"}
```

[Grounded proposal files](artifacts/submission/grounded_proposals/).

### Aggregation, missing and repeated values

Select one document-level value by prioritizing: nonempty normalization, original page-1 occurrence, available/higher confidence, earlier page, reading order, then lexicographic proposal ID. Retain every occurrence separately and record the selected proposal ID or null in [selection provenance](artifacts/submission/selection_provenance/).

Null means no selected extraction, not confirmed field absence. Unreadable, unknown and genuinely missing fields cannot always be distinguished. Raw text is retained as a fallback. Amounts are not inferred through arithmetic; `total_amount` and `amount_due` remain distinct. Failed documents retain records and errors; page status and failures are in [processing logs](artifacts/submission/processing_logs/).

## Normalization and geometry

[normalize_fields.py](src/normalize_fields.py) normalizes parseable dates to YYYY-MM-DD; ambiguous numeric dates use month/day/year, with day/month/year when the first component exceeds 12. Two-digit years use the fixed 1950–2049 window. Amounts use US-style decimal strings without currency conversion. Identifiers preserve leading zeros and meaningful punctuation. Raw text is retained.

Page numbers start at 1. Boxes are value regions, not printed labels. Origin is top-left; units are page-image pixels. Internal predictions use `{xmin,ymin,xmax,ymax}`; grounded proposals use `[x1,y1,x2,y2]`. Bounds: `0 <= x1 < x2 <= width` and `0 <= y1 < y2 <= height`.

Reference conversion: multiply horizontal coordinates by rendered width / reference width and vertical coordinates by rendered height / reference height. Unexplained aspect-ratio mismatches require investigation; evaluation documents excluded incompatible groups instead of guessing.

Label Studio uses percentage rectangles. Convert pixel boxes to `x=100*x1/W`, `y=100*y1/H`, `width=100*(x2-x1)/W`, `height=100*(y2-y1)/H`. Reverse by scaling percentages by W/H and reconstructing corners. Preserve the region ID shared with its transcription.

## Review artifacts

- [Import-ready tasks](artifacts/label_studio/imports/label_studio_tasks_v1/tasks.json): `data.image`, `data.document_id`, `predictions[].model_version`, and `predictions[].result` for linked rectangle labels and text areas.
- [Reviewed export](artifacts/label_studio/exports/human_review_export_v1.json): task ID, annotation ID, `annotations[].result` and available metadata.
- [Change records](artifacts/label_studio/review_changes/review_changes.jsonl): task, page, field, proposal/region IDs, action and before/after values and boxes.

Real import/export excerpts from task `mqnk0010` (task 1; not full records):
```json
{"import":{"document_id":"mqnk0010","region_id":"bcc1501d6a76a171","value":{"x":72.27036395147314,"y":71.0427135678392,"width":4.419410745233969,"height":1.1306532663316584,"rotation":0,"rectanglelabels":["amount_due"]}},"reviewed":{"task_id":1,"region_id":"bcc1501d6a76a171","value":{"x":72.27036395147292,"y":71.04271356783914,"width":7.446327239309709,"height":1.177336972551149,"rotation":0,"rectanglelabels":["amount_due"]}}}
```

Actual change record excerpt (full record in linked JSONL):
```json
{"task_id":17,"document_id":"ffpm0094","page_number":1,"field":"invoice_date","action":"accept","proposal_id":"development-improved-ffpm0094-p001-047084bc1a352a23e937aa05278faee4c9a3498c45b1ee5cc83059f982cd9e61","before":{"region_id":"3251f199e1ba5a50","field":"invoice_date","raw_text":"10/17/1999","bbox":[305.0,385.0,427.0,409.0],"rectangle_origin":null,"transcription_origin":null,"proposal_id":"development-improved-ffpm0094-p001-047084bc1a352a23e937aa05278faee4c9a3498c45b1ee5cc83059f982cd9e61","imported_text":"10/17/1999","normalized_text":"1999-10-17","value":"1999-10-17"},"after":{"region_id":"3251f199e1ba5a50","field":"invoice_date","raw_text":"10/17/1999","bbox":[305.0,385.0,427.0,409.0],"rectangle_origin":"prediction","transcription_origin":"prediction","normalized_text":"1999-10-17","value":"1999-10-17"}}
```

`accept`: unchanged before/after; `reject`: before only; `correct`: changed before/after; `add`: after only and no original proposal. Coordinate comparison tolerance: 0.001 pixels. Reconstructed changes are not click histories; individual action timestamps are unknown. Original proposals and reviewed exports are stored separately.

## Evaluation

Evaluation operates on original page-1 occurrence-level predictions, using [evaluation_metrics.py](src/evaluation_metrics.py). For each document and field, match occurrences one-to-one:

- Text: exact normalized value.
- Localization: correct page and intersection-over-union (IoU) >= 0.50.
- Joint: both conditions for the same match.

Each reference and prediction is matched at most once. Matched pairs are TP, unmatched predictions FP, unmatched references FN. Report per-field precision, recall, F1, counts, micro and macro averages. An unannotated occurrence is not proof of absence; coordinate-incompatible groups are handled as documented exclusions. [Machine-readable results and per-document matching details](reports/evaluation/test/held_out_evaluation_v1/) are the source of truth.

All-page coverage was added after original test evaluation. Additional proposals and document aggregation are unscored. Original development, original test, human-reviewed and additional-page artifacts are stored separately.

## Validation and replay

From repository root:
```powershell
uv run python src/held_out_evaluation_guard.py
uv run python src/validate_submission_exports.py
uv run python src/verify_complete_page_coverage.py
```
The held-out evaluation guard and independent submission validator passed from a clean checkout of the reduced repository using the existing Windows Python environment. The submission validator has Windows-path dependencies. The separate page-coverage verifier requires a compatible frozen OCR environment and its required inputs. Historical intermediate outputs are retained separately; the published repository supports verification of the saved submission without including every development artifact. The [export manifest](artifacts/submission/export_manifest_v1.json) and [validation report](artifacts/submission/validation_report_v1.json) record 219 input fingerprints and 16 output fingerprints, 700 document-method records and 2,367 proposals. The [page-coverage report](reports/page_coverage_extension/complete_page_coverage_v1.json) records 541 pages per method. These checks establish structural correspondence, not correctness of predictions.

To re-score saved predictions without inference, obtain original reference JSON files in `data/annotations/` and use a new run ID:
```powershell
uv run python src/evaluate_held_out.py --run-id reviewer_replay_v1 --apply
```
Replay uses a separate run directory, preserving the frozen manifests and historical results.
