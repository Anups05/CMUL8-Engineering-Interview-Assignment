# Baseline vs Improved Extraction

## Evaluation scope

- Dataset: development
- Documents: 200
- Selected fields: 5
- Ground-truth occurrences: 641
- IoU threshold: 0.5
- Original annotations and evaluation policy preserved.
- Held-out test annotations were not accessed.

## Aggregate metrics

| Metric | Average | Measure | Baseline | Improved | Change (pp) |
|---|---|---|---:|---:|---:|
| text | micro_average | precision | 60.78% | 51.19% | -9.59 |
| text | micro_average | recall | 41.34% | 50.23% | +8.89 |
| text | micro_average | f1 | 49.21% | 50.71% | +1.50 |
| text | macro_average | precision | 58.11% | 48.55% | -9.57 |
| text | macro_average | recall | 36.26% | 43.37% | +7.11 |
| text | macro_average | f1 | 43.48% | 44.52% | +1.04 |
| localization | micro_average | precision | 48.25% | 49.92% | +1.67 |
| localization | micro_average | recall | 32.65% | 48.90% | +16.25 |
| localization | micro_average | f1 | 38.95% | 49.40% | +10.46 |
| localization | macro_average | precision | 43.91% | 46.41% | +2.50 |
| localization | macro_average | recall | 28.31% | 42.16% | +13.84 |
| localization | macro_average | f1 | 33.33% | 42.74% | +9.41 |
| joint | micro_average | precision | 41.26% | 44.12% | +2.86 |
| joint | micro_average | recall | 27.92% | 43.22% | +15.30 |
| joint | micro_average | f1 | 33.30% | 43.67% | +10.36 |
| joint | macro_average | precision | 38.73% | 41.52% | +2.79 |
| joint | macro_average | recall | 24.54% | 36.88% | +12.35 |
| joint | macro_average | f1 | 29.06% | 37.90% | +8.84 |

## Field-level F1

| Field | Metric | Baseline | Improved | Change (pp) |
|---|---|---:|---:|---:|
| invoice_date | text | 63.84% | 66.09% | +2.25 |
| invoice_date | localization | 49.50% | 63.95% | +14.45 |
| invoice_date | joint | 48.18% | 60.47% | +12.28 |
| invoice_number | text | 54.82% | 61.82% | +7.00 |
| invoice_number | localization | 51.22% | 65.79% | +14.57 |
| invoice_number | joint | 36.59% | 54.21% | +17.63 |
| total_amount | text | 43.72% | 43.75% | +0.03 |
| total_amount | localization | 22.35% | 32.73% | +10.38 |
| total_amount | joint | 20.11% | 30.00% | +9.89 |
| amount_due | text | 40.00% | 38.67% | -1.33 |
| amount_due | localization | 28.57% | 36.49% | +7.92 |
| amount_due | joint | 27.07% | 33.78% | +6.72 |
| purchase_order | text | 15.00% | 12.27% | -2.73 |
| purchase_order | localization | 15.00% | 14.72% | -0.28 |
| purchase_order | joint | 13.33% | 11.04% | -2.29 |

## Matching counts

| Metric | Measure | Baseline | Improved | Change |
|---|---|---:|---:|---:|
| text | tp | 265 | 322 | +57 |
| text | fp | 171 | 307 | +136 |
| text | fn | 376 | 319 | -57 |
| text | prediction_support | 436 | 629 | +193 |
| localization | tp | 207 | 310 | +103 |
| localization | fp | 222 | 311 | +89 |
| localization | fn | 427 | 324 | -103 |
| localization | prediction_support | 429 | 621 | +192 |
| joint | tp | 177 | 274 | +97 |
| joint | fp | 252 | 347 | +95 |
| joint | fn | 457 | 360 | -97 |
| joint | prediction_support | 429 | 621 | +192 |

## Operational comparison

| Measure | Baseline | Improved | Change |
|---|---:|---:|---:|
| prediction_count | 436 | 629 | 193 |
| ground_truth_count | 641 | 641 | 0 |
| documents_without_predictions | 14 | 8 | -6 |
| document_failure_rate | 0.0 | 0.0 | 0.0 |

## Recorded processing times

| Measure | Baseline | Improved | Change |
|---|---:|---:|---:|
| total_seconds | 0.615886 | 235.820623 | +235.204737 |
| mean_seconds | 0.003079 | 1.179103 | +1.176024 |
| median_seconds | 0.002683 | 1.102158 | +1.099475 |
| minimum_seconds | 0.000624 | 0.645503 | +0.644879 |
| maximum_seconds | 0.009225 | 2.101988 | +2.092763 |

## Evaluation exclusions

| Metric | Method | Excluded groups | Excluded ground truth | Excluded predictions |
|---|---|---:|---:|---:|
| text | baseline | 0 | 0 | 0 |
| text | improved | 0 | 0 | 0 |
| localization | baseline | 7 | 7 | 7 |
| localization | improved | 7 | 7 | 8 |
| joint | baseline | 7 | 7 | 7 |
| joint | improved | 7 | 7 | 8 |

## Observed regressions

- amount_due / text F1: -1.33 percentage points.
- purchase_order / text F1: -2.73 percentage points.
- purchase_order / localization F1: -0.28 percentage points.
- purchase_order / joint F1: -2.29 percentage points.

## Limitations

- These are development results, not held-out test results.
- Additional predictions do not necessarily indicate higher accuracy.
- The comparison does not isolate individual component effects.
- Baseline timing uses cached OCR, while the improved pipeline includes additional OCR passes.
- Recorded runtimes are not directly comparable as end-to-end OCR timings.
- Unresolved coordinate mismatches remain excluded according to the existing evaluation policy.

## Reproducibility

- Comparison version: 1.0
- Comparison run: comparison_dev_v1
- Baseline evaluation: baseline_eval_v1
- Improved evaluation: improved_eval_v1
- Dataset split SHA256: `3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`
- Field configuration SHA256: `3df82ae63c0a85697bd962898953b0475b33a5e38f2df24489e82afded972a37`
- Baseline summary SHA256: `8d19c21e24f27212b8de8207e4d961e675999c1d3293be25d7da196eae236cb1`
- Improved summary SHA256: `34ba41cf18d577ced749a43bd7dea6aeca1ae673aa03a52e801aa698687ff39c`
