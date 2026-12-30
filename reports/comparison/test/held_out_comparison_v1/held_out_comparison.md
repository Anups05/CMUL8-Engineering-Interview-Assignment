# Final Held-out Evaluation

## Evaluation protocol

- Development documents: 200
- Held-out documents: 150
- Ground-truth field occurrences: 494
- Baseline predictions: 336
- Improved predictions: 470
- Localization IoU threshold: 0.50
- No metric exclusions on the held-out dataset.
- Predictions finalized before ground-truth evaluation.

## Aggregate results

| Metric | Average | Measure | Baseline | Improved | Delta (pp) |
|---|---|---|---:|---:|---:|
| text | micro_average | precision | 61.90% | 53.62% | -8.29 |
| text | micro_average | recall | 42.11% | 51.01% | +8.91 |
| text | micro_average | f1 | 50.12% | 52.28% | +2.16 |
| text | macro_average | precision | 57.02% | 49.45% | -7.57 |
| text | macro_average | recall | 36.67% | 42.96% | +6.30 |
| text | macro_average | f1 | 43.65% | 44.61% | +0.96 |
| localization | micro_average | precision | 50.60% | 52.98% | +2.38 |
| localization | micro_average | recall | 34.41% | 50.40% | +15.99 |
| localization | micro_average | f1 | 40.96% | 51.66% | +10.70 |
| localization | macro_average | precision | 46.12% | 47.64% | +1.52 |
| localization | macro_average | recall | 31.53% | 42.85% | +11.32 |
| localization | macro_average | f1 | 36.33% | 43.69% | +7.36 |
| joint | micro_average | precision | 44.64% | 47.87% | +3.23 |
| joint | micro_average | recall | 30.36% | 45.55% | +15.18 |
| joint | micro_average | f1 | 36.14% | 46.68% | +10.54 |
| joint | macro_average | precision | 41.27% | 43.34% | +2.07 |
| joint | macro_average | recall | 27.16% | 38.04% | +10.88 |
| joint | macro_average | f1 | 31.92% | 39.34% | +7.41 |

## Per-field F1 results

| Field | Metric | Baseline | Improved | Delta (pp) |
|---|---|---:|---:|---:|
| invoice_date | text | 66.38% | 71.43% | +5.05 |
| invoice_date | localization | 50.66% | 69.92% | +19.27 |
| invoice_date | joint | 49.78% | 67.67% | +17.89 |
| invoice_number | text | 58.40% | 61.54% | +3.14 |
| invoice_number | localization | 52.80% | 64.74% | +11.94 |
| invoice_number | joint | 41.60% | 54.49% | +12.89 |
| total_amount | text | 45.68% | 44.71% | -0.97 |
| total_amount | localization | 27.16% | 35.29% | +8.13 |
| total_amount | joint | 27.16% | 35.29% | +8.13 |
| amount_due | text | 28.92% | 29.89% | +0.97 |
| amount_due | localization | 26.51% | 29.89% | +3.38 |
| amount_due | joint | 24.10% | 25.29% | +1.19 |
| purchase_order | text | 18.87% | 15.50% | -3.36 |
| purchase_order | localization | 24.53% | 18.60% | -5.92 |
| purchase_order | joint | 16.98% | 13.95% | -3.03 |

## Development versus held-out performance

| Metric | Development baseline | Development improved | Held-out baseline | Held-out improved |
|---|---:|---:|---:|---:|
| text | 49.21% | 52.17% | 50.12% | 52.28% |
| localization | 38.95% | 50.46% | 40.96% | 51.66% |
| joint | 33.30% | 44.81% | 36.14% | 46.68% |

## Error-count comparison

| Metric | Count | Baseline | Improved | Change |
|---|---|---:|---:|---:|
| text | tp | 208 | 252 | +44 |
| text | fp | 128 | 218 | +90 |
| text | fn | 286 | 242 | -44 |
| localization | tp | 170 | 249 | +79 |
| localization | fp | 166 | 221 | +55 |
| localization | fn | 324 | 245 | -79 |
| joint | tp | 150 | 225 | +75 |
| joint | fp | 186 | 245 | +59 |
| joint | fn | 344 | 269 | -75 |

## Interpretation

The improved pipeline increases aggregate text, localization and joint F1 on the held-out dataset.

The largest gains are in localization and joint extraction. Invoice date and invoice number show the strongest field-level joint improvements.

Text precision decreases despite improved text recall and F1. The improved pipeline also produces more false positives.

Purchase-order performance regresses across all three F1 metrics. Total-amount text F1 also decreases.

Consistent development and held-out improvements provide evidence of generalization within this dataset.

## Limitations

- Absolute extraction performance remains moderate.
- Original annotations are treated as reference labels, not independently verified perfect ground truth.
- Development localization and joint evaluation contain exclusions; held-out evaluation does not.
- Processing times have different OCR scopes and must not be treated as equivalent end-to-end latency measurements.
- Human-reviewed development results are not directly comparable with automated held-out results.
- No post-evaluation tuning was performed.
