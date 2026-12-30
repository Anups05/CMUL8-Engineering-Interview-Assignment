# Human Review Comparison

## Evaluation scope

- Dataset split: development.
- Identical documents per method: 20.
- Original ground-truth fields: 62.
- IoU threshold: 0.5.
- Original dataset annotations retained.
- Human-reviewed predictions are not ground truth.
- No held-out test annotations accessed.

## Aggregate performance

| Metric | Scope | Score | Baseline | Improved | Human reviewed | Review gain (pp) |
|---|---|---|---:|---:|---:|---:|
| text | micro_average | precision | 60.00% | 42.55% | 79.10% | +36.55 |
| text | micro_average | recall | 29.03% | 32.26% | 85.48% | +53.23 |
| text | micro_average | f1 | 39.13% | 36.70% | 82.17% | +45.47 |
| text | macro_average | precision | 63.61% | 55.08% | 76.17% | +21.09 |
| text | macro_average | recall | 25.60% | 29.13% | 83.26% | +54.13 |
| text | macro_average | f1 | 34.76% | 33.54% | 79.37% | +45.83 |
| localization | micro_average | precision | 53.33% | 44.68% | 83.58% | +38.90 |
| localization | micro_average | recall | 25.81% | 33.87% | 90.32% | +56.45 |
| localization | micro_average | f1 | 34.78% | 38.53% | 86.82% | +48.29 |
| localization | macro_average | precision | 39.72% | 37.75% | 80.61% | +42.86 |
| localization | macro_average | recall | 20.05% | 28.62% | 89.10% | +60.48 |
| localization | macro_average | f1 | 26.53% | 31.04% | 84.43% | +53.39 |
| joint | micro_average | precision | 46.67% | 40.43% | 76.12% | +35.69 |
| joint | micro_average | recall | 22.58% | 30.65% | 82.26% | +51.61 |
| joint | micro_average | f1 | 30.43% | 34.86% | 79.07% | +44.21 |
| joint | macro_average | precision | 34.72% | 35.08% | 72.84% | +37.75 |
| joint | macro_average | recall | 17.70% | 26.27% | 79.86% | +53.59 |
| joint | macro_average | f1 | 23.33% | 28.54% | 76.00% | +47.46 |

## Per-field joint F1

| Field | Baseline | Improved | Human reviewed | Review gain (pp) |
|---|---:|---:|---:|---:|
| invoice_date | 50.00% | 48.28% | 94.74% | +46.46 |
| invoice_number | 40.00% | 43.75% | 74.29% | +30.54 |
| total_amount | 0.00% | 26.67% | 81.82% | +55.15 |
| amount_due | 0.00% | 0.00% | 62.50% | +62.50 |
| purchase_order | 26.67% | 24.00% | 66.67% | +42.67 |

## Error reduction

| Metric | Improved TP | Reviewed TP | Improved FP | Reviewed FP | Improved FN | Reviewed FN |
|---|---:|---:|---:|---:|---:|---:|
| text | 20 | 53 | 27 | 14 | 42 | 9 |
| localization | 21 | 56 | 26 | 11 | 41 | 6 |
| joint | 19 | 51 | 28 | 16 | 43 | 11 |

- Joint FP reduction: 42.86%.
- Joint FN reduction: 74.42%.

## Document-level review activity

- Increased field counts: 14.
- Decreased field counts: 3.
- Unchanged field counts: 3.
- Previously empty documents with reviewed fields: 4.
- Total recorded annotation lead time: 4336.61 seconds.
- Field count changes alone do not establish document-level accuracy improvements.

## Regressions

### aggregate: improved_vs_baseline

- Improved: 11
- Regressed: 7
- Unchanged: 0

- text / micro_average / precision: -17.45 pp
- text / micro_average / f1: -2.43 pp
- text / macro_average / precision: -8.53 pp
- text / macro_average / f1: -1.22 pp
- localization / micro_average / precision: -8.65 pp
- localization / macro_average / precision: -1.97 pp
- joint / micro_average / precision: -6.24 pp

### aggregate: human_vs_improved

- Improved: 18
- Regressed: 0
- Unchanged: 0


### per_field: improved_vs_baseline

- Improved: 17
- Regressed: 16
- Unchanged: 12

- text / invoice_date / precision: -18.89 pp
- text / invoice_date / recall: -5.26 pp
- text / invoice_date / f1: -8.87 pp
- text / invoice_number / precision: -15.83 pp
- text / purchase_order / precision: -14.58 pp
- text / purchase_order / f1: -2.67 pp
- localization / invoice_date / precision: -7.78 pp
- localization / invoice_date / f1: -1.72 pp
- localization / invoice_number / precision: -27.50 pp
- localization / purchase_order / precision: -14.58 pp
- localization / purchase_order / f1: -2.67 pp
- joint / invoice_date / precision: -7.78 pp
- joint / invoice_date / f1: -1.72 pp
- joint / invoice_number / precision: -15.83 pp
- joint / purchase_order / precision: -14.58 pp
- joint / purchase_order / f1: -2.67 pp

### per_field: human_vs_improved

- Improved: 44
- Regressed: 1
- Unchanged: 0

- text / amount_due / precision: -44.44 pp

## Limitations

- The review sample is targeted and is not representative of the full dataset.
- Human corrections were AI-assisted and were not independently blinded.
- Reviewed performance is not automated extraction performance.
- Disagreements with original annotations may reflect review errors or annotation ambiguity.
- Recorded annotation lead time is not necessarily active editing time.
- Automated inference time and human annotation lead time are not directly comparable.
- No model training or held-out evaluation was performed during this comparison.
