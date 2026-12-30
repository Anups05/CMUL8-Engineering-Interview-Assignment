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
| text | micro_average | precision | 60.78% | 55.02% | -5.76 |
| text | micro_average | recall | 41.34% | 49.61% | +8.27 |
| text | micro_average | f1 | 49.21% | 52.17% | +2.96 |
| text | macro_average | precision | 58.11% | 52.82% | -5.29 |
| text | macro_average | recall | 36.26% | 42.64% | +6.38 |
| text | macro_average | f1 | 43.48% | 45.55% | +2.07 |
| localization | micro_average | precision | 48.25% | 53.24% | +4.99 |
| localization | micro_average | recall | 32.65% | 47.95% | +15.30 |
| localization | micro_average | f1 | 38.95% | 50.46% | +11.51 |
| localization | macro_average | precision | 43.91% | 49.30% | +5.39 |
| localization | macro_average | recall | 28.31% | 41.02% | +12.71 |
| localization | macro_average | f1 | 33.33% | 43.02% | +9.69 |
| joint | micro_average | precision | 41.26% | 47.29% | +6.03 |
| joint | micro_average | recall | 27.92% | 42.59% | +14.67 |
| joint | micro_average | f1 | 33.30% | 44.81% | +11.51 |
| joint | macro_average | precision | 38.73% | 44.68% | +5.94 |
| joint | macro_average | recall | 24.54% | 36.14% | +11.60 |
| joint | macro_average | f1 | 29.06% | 38.49% | +9.43 |

## Field-level F1

| Field | Metric | Baseline | Improved | Change (pp) |
|---|---|---:|---:|---:|
| invoice_date | text | 63.84% | 66.09% | +2.25 |
| invoice_date | localization | 49.50% | 63.95% | +14.45 |
| invoice_date | joint | 48.18% | 60.47% | +12.28 |
| invoice_number | text | 54.82% | 61.82% | +7.00 |
| invoice_number | localization | 51.22% | 65.79% | +14.57 |
| invoice_number | joint | 36.59% | 54.21% | +17.63 |
| total_amount | text | 43.72% | 45.54% | +1.83 |
| total_amount | localization | 22.35% | 32.16% | +9.81 |
| total_amount | joint | 20.11% | 30.15% | +10.04 |
| amount_due | text | 40.00% | 40.58% | +0.58 |
| amount_due | localization | 28.57% | 36.76% | +8.19 |
| amount_due | joint | 27.07% | 35.29% | +8.23 |
| purchase_order | text | 15.00% | 13.70% | -1.30 |
| purchase_order | localization | 15.00% | 16.44% | +1.44 |
| purchase_order | joint | 13.33% | 12.33% | -1.00 |

## Matching counts

| Metric | Measure | Baseline | Improved | Change |
|---|---|---:|---:|---:|
| text | tp | 265 | 318 | +53 |
| text | fp | 171 | 260 | +89 |
| text | fn | 376 | 323 | -53 |
| text | prediction_support | 436 | 578 | +142 |
| localization | tp | 207 | 304 | +97 |
| localization | fp | 222 | 267 | +45 |
| localization | fn | 427 | 330 | -97 |
| localization | prediction_support | 429 | 571 | +142 |
| joint | tp | 177 | 270 | +93 |
| joint | fp | 252 | 301 | +49 |
| joint | fn | 457 | 364 | -93 |
| joint | prediction_support | 429 | 571 | +142 |

## Operational comparison

| Measure | Baseline | Improved | Change |
|---|---:|---:|---:|
| prediction_count | 436 | 578 | 142 |
| ground_truth_count | 641 | 641 | 0 |
| documents_without_predictions | 14 | 9 | -5 |
| document_failure_rate | 0.0 | 0.0 | 0.0 |

## Recorded processing times

| Measure | Baseline | Improved | Change |
|---|---:|---:|---:|
| total_seconds | 0.615886 | 132.571921 | +131.956035 |
| mean_seconds | 0.003079 | 0.662860 | +0.659780 |
| median_seconds | 0.002683 | 0.615753 | +0.613070 |
| minimum_seconds | 0.000624 | 0.407201 | +0.406577 |
| maximum_seconds | 0.009225 | 1.244454 | +1.235229 |

## Evaluation exclusions

| Metric | Method | Excluded groups | Excluded ground truth | Excluded predictions |
|---|---|---:|---:|---:|
| text | baseline | 0 | 0 | 0 |
| text | improved | 0 | 0 | 0 |
| localization | baseline | 7 | 7 | 7 |
| localization | improved | 7 | 7 | 7 |
| joint | baseline | 7 | 7 | 7 |
| joint | improved | 7 | 7 | 7 |

## Observed regressions

- purchase_order / text F1: -1.30 percentage points.
- purchase_order / joint F1: -1.00 percentage points.

## Limitations

- These are development results, not held-out test results.
- Additional predictions do not necessarily indicate higher accuracy.
- The comparison does not isolate individual component effects.
- Baseline timing uses cached OCR, while the improved pipeline includes additional OCR passes.
- Recorded runtimes are not directly comparable as end-to-end OCR timings.
- Unresolved coordinate mismatches remain excluded according to the existing evaluation policy.

## Reproducibility

- Comparison version: 1.0
- Comparison run: integrated_policy_comparison_v1
- Baseline evaluation: baseline_eval_v1
- Improved evaluation: field_policy_integrated_eval_v1
- Dataset split SHA256: `3cfb4042ec3fd46377c82493ef660a91b143ef08fd5f610a8b0fa296021c8879`
- Field configuration SHA256: `3df82ae63c0a85697bd962898953b0475b33a5e38f2df24489e82afded972a37`
- Baseline summary SHA256: `8d19c21e24f27212b8de8207e4d961e675999c1d3293be25d7da196eae236cb1`
- Improved summary SHA256: `65c73d0cce4d1a7bf4bfc89d163594dbf220845c75c76f561b95b18f39ecf903`
