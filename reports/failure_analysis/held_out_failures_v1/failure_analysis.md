# Final Held-out Failure Analysis

## Scope

- Held-out documents: 150
- Document-field groups: 750
- Ground-truth occurrences: 494
- Joint IoU threshold: 0.50
- Analysis is retrospective; no pipeline tuning.

## Joint extraction errors

| Method | TP | FP | FN | Total error occurrences |
|---|---:|---:|---:|---:|
| Baseline | 150 | 186 | 344 | 530 |
| Improved | 225 | 245 | 269 | 514 |

The improved method recovers 75 additional true positives and reduces false negatives by 75, while adding 59 false positives.

## Document-level joint F1 comparison

- improved: 57
- regressed: 28
- unchanged: 65

## Observable improved failure categories

| Error type | Observed category | Count |
|---|---|---:|
| false_negative | location_match_without_joint_match | 24 |
| false_negative | missing_field_prediction | 176 |
| false_negative | neither_text_nor_location_matched | 42 |
| false_negative | text_match_without_joint_match | 27 |
| false_positive | location_match_without_joint_match | 24 |
| false_positive | prediction_without_reference_field | 72 |
| false_positive | text_match_without_joint_match | 32 |
| false_positive | unmatched_prediction | 117 |

## Per-field joint performance

| Field | Baseline F1 | Improved F1 | Delta (pp) | Improved FP | Improved FN |
|---|---:|---:|---:|---:|---:|
| invoice_date | 49.78% | 67.67% | +17.89 | 30 | 56 |
| invoice_number | 41.60% | 54.49% | +12.89 | 80 | 62 |
| total_amount | 27.16% | 35.29% | +8.13 | 33 | 77 |
| amount_due | 24.10% | 25.29% | +1.19 | 23 | 42 |
| purchase_order | 16.98% | 13.95% | -3.03 | 79 | 32 |

## Selected qualitative cases

| Case | Document | Field | Error | Observed category |
|---|---|---|---|---|
| HOF-001 | rhyb0108 | purchase_order | false_positive | unmatched_prediction |
| HOF-002 | ffyb0108 | purchase_order | false_negative | neither_text_nor_location_matched |
| HOF-003 | fmjb0108 | purchase_order | false_negative | location_match_without_joint_match |
| HOF-004 | qhpb0025 | invoice_date | false_positive | text_match_without_joint_match |
| HOF-005 | gxgm0045 | invoice_date | false_positive | location_match_without_joint_match |
| HOF-006 | fqxk0189 | invoice_number | false_negative | text_match_without_joint_match |
| HOF-007 | tfnh0039 | invoice_number | false_positive | prediction_without_reference_field |
| HOF-008 | fhfy0085 | total_amount | false_negative | missing_field_prediction |
| HOF-009 | jnkn0094 | total_amount | false_positive | unmatched_prediction |
| HOF-010 | lqlh0050 | amount_due | false_positive | unmatched_prediction |
| HOF-011 | mmvy0082 | amount_due | false_positive | unmatched_prediction |
| HOF-012 | rskw0073 | invoice_number | false_negative | location_match_without_joint_match |

## Limitations

- False positives and false negatives are matching outcomes, not necessarily distinct underlying mistakes.
- Independent text and localization matching can produce different assignments.
- An unannotated prediction is not automatically an incorrect real-world field.
- Observable categories do not establish root causes.
- The 12 selected cases are purposive diagnostic examples.
- Qualitative review is pending.
- Future improvements must be evaluated on fresh data.
