# Baseline Failure Review Summary

## Review scope

- Dataset split: development
- Extraction method: baseline
- Review method: AI-assisted
- Selected cases: 24
- Unique documents: 16
- Independently human-verified cases: 0
- Held-out test documents accessed: No

## Root-cause distribution

| Root cause | Cases | Sample percentage |
|---|---:|---:|
| bbox_coverage_error | 5 | 20.83% |
| normalization_difference | 5 | 20.83% |
| wrong_field_association | 5 | 20.83% |
| ocr_character_error | 3 | 12.50% |
| ambiguous_document | 2 | 8.33% |
| ocr_missed_value | 2 | 8.33% |
| unknown | 2 | 8.33% |

## OCR value availability

| Availability | Cases |
|---|---:|
| yes | 13 |
| unknown | 5 |
| partial | 4 |
| no | 2 |

## Proposed improvement priorities

| Priority | Root cause | Cases | Recommendation |
|---|---|---:|---|
| P1 | bbox_coverage_error | 5 | Refine value-token bounding boxes and exclude unrelated label or neighboring tokens. |
| P1 | normalization_difference | 5 | Align candidate transformations with the evaluation normalization contract. |
| P1 | wrong_field_association | 5 | Improve spatial association, label matching and candidate ranking. |
| P2 | ocr_character_error | 3 | Investigate targeted OCR preprocessing and field-specific recognition constraints. |
| P2 | ocr_missed_value | 2 | Investigate OCR preprocessing and recovery of missed value regions. |
| P2 | unknown | 2 | Investigate extraction diagnostics before assigning a more specific root cause. |
| P3 | ambiguous_document | 2 | Report annotation and document ambiguity without silently modifying ground truth. |

## Limitations

- The review covers 24 selected cases, not every development failure.
- The root causes are AI-assisted hypotheses.
- No independent human verification has been recorded.
- Broad extraction-rule failures are mapped to unknown rather than assigning an unsupported specific mechanism.
- Root-cause frequencies are not population estimates for the full dataset.
- Proposed improvements require development experiments before acceptance.

## Integrity

- Original baseline predictions preserved.
- Original ground truth preserved.
- Original AI-assisted review preserved.
- Original pending review backup preserved.
- No OCR rerun performed.
- No test-set evaluation performed.
