# Final Held-out Failure Analysis

## Executive summary

The frozen extraction pipeline was evaluated on 150 held-out invoices containing 494 reference field occurrences.

The improved pipeline increases joint true positives from 150 to 225 and reduces false negatives from 344 to 269. False positives increase from 186 to 245.

Total joint error occurrences decrease from 530 to 514.

## Quantitative findings

| Metric | Baseline | Improved | Change |
|---|---:|---:|---:|
| Joint TP | 150 | 225 | +75 |
| Joint FP | 186 | 245 | +59 |
| Joint FN | 344 | 269 | -75 |
| Joint error occurrences | 530 | 514 | -16 |

### Document-level joint F1

- improved: 57
- regressed: 28
- unchanged: 65

### Observable improved failure categories

| Error type | Category | Count |
|---|---|---:|
| false_negative | location_match_without_joint_match | 24 |
| false_negative | missing_field_prediction | 176 |
| false_negative | neither_text_nor_location_matched | 42 |
| false_negative | text_match_without_joint_match | 27 |
| false_positive | location_match_without_joint_match | 24 |
| false_positive | prediction_without_reference_field | 72 |
| false_positive | text_match_without_joint_match | 32 |
| false_positive | unmatched_prediction | 117 |

## Qualitative review methodology

Twelve distinct invoices were selected deterministically to investigate regressions and persistent failures.

The review uses invoice images, finalized matching results, cached OCR tokens and extraction diagnostics.

The assessments are AI-assisted and were not independently human-verified.

## Primary root-cause distribution

| Root cause | Cases | Percentage |
|---|---:|---:|
| wrong_field_association | 5 | 41.67% |
| ocr_recognition_failure | 2 | 16.67% |
| bbox_extent_mismatch | 1 | 8.33% |
| candidate_generation_failure | 1 | 8.33% |
| candidate_selection_failure | 1 | 8.33% |
| extraction_rule_failure | 1 | 8.33% |
| normalization_failure | 1 | 8.33% |

## Case-level findings

### HOF-001 — purchase_order

- Document: rhyb0108
- Error type: false_positive
- Observed category: unmatched_prediction
- Primary cause: wrong_field_association
- Secondary cause: ambiguous_label_matching
- OCR availability: yes

**Evidence:** 25065 is a postal box number. PO was interpreted as a purchase order label. Correct purchase order 357B was retained alongside four unrelated identifiers.

**Future improvement:** Exclude postal address patterns and strengthen semantic field boundaries.

### HOF-002 — purchase_order

- Document: ffyb0108
- Error type: false_negative
- Observed category: neither_text_nor_location_matched
- Primary cause: candidate_generation_failure
- Secondary cause: wrong_field_association
- OCR availability: yes

**Evidence:** The handwritten purchase order 351B is substantially recognized in control OCR as a punctuation-wrapped value. No corresponding retained candidate is present. Postal address identifiers were selected instead.

**Future improvement:** Improve handwritten identifier handling, punctuation handling and label-to-value association.

### HOF-003 — purchase_order

- Document: fmjb0108
- Error type: false_negative
- Observed category: location_match_without_joint_match
- Primary cause: normalization_failure
- Secondary cause: ocr_punctuation_artifact
- OCR availability: yes

**Evidence:** Reference 30052 is predicted as 30052. with trailing punctuation. Localization matches independently. Sparse OCR contains the clean value.

**Future improvement:** Remove extraneous terminal punctuation while preserving meaningful identifier characters.

### HOF-004 — invoice_date

- Document: qhpb0025
- Error type: false_positive
- Observed category: text_match_without_joint_match
- Primary cause: wrong_field_association
- Secondary cause: ambiguous_label_matching
- OCR availability: yes

**Evidence:** Shipping date and invoice date both contain 07/28/97. The correct invoice date is retained, but the shipping date is also classified as an invoice date.

**Future improvement:** Distinguish shipping dates from invoice dates using contextual label patterns.

### HOF-005 — invoice_date

- Document: gxgm0045
- Error type: false_positive
- Observed category: location_match_without_joint_match
- Primary cause: ocr_recognition_failure
- Secondary cause: date_plausibility_validation
- OCR availability: no

**Evidence:** Reference 06/21/91 is recognized as 06/21/7971 by sparse OCR and og/21/91 by control OCR near the reference region.

**Future improvement:** Investigate date plausibility validation and targeted OCR recovery.

### HOF-006 — invoice_number

- Document: fqxk0189
- Error type: false_negative
- Observed category: text_match_without_joint_match
- Primary cause: bbox_extent_mismatch
- Secondary cause: annotation_extent_difference
- OCR availability: yes

**Evidence:** ATT/0170 is correctly extracted. Predicted bbox is substantially tighter than the reference bbox and falls below the required IoU threshold.

**Future improvement:** Investigate adaptive bbox refinement and annotation extent conventions.

### HOF-007 — invoice_number

- Document: tfnh0039
- Error type: false_positive
- Observed category: prediction_without_reference_field
- Primary cause: wrong_field_association
- Secondary cause: annotation_ambiguity
- OCR availability: not_applicable

**Evidence:** 736568696 is explicitly labeled AIRBILL NUMBER. It is selected using the nearby invoice heading. No invoice number reference exists. Its role as a billing reference introduces possible semantic ambiguity.

**Future improvement:** Distinguish shipment identifiers from invoice identifiers and clarify annotation guidelines.

### HOF-008 — total_amount

- Document: fhfy0085
- Error type: false_negative
- Observed category: missing_field_prediction
- Primary cause: ocr_recognition_failure
- Secondary cause: restricted_ocr_source_policy
- OCR availability: yes

**Evidence:** The invoice total 75,000.00 is corrupted in control OCR but recognized in sparse OCR near the reference region. The frozen total amount policy uses control only. No retained total candidate exists.

**Future improvement:** Investigate conditional sparse OCR fallback for missing amount candidates.

### HOF-009 — total_amount

- Document: jnkn0094
- Error type: false_positive
- Observed category: unmatched_prediction
- Primary cause: wrong_field_association
- Secondary cause: candidate_selection_failure
- OCR availability: yes

**Evidence:** 14250.00 is a component charge, while 15800.00 is the explicitly labeled final invoice total. Both amounts are selected.

**Future improvement:** Prioritize explicit final-total labels over component amount labels.

### HOF-010 — amount_due

- Document: lqlh0050
- Error type: false_positive
- Observed category: unmatched_prediction
- Primary cause: wrong_field_association
- Secondary cause: numeric_context_validation
- OCR availability: yes

**Evidence:** The value 15 belongs to PAYMENT DUE IN 15 DAYS. The actual amount due is 14.00, which is also correctly extracted.

**Future improvement:** Reject duration expressions when generating monetary candidates.

### HOF-011 — amount_due

- Document: mmvy0082
- Error type: false_positive
- Observed category: unmatched_prediction
- Primary cause: extraction_rule_failure
- Secondary cause: amount_token_fragmentation
- OCR availability: yes

**Evidence:** The printed contract balance 589540.00 is split into separate OCR tokens. Only $589 is selected. The correct currently payable amount 61000.00 is also retained.

**Future improvement:** Reconstruct fragmented monetary tokens and distinguish contract balance from current payable amount.

### HOF-012 — invoice_number

- Document: rskw0073
- Error type: false_negative
- Observed category: location_match_without_joint_match
- Primary cause: candidate_selection_failure
- Secondary cause: ocr_token_fragmentation
- OCR availability: yes

**Evidence:** Control OCR recognizes 77-10-100 correctly. Sparse OCR splits it into 77 and 10-100. The full-value candidate exists but fragmented alternatives appear in finalized predictions.

**Future improvement:** Prefer complete identifiers over overlapping fragments and reconcile competing OCR sources.

## Prioritized future work

| Priority | Area | Supporting cases | Recommendation |
|---:|---|---|---|
| 1 | Semantic field association | HOF-001, HOF-004, HOF-007, HOF-009, HOF-010 | Introduce negative label patterns, semantic boundaries and context-aware field association. |
| 2 | OCR recovery and source selection | HOF-002, HOF-005, HOF-008 | Investigate targeted OCR recovery, handwritten identifier handling and conditional alternate-source fallback. |
| 3 | Candidate completeness and selection | HOF-011, HOF-012 | Reconstruct fragmented tokens and prefer complete values over overlapping fragments. |
| 4 | Identifier normalization | HOF-003 | Handle extraneous terminal punctuation without removing meaningful characters. |
| 5 | Bounding-box localization | HOF-006 | Investigate adaptive refinement and annotation extent conventions. |

## Limitations

- The 12 cases form a purposive diagnostic sample, not a statistically representative sample.
- Root-cause assignments are AI-assisted visual and diagnostic assessments.
- Independent human verification was not performed.
- One primary cause is assigned per case, although multiple contributing causes may exist.
- OCR availability refers to the supplied regional evidence rather than exhaustive full-page matching.
- False positives and false negatives are matching outcomes and may describe the same underlying mistake.
- Potential annotation ambiguity is documented without changing the reference annotations.
- All proposed improvements are future work and require evaluation on fresh independent data.

## Integrity and reproducibility

- Original quantitative analysis preserved.
- Original review template preserved.
- Evidence fingerprints verified.
- Finalized predictions unchanged.
- Frozen pipeline unchanged.
- No OCR rerun.
- No new original annotation access.
- No post-test prediction tuning.

## Conclusion

The improved pipeline provides better joint extraction performance, particularly through increased true-positive recovery.

Remaining weaknesses include semantic field association, OCR recognition, candidate completeness, normalization and localization.

The qualitative sample identifies useful future research directions but does not establish population-wide root-cause frequencies.

All recommendations remain future work. The evaluated pipeline and held-out results remain frozen.
