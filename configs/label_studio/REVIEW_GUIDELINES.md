# Invoice Human Annotation Review Guidelines

## 1. Objective

Review and correct machine-generated invoice field predictions using Label Studio.

The review is restricted to the selected 20 development invoices in `review_manifest_v1`.

The original automated predictions, source images, ground-truth annotations and held-out test documents must remain unchanged.

## 2. Supported fields

| Field | Definition |
|---|---|
| invoice_date | Date associated with issuance of the invoice |
| invoice_number | Identifier assigned to the invoice |
| total_amount | Explicitly printed overall invoice total |
| amount_due | Explicitly printed outstanding or payable amount |
| purchase_order | Explicitly identified purchase order or customer order reference |

## 3. Bounding-box rules

- Draw a tight rectangle around the complete field value.
- Exclude printed field labels, unrelated text and neighboring values.
- Include currency symbols when they are visibly part of the amount.
- Preserve meaningful punctuation and separators.
- Adjust inaccurate existing rectangles.
- Do not resize or modify the source invoice image.
- Annotate only the first page, consistent with the extraction pipeline.

## 4. Transcription rules

- Transcribe the visible field value as printed.
- Preserve meaningful punctuation, capitalization and leading zeros.
- Do not manually normalize dates, amounts or identifiers.
- Do not replace the printed value with a calculated value.
- Do not guess unreadable characters.
- Record unresolved ambiguities separately.

## 5. Review actions

### Accept

Keep an existing prediction when its field label, transcription and bounding box are correct.

### Correct

Modify an incorrect field classification, transcription or bounding box.

### Remove

Delete false predictions and duplicate annotations referring to the same occurrence.

### Add

Create a new region and transcription when a supported field is visibly present but was not predicted.

## 6. Field-specific considerations

### Invoice date

Do not confuse invoice dates with delivery dates, order dates or payment deadlines.

### Invoice number

Do not confuse invoice identifiers with account numbers, customer references or purchase order identifiers.

### Total amount

Do not substitute subtotals, taxes, individual line-item prices or outstanding balances for an explicitly printed invoice total.

### Amount due

Annotate explicitly identified payable or outstanding amounts. Do not infer the amount due from arithmetic or from the invoice total alone.

### Purchase order

Do not confuse purchase order identifiers with postal codes, P.O. Box addresses, telephone numbers or unrelated reference numbers.

## 7. Missing and repeated fields

Not every invoice contains all five supported fields.

Do not create an annotation for an absent field.

Multiple genuine occurrences of a field may be retained when supported by the document and the existing annotation contract.

Total amount and amount due must remain separate field categories.

## 8. Review integrity

- Review the actual invoice image.
- Do not consult ground-truth annotations while correcting predictions.
- Do not access held-out test images or annotations.
- Do not automatically approve all imported predictions.
- Submit each invoice only after completing its visual review.
- Record unreadable or ambiguous cases honestly.
- Keep human-reviewed annotations separate from automated predictions.

## 9. Evaluation limitations

The review sample is intentionally enriched with difficult extraction cases and is not representative of the complete dataset.

Human-reviewed results must be compared with automated predictions on the identical document subset.

Human-reviewed performance must not be reported as fully automated extraction performance.

## 10. Completion criteria

All 20 selected development invoices must be individually reviewed.

All retained regions must contain a supported field label, valid bounding box and corresponding visible text transcription.

Reviewed annotations must be exported and independently validated before evaluation.