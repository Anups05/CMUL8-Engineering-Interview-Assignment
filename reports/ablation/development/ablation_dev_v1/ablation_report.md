# Development Ablation Study

| Configuration | Text F1 | Localization F1 | Joint F1 | Processing seconds |
|---|---:|---:|---:|---:|
| baseline | 49.21% | 38.95% | 33.30% | 0.616 |
| control | 48.28% | 46.78% | 41.22% | 17.384 |
| contrast | 48.54% | 47.05% | 41.49% | 110.200 |
| sparse | 50.71% | 49.40% | 43.67% | 126.146 |
| full | 50.71% | 49.40% | 43.67% | 235.821 |
| no_bbox | 50.71% | 39.36% | 34.74% | 218.004 |
| offline_policy | 52.17% | 50.46% | 44.81% | Not measured |
| integrated_policy | 52.17% | 50.46% | 44.81% | 132.572 |

## Recommended configuration

Integrated field policy with bounding-box refinement.

- Invoice date and invoice number: control + sparse OCR.
- Total amount, amount due and purchase order: control OCR.
- No contrast OCR in the selected configuration.

Joint F1 gain: 11.51 percentage points.
Runtime reduction versus full improved: 43.78%.

## Limitations

- Configuration selected using development results.
- Baseline runtime excludes cached OCR generation.
- Offline policy runtime was not measured.
- Runtime values are not cold-start benchmarks.
- Purchase order extraction remains weak.
- Independent branch merging may introduce cross-field conflicts.
- Held-out generalization has not yet been measured.
