# False detections and robustness

Observed negative-test FPR: 0.22%, 3/1340. Approximate image-level Wilson interval: 0.08%–0.66%. Correlated procedural families and model-selection effects limit interpretation of these intervals. Results do not certify natural scenes, hands or unseen objects.

| Negative family | Test samples | False positive rate |
|---|---:|---:|
| alphabet | 200 | 0.00% |
| cross | 204 | 0.00% |
| dots | 26 | 7.69% |
| multiple_digits | 134 | 0.00% |
| noise | 201 | 0.00% |
| rectangle | 201 | 0.00% |
| texture | 161 | 0.62% |
| triangle | 213 | 0.00% |

| Fixed local test condition | Samples | Correct acceptance | Rejected | Wrong acceptance |
|---|---:|---:|---:|---:|
| original | 300 | 98.33% | 1.33% | 0.33% |
| rotation_12 | 300 | 97.33% | 1.67% | 1.00% |
| blur | 300 | 98.00% | 1.67% | 0.33% |
| low_light | 300 | 98.00% | 1.67% | 0.33% |
| low_resolution | 300 | 91.33% | 6.33% | 2.33% |
| noise | 300 | 98.67% | 1.00% | 0.33% |
| perspective | 300 | 98.33% | 1.33% | 0.33% |
| partial | 300 | 71.33% | 21.00% | 7.67% |

The partial-input test preserves the source label for diagnostic comparison. A remaining fragment can resemble a different valid digit, so reliable completeness rejection is not established. Identical-looking symbols such as O/0 and I/1 need context. Confidence alone is not proof of digit presence; this system also uses foreground checks, an explicit unknown class, learned shape evidence where selected, margins and feature-distance rejection.

The model was frozen before these final diagnostics. No model or threshold tuning used final test outcomes. Threshold/FPR curves, false-accept examples and failure thumbnails are saved under `results/v2`.
