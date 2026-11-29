# Original versus improved

| Pipeline | Measured digit accuracy | Interpretation |
|---|---:|---|
| Original app fixed inverted threshold | 14.10% | Retrospective, possibly seen during original training |
| Original checkpoint, notebook grayscale | 99.26% | Retrospective, possibly seen during original training |
| Improved closed-set classifier | 99.20% | Group-held-out screened test digits |
| Improved complete rejection pipeline | 98.97% | Correct accepted / all screened test digits |

The historical notebook printed 98.17% validation accuracy, but did not save the split or seed; this is historical output, not a reproduced independent baseline. It also contains an inference-cell NameError. The baseline script measured both original preprocessing variants before improved training. For non-digit inputs the original app FPR was 100.00%; improved procedural-test FPR was 0.33%. Original checkpoint: 8,775,141 bytes; improved checkpoint: 582,639 bytes.

The principal verified improvements are shared preprocessing, measured rejection, reproducibility, grouped splits, error handling, modular code and automated tests. The direct accuracy comparison is limited by original training contamination and should not be interpreted as a controlled architecture-only gain. The final checkpoint was selected by validation, not the test set.

An executed post-training experiment refreshed batch-normalization statistics on 19968 unaugmented training images. Validation loss changed from 0.025759 to 0.024195; validation accuracy changed from 99.34% to 99.27%. Both candidates were then calibrated on validation data. The refreshed candidate was rejected using correct acceptance, wrong acceptance and the validation false-positive bound; see `results/model_selection.json`. The preceding checkpoint is preserved in `models/best_before_bn.pt`. Training curves show the original epoch measurements; this separate experiment is recorded in `results/bn_experiment.json`.

Remaining work requires new evidence: independently captured complete digits, verified writer IDs, natural negatives including hands/objects, physical camera runs, and human review of suspected label conflicts and quarantined photographs. Collect those data before calibrating a deployment threshold. Keep a new locked external test set for that next iteration. Existing source photos alone cannot establish the requested real-world guarantees.
