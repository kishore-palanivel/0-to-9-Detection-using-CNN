# Executed improvement cycle

| Demonstrated image | Label | Previous output | Revised output | Evaluation role |
|---|---:|---|---|---|
| Zero_full (1998).jpg | 0 | Unknown | 0 | Held out from training; used in validation |
| Nine_full (1195).jpg | 9 | Unknown | 9 | Training feedback |
| Four_full (1437).jpg | 4 | 7 | 4 | Training feedback |
| nine-706889_1280.jpg | 9 | Unknown | 9 | Held out from training; used in validation |

The faint 0 is outside training. The long-tailed 9 and broken-stroke 4 were deliberately added as labelled training feedback after broader changes remained unreliable. Their corrected outputs demonstrate learned feedback, not independent generalization. Printed-domain support was added in this iteration; the 3D reference is one diagnostic example.

Executed trials include the preceding CNN, contrast/component preprocessing changes, a new CNN trained from scratch, a HOG/linear-SVM alternative, neural/shape fusion profiles, three-view inference, class-specific rejection policies, and feedback fine-tuning with hard-example sampling. Candidate selection and rejected trial results are recorded in `results/v2` and the first calibration snapshot in `results/v2/calibration_trial1`.

Base training executed 22 epochs, the first feedback phase 4 epochs, and the final refinement 2 epochs. Selected final checkpoint epoch: 2. Earlier stricter rejection was compared with a lower-rejection empirical operating point on validation before the final test was run. A threshold-only attempt to preserve the difficult 4 reduced overall coverage excessively and was discarded. The final false-positive target and actual rejection cost are reported alongside accuracy.

The first report's 99.20% classification / 98.97% correct-acceptance figures used a screened local subset and a different partition. Current local evaluation includes preprocessing failures and uses a new from-scratch training protocol; those percentages are not a controlled architecture-only comparison. The directly comparable full-source preprocessing rejection count improved from 812 to 134. Original files, first-release models and reports remain in `backups/original` and `backups/iteration1`.

## Preserved original-model measurements

| Pipeline | Recorded measurement | Interpretation |
|---|---:|---|
| Original app's inverted-threshold input | 14.10%, 3113 photos | Retrospective familiar-corpus result |
| Original checkpoint with notebook grayscale input | 99.26%, 3113 photos | Retrospective familiar-corpus result |
| Original forced classifier on negatives | 100.00% FPR, 1510 negatives | Every input forced to a digit |
| Revised local group-held-out test | 97.41% correct acceptance | New partition; includes preprocessing failures |
| Revised held-out procedural negatives | 0.22% FPR, 1340 negatives | New generated partition |

The original checkpoint's random training split was never saved. Its overlap with these original photos cannot be ruled out, so the historical figures are not independent test estimates or a controlled before/after accuracy experiment. The original notebook recorded 98.17% validation accuracy. The neural checkpoint decreased from 8,775,141 to 768,947 bytes. Original measurements and their caveats remain in `backups/iteration1/results/baseline.json`.
