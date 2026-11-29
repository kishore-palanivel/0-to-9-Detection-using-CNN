# Acceptance status

| Item | Actual status |
|---|---|
| All ten digits trained and evaluated | Verified |
| Best model and matching calibration saved | Verified, epoch 2 of feedback training |
| Independent benchmark retained | Verified; official MNIST test and local group-held-out partition |
| Feedback/test leakage prevented | Test cache hash unchanged; feedback group removed from validation |
| Demonstrated regressions | 14/14 correct; two cases used for labelled training feedback |
| Non-digit rejection | Tested on procedural negatives; FPR 0.22% |
| 99% standard classification benchmark target | Official MNIST 99.10%; correct acceptance separately 95.95% |
| 98% local correct-acceptance target | Not met: 97.41%; rejection and class confusion remain |
| Automated executable tests | 78 passed, 0 failures, 0 errors |
| Physical webcam | Not executed |
| Invalid input and failure handling | Executed automated coverage |
| App/CLI/video | Startup, upload and recorded-video paths tested |
| Documentation, dependencies, graphs | Saved with actual metrics and commands |
| Perfect arbitrary-image recognition | Not established; semantic ambiguity, partial digits and unknown capture conditions remain |
| Real-world ≥98% / camera ≥20 FPS certification | Requires independent capture data and hardware testing |

No critical application crash was observed in the executed suite. This is scoped verification, not proof that every input will be recognized correctly.
