# Final acceptance checklist

This is a scoped engineering delivery, not certification of all requested real-world conditions.

| Item | Verified status and evidence |
|---|---|
| Digits 0–9 supported | Trained on all ten labels; per-class test metrics recorded |
| Model trained and evaluated | 24 executed epochs; frozen independent partition evaluated |
| Best checkpoint saved | `models/best.pt`, bound calibration, source checkpoint and candidate retained |
| Independent test results | `results/metrics.json`; 3113 usable digits and 1510 procedural negatives; writer independence unknown |
| Non-digit rejection tested | Explicit unknown class, ROI gates, calibrated margin/probability and feature-distance gates; controlled negatives tested |
| False detections minimized | Observed procedural-negative FPR 0.33%; natural scenes and reliable incomplete-digit rejection remain unverified |
| Executable tests pass | 52 passed; 0 failures; 0 errors; physical webcam test skipped |
| Critical application defects | No critical crash observed in executed tests; this does not prove correctness for every environment/input |
| Invalid inputs handled | Missing/corrupt images and models, invalid arrays, calibration mismatch and unavailable/disconnected camera simulations tested |
| Application runs | Streamlit startup plus valid/corrupt upload tests; CLI and recorded-video paths executed |
| Dependencies documented | Isolated environment, requirements and exact lock; `pip check` passed |
| Performance graphs | Accuracy/loss, confusion matrix, per-digit, baseline comparison, threshold/FPR and prediction samples saved |
| README and exact commands | Installation, training, selection, evaluation, tests, upload app and optional video commands included |
| Original comparison and preservation | Original app/notebook/model/photo retained with hashes; retrospective comparison caveat documented |
| Remaining limitations | Full-source preprocessing rejection 3.77%; weak rotation/low-resolution/partial robustness; no physical camera or natural-negative certification |

The <1% target is an observed result on generated test negatives, not a general false-positive guarantee. Representative real-world ≥98% accuracy and physical ≥20 FPS remain unverified. No test-driven retuning or GitHub push was performed.
