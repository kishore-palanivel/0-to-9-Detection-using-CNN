# Technical report

The implementation and controlled evaluations have been executed. The system is **not certified against all requested real-world acceptance targets**. It supports a cropped single complete handwritten digit on plain contrasting paper. Real camera reliability, hands, natural objects, writer-disjoint generalization and printed-digit recognition remain unverified.

## Actual final measurements

| Metric | Measured value |
|---|---:|
| Best checkpoint epoch | 22 |
| Train multiclass accuracy (unaugmented, 11 classes) | 99.87% |
| Validation multiclass accuracy | 99.34% |
| Independent test closed-set digit accuracy | 99.20% |
| Independent test correct accepted digits / all digits | 98.97% |
| Accuracy among accepted digits | 99.42% |
| Macro digit precision / recall / F1 | 99.27% / 98.96% / 99.11% |
| Non-digit false positive rate | 0.33% (5/1510) |
| FPR 95% Wilson interval | 0.14%–0.77% |
| Valid digit rejection / binary false negative rate | 0.45% |
| Wrong accepted digits / all digits | 0.58% |
| Mean end-to-end single-image latency | 7.679 ms |
| P95 end-to-end latency | 12.491 ms |
| Sequential image throughput | 130.23 images/s |
| Checkpoint size | 582,639 bytes |
| Physical camera FPS | Not measured |

False negative rate is binary presence rejection, not multiclass error; wrong accepted digits are reported separately. Digit precision includes digit confusions and false accepts from negatives. Primary denominators: 3113 digits, 1510 synthetic negatives. Wilson intervals are approximate image-level intervals; correlation within perceptual groups or procedural families can make them optimistic. Full confusion matrix, class report and predictions are in `results/metrics.json` and `results/test_predictions.npz`.

## Significant corrections

1. Removed the mismatch between grayscale training and threshold-inverted application input. The same contrast/polarity detection, connected-component ROI checks, aspect-preserving centering and 32×32 normalization now run for training preparation and inference.
2. Replaced the large fixed 64×64 CNN with a 32×32, 143,315-parameter CNN: 24/24/48/64 convolution channels, three pooling stages, a 96-unit feature layer and 11 outputs. It uses batch normalization, dropout and an explicit unknown class. No pretrained checkpoint is required for the improved model.
3. Replaced unseeded random splitting with a recorded, grouped manifest and test partition. Preserved the original checkpoint and source files with hashes.
4. Added deterministic seeds, class-weighted cross entropy, AdamW, cosine learning-rate scheduling, early stopping and atomic best-validation-loss checkpoint saving. 24 epochs executed in 800.0 seconds. Training graphs use actual augmented batch metrics; report train accuracy above is reevaluated without augmentation.
5. Added validation-only scalar temperature calibration, probability/margin gates, an explicit negative class and normalized feature-distance rejection. Training embeddings define class centers/variances; validation selects gates. Temperature is 1.4655; confidence cutoff 0.5; margin 0.15; feature-distance cutoff 16.0. Selection policy: 95% Wilson FPR upper bound <=1% on synthetic validation negatives; maximize correct_accept - 2*wrong_accept. If infeasible, minimize observed FPR.. Temperature scaling calibrates this validation distribution only; class probability does not prove digit presence.
6. Added safe RGB/grayscale/RGBA/palette input handling, EXIF orientation, transparency compositing, size limits, invalid/corrupt image errors, missing/corrupt checkpoint handling and calibration/model SHA256 binding.
7. Rebuilt the upload UI and added optional headless video processing with a central ROI, five-frame consistency and immediate reset on rejection. Camera unavailable/disconnected handling is simulated in tests; physical hardware is not marked passed.

## Target assessment

| Target | Status |
|---|---|
| ≥99% independent closed-set digit accuracy | Met on this screened corpus partition |
| ≥98% representative real-world accuracy | Not established: no representative independent capture set |
| <1% non-digit false positive rate | Observed on procedural negatives only |
| ≥20 camera FPS | Not measured; image throughput is a different measurement |
| Executable functional tests pass | 52 passed, 0 failed, 0 errors; 1 hardware test skipped |
| Stable physical real-time predictions | Not established; stability filter and recorded-video path tested |

No test-set threshold or model optimization was performed after final evaluation. See the separate testing and improvement reports for scope and remaining work.
