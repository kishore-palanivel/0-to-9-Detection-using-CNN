# Digit recognition: revised release

This release fixes the demonstrated input-processing defects and has been trained, calibrated, tested and evaluated. It is not a perfect recognizer for arbitrary images. The measured scope is one upright digit on a contrasting background, with controlled handwritten, printed and negative examples. Hands, real arbitrary objects and physical-camera performance remain unverified.

| Metric | Measured result |
|---|---:|
| Unaugmented training multiclass accuracy, before rejection | 99.51% |
| Validation multiclass accuracy, before rejection | 98.51% |
| Local test digit classification (closed set) | 99.00% |
| Local test correct acceptance, including preprocessing failures | 97.41% |
| Accuracy among accepted local digits | 99.65% |
| Local digit rejection / binary false negative rate | 2.25% |
| Local wrong accepted digits | 0.34% |
| Official MNIST closed-set classification | 99.10% |
| Official MNIST correct acceptance | 95.95% |
| Generated printed-digit correct acceptance | 99.70% |
| Negative false positive rate | 0.22% (3/1340) |
| Overall digit macro precision / recall / F1 | 99.49% / 96.36% / 97.83% |
| CPU mean / P95 processing latency | 7.341 / 9.221 ms |
| Sequential image throughput | 136.22 images/s |
| Neural checkpoint size | 768,947 bytes |
| Physical camera FPS | Not measured |

The local test contains 3202 source photos, including every preprocessing failure in its fixed partition. Official MNIST results use 10000 official test images. Generated printed tests contain 661 images. These are separate domains, not one representative real-world capture study. Precision/F1 for the combined test depend on its mixture of digit and negative domains. `results/metrics.json` contains full confusion matrices, class reports, denominators and uncertainty intervals.

## Corrections and selected implementation

1. Removed page-border components before threshold selection so black edges cannot erase faint ink. RGB channel contrast preserves colored pen strokes. Orientation checks handle tilted page lines.
2. Preserved nearby disconnected ink components rather than retaining only the largest stroke. This recovers the cropped faint 0 and broken-stroke 4; the difficult 4 also received labelled training feedback after rejection remained excessive. Rejected source photos decreased from 812 to 134 out of the same 21555 images (3.77% to 0.62%).
3. Retrained from scratch on a frozen, cross-domain duplicate-group protocol. Added a selected MNIST training subset, generated printed digits, multiple-character negatives and raw-space rotation, perspective, brightness, blur, noise and resolution changes.
4. Used a 40×40 CNN with 190,475 neural parameters and group normalization. Group normalization avoids dependence on running batch statistics. Training retains the best weighted validation-loss checkpoint, with dropout, AdamW, cosine scheduling and reproducible seeds.
5. Tested a separate HOG/linear-SVM shape model. Its standalone validation accuracy was weaker than the CNN, so deployment uses it only according to validation-selected fusion parameters. Runtime uses numeric coefficient arrays, not pickle. Selected view mode: `tta3`; shape weight: 0.0; shape contribution is active up to neural probability 1.0.
6. The long-tailed 9 and broken-stroke 4 remained unreliable after general changes and rejection calibration. Each labelled example and its complete duplicate group were moved into training feedback in successive phases. All affected validation rows were removed. Hard-example sampling and fine-tuning were executed. The independent test cache stayed byte-for-byte unchanged: `7ba18358ff2a70a5d80eaafe91d306a63efd3faeeedfd824ef75cfdef44c5de7`. The illustrated 4 and 9 are therefore seen training-feedback examples. The faint 0 remains outside training.
7. Calibrated branch temperatures, fusion profiles, per-class probability/margin/distance gates and the final operating point using validation only. The selected validation negative FPR is 0.51%. The policy targets empirical validation FPR below the configured 0.65%; Wilson uncertainty is reported separately. It is not a distribution-free false-positive guarantee.
8. Shared preprocessing and fusion code now serve offline evaluation and single-image inference. Model, shape-head and dataset fingerprints prevent mismatched artifacts. Added regression checks for faint strokes, tilted borders, dark-background augmentation, cache integrity and batch/single inference agreement.

## Per-class rejection settings

| Digit | Probability minimum | Margin minimum | Feature distance maximum |
|---|---:|---:|---:|
| 0 | 0.5 | 0.0 | 16.0 |
| 1 | 0.9 | 0.0 | 4.0 |
| 2 | 0.5 | 0.5 | 4.0 |
| 3 | 0.5 | 0.0 | 8.0 |
| 4 | 0.99 | 0.0 | 8.0 |
| 5 | 0.5 | 0.0 | 16.0 |
| 6 | 0.5 | 0.0 | 8.0 |
| 7 | 0.5 | 0.3 | 4.0 |
| 8 | 0.5 | 0.15 | 8.0 |
| 9 | 0.5 | 0.15 | 16.0 |

## Per-digit local correct acceptance

| Digit | Correct accepted / all local test images |
|---|---:|
| 0 | 98.90% |
| 1 | 93.09% |
| 2 | 99.07% |
| 3 | 98.81% |
| 4 | 94.37% |
| 5 | 98.19% |
| 6 | 97.78% |
| 7 | 97.44% |
| 8 | 97.31% |
| 9 | 98.96% |

The shown demonstration cases now pass 14/14. They are regression/validation examples, not the independent benchmark. Camera FPS is unmeasured; the reported throughput excludes acquisition and display. Latency is measured on already-decoded inputs and includes preprocessing, selected inference views, optional shape features and rejection.

## Targets and remaining limitations

The closed-set MNIST benchmark exceeds the 99% target, and aggregate procedural-negative FPR is below 1%. Local correct acceptance is 97.41%, below the 98% engineering target. Rejection costs are greatest for local digits 1 (93.09% correct acceptance) and 4 (94.37%). The independent MNIST correct-acceptance rate is 95.95%; closed-set accuracy alone hides this rejection cost. Further work requires validation examples representative of the actual capture environment and independently collected evaluation data. The final test results have not been used to adjust the delivered model or thresholds.

On the fixed 300-photo stress study, low-resolution correct acceptance is 91.33%; partial-input correct acceptance is 71.33% with 7.67% wrong acceptance. Completeness detection is therefore not solved. Blank/letter/noise demonstrations and the aggregate negative rate do not establish rejection of all real objects or unseen negative categories.
