# False-detection analysis

The original app always returned one of ten digit classes: measured non-digit false positive rate 100.00%. The improved system observed 5 false accepts in 1510 grouped procedural test negatives (0.33%). The cost is 0.45% rejection of usable test digits. This tradeoff must be considered alongside 98.97% correct acceptance.

| Procedural category | Test count | False positive rate |
|---|---:|---:|
| alphabet | 300 | 1.00% |
| blank | 1 | 0.00% |
| cross | 5 | 0.00% |
| dots | 15 | 6.67% |
| noise | 226 | 0.00% |
| rectangle | 325 | 0.00% |
| texture | 261 | 0.38% |
| triangle | 377 | 0.00% |

Not all generated categories necessarily remain in every partition: canonical/perceptual duplicates are grouped, including the unique canonical blank. Blank images are covered separately by functional tests. No natural photo corpus of hands, arbitrary objects or textured camera backgrounds was available, and these tests were not fabricated. Generated letters can resemble digits; no image-only classifier can reliably resolve genuinely identical O/0 or I/1 symbols without context.

The validation search and threshold-FPR plot are saved in `results/calibration_search.json` and `results/graphs/threshold_fpr.png`. Final test negatives were not used for tuning. Rejection combines foreground geometry, explicit negative-class competition, confidence/margin and training-feature distance. Feature distance is a heuristic, not a formal open-set guarantee.

Visual inspection of incorrect/rejected canonical thumbnails found partially retained strokes after connected-component selection, along with ambiguous 2/7 and 4/6 shapes. A valid-looking wrong crop can still receive high class probability. Fixing those residual segmentation failures needs additional validation; the final test labels, model and thresholds were left unchanged. The supplied 3D printed reference digit was also evaluated diagnostically and returned Unknown (`results/reference_prediction.json`); this is one example, not printed-digit validation.

| Fixed post-training stress condition | Samples | Correct accepted | Rejected |
|---|---:|---:|---:|
| original | 300 | 99.33% | 0.33% |
| rotation_12 | 300 | 92.67% | 7.00% |
| blur | 300 | 98.67% | 0.67% |
| low_light | 300 | 99.33% | 0.33% |
| low_resolution | 300 | 67.67% | 27.33% |
| noise | 300 | 98.67% | 1.00% |
| perspective | 300 | 98.33% | 1.67% |
| partial | 300 | 81.33% | 9.33% |

Partial-visibility accuracy measures survival of the original label; it does not imply that every truncated image still contains an identifiable digit. The model accepted 90.67% of the partially erased inputs, so reliable rejection of incomplete digits has **not** been established. These are not included in the non-digit FPR denominator because many remaining shapes still resemble valid digits. Rotation and low-resolution results are material limitations: 12-degree raw-image rotation achieved 92.67%, and 20×20 downsampling achieved 67.67%. Rotating the raw photograph also rotates its paper borders. The final model was not tuned in response to these test diagnostics. Arbitrary orientations, digit strings, occlusion and severe perspective are unsupported.
