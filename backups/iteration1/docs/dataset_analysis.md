# Dataset analysis

The supplied corpus contains 21555 JPEG files: 21555 readable, 0 corrupt. Decoded dimensions: (90, 140): 21555 files. Decoded modes: RGB: 21555 files. Sample sheets were generated and visually inspected across all ten labels. The inspected application is handwritten, photographed pen-on-paper digits; no source, license or writer IDs were supplied. Labels have not been exhaustively human verified. `results/label_review_candidates.json` records a visually ambiguous training example for human review; no unverified relabeling was performed.

| Digit | Original count | Final test correct acceptance |
|---|---:|---:|
| 0 | 2236 | 98.46% |
| 1 | 2241 | 99.40% |
| 2 | 2233 | 99.39% |
| 3 | 2202 | 99.37% |
| 4 | 2179 | 97.40% |
| 5 | 2126 | 98.89% |
| 6 | 2121 | 99.36% |
| 7 | 2116 | 99.37% |
| 8 | 2085 | 100.00% |
| 9 | 2016 | 97.95% |

The audit found 55 canonical duplicates, 20643 perceptual groups, 0 cross-label groups involving 0 images, and 812 images rejected by preprocessing (3.77% of the supplied digit corpus). This is a measured preprocessing false-rejection rate across the full source corpus, before classification. Original files and labels remain untouched. Conflicting/invalid images are quarantined in the manifest rather than silently relabeled. Duplicated canonical images contribute one example per split. Review the manifest and contact sheet before assigning confirmed label errors: perceptual similarity alone does not prove a wrong label.

| Split | Unique usable digits | Procedural negatives |
|---|---:|---:|
| train | 14472 | 5510 |
| validation | 3103 | 1443 |
| test | 3113 | 1510 |

Grouping: canonical SHA256 + (63-bit DCT pHash Hamming <=4 AND ink IoU >=0.92 AND mean absolute pixel difference <=0.015), transitive closure. Groups are assigned within each class using the recorded seed, approximately 70/15/15 by group count, not by raw image count. Near-duplicate detection is heuristic and cannot certify absence of every visually related image. No writer-disjoint claim is possible.

Negative images are generated as a pool, deduplicated canonically and grouped perceptually before 60/20/20 group assignment. Canonical duplicates, including blank images, are not repeated across splits. Negatives perceptually matching supplied digits are omitted (0 candidates) to avoid contradictory cross-split near-duplicates. This makes the synthetic-negative test narrower and potentially easier than arbitrary real-world negatives. Category counts are in `results/dataset_audit.json`. Blank rejection is also tested independently as a deterministic functional test.

Training uses class-weighted loss and mild affine augmentation (rotation ±12°, scaling, translation, shear), attenuation and Gaussian noise. No flips, 90°/180° rotations or identity-changing transforms are used. Raw brightness, blur, perspective and low-resolution changes are measured as fixed post-training diagnostics, not claimed as comprehensive training coverage.

The reported primary test metrics apply to the usable screened subset. Quarantine attrition is disclosed above; those metrics must not be read as whole-corpus accuracy. No valuable dataset was deleted.
