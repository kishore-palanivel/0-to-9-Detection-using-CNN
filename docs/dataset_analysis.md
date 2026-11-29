# Dataset and split audit

Original source images remain unchanged: 21555 handwritten photographs. The revised preprocessing rejects 134 (0.62%). Invalid positive images are retained in evaluation, so they count as false rejections. Training omits unusable positive tensors and deduplicates exact canonical training inputs without deleting source files.

The original file audit decoded 21555/21555 images, found 0 corrupt files and 55 exact canonical duplicates under the preceding preprocessing. Every source photo is 90 by 140 pixels, RGB. Local class counts range from 2016 to 2241; training uses inverse-frequency class weights rather than deleting majority-class data. Samples from all ten classes are shown in the visual demonstrations. Duplicate-conflict checks cannot establish that every supplied label is correct; an exhaustive human label audit was not performed.

| Split | Domain | Rows |
|---|---|---:|
| train | local | 15059 |
| train | mnist | 14809 |
| train | printed | 1941 |
| train | negative | 9276 |
| validation | local | 3294 |
| validation | mnist | 1986 |
| validation | printed | 398 |
| validation | reference | 1 |
| validation | negative | 1384 |
| test | local | 3202 |
| test | mnist | 10205 |
| test | printed | 661 |
| test | negative | 1340 |

| Class | Training rows | Validation rows | Test rows |
|---|---:|---:|---:|
| 0 | 3230 | 581 | 1405 |
| 1 | 3064 | 547 | 1765 |
| 2 | 3248 | 579 | 1438 |
| 3 | 3199 | 617 | 1396 |
| 4 | 3265 | 562 | 1334 |
| 5 | 3175 | 541 | 1302 |
| 6 | 3180 | 576 | 1323 |
| 7 | 3148 | 560 | 1436 |
| 8 | 3170 | 568 | 1321 |
| 9 | 3130 | 548 | 1348 |
| Unknown | 9276 | 1384 | 1340 |

Counts include all manifest rows before training removes unusable or exact duplicate tensors. Feedback hard-example sampling deliberately changes the training exposure frequencies; it does not rebalance the test distribution.

Grouping combines first-iteration local duplicate groups with canonical equality and content-verified perceptual similarity across domains. Official MNIST test anchors take priority. Some training-pool samples are consequently held out with matching test groups. The official benchmark is separately filtered to the original MNIST test indices. All test rows and labels remain present.

MNIST archive SHA256: `731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`. [Official Keras source and license](https://keras.io/api/datasets/mnist/): Yann LeCun and Corinna Cortes, CC BY-SA 3.0. The experiment selected a subset of the official training pool; it did not train on every official training image. Additional arrays, source indices, split assignments, fingerprints and generator metadata are preserved in `data/v2_final` and `results/v2/dataset_audit.json`.

Generated positive font families were assigned by family, with separate validation/test families. Negative glyphs use common fonts across splits, so this is not complete isolation from all font appearance. Generated negatives include letters, shapes, noise, texture, dots and digit strings. They are not a natural-object photo corpus. Content grouping found 1 cross-label ambiguity group; conflicting training groups are excluded from training by the protocol.

Two labelled examples, the long-tailed 9 and broken-stroke 4, and their duplicate groups entered training as explicit feedback. Their validation/stress counterparts were removed; the locked test cache hash is unchanged. The faint 0 and ten original class demonstrations remain outside training. No test labels were changed or difficult test images removed. Writer identity and source provenance of the supplied photos were unavailable, so writer-disjoint or independently captured local accuracy cannot be certified.
