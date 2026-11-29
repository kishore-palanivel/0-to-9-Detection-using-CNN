"""Generate honest reports from actual artifacts; never invent missing results."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import xml.etree.ElementTree as ET
from src.common import ROOT


def load(name): return json.loads((ROOT/name).read_text())
def pct(x): return f'{x*100:.2f}%'
def write(name,text): (ROOT/'docs'/name).write_text(text,encoding='utf-8')


def main():
    if load('results/metrics.json').get('generation')==2:
        from scripts.build_reports_v2 import main as build_v2
        return build_v2()
    a=load('results/dataset_audit.json'); b=load('results/baseline.json'); m=load('results/metrics.json'); h=load('results/history_best.json')
    t=m['test']; p=m['performance']; c=m['calibration']
    bn=load('results/bn_experiment.json')
    reference=load('results/reference_prediction.json')
    root=ET.parse(ROOT/'results/tests.xml').getroot(); suites=[root] if root.tag=='testsuite' else list(root.findall('testsuite'))
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    passed=counts['tests']-counts['failures']-counts['errors']-counts['skipped']
    class_rows='\n'.join(f'| {i} | {a["class_counts"][str(i)]} | {pct(t["per_digit_accuracy"][str(i)])} |' for i in range(10))
    size_description=', '.join(f'{size}: {count} files' for size,count in a['image_sizes'].items())
    mode_description=', '.join(f'{mode}: {count} files' for mode,count in a['modes'].items())
    split_rows='\n'.join(f'| {s} | {sum(v.values())} | {a["negative_samples"][s]["count"]} |' for s,v in a['split_counts'].items())
    write('dataset_analysis.md',f'''# Dataset analysis

The supplied corpus contains {a['total_files']} JPEG files: {a['readable']} readable, {len(a['corrupt'])} corrupt. Decoded dimensions: {size_description}. Decoded modes: {mode_description}. Sample sheets were generated and visually inspected across all ten labels. The inspected application is handwritten, photographed pen-on-paper digits; no source, license or writer IDs were supplied. Labels have not been exhaustively human verified. `results/label_review_candidates.json` records a visually ambiguous training example for human review; no unverified relabeling was performed.

| Digit | Original count | Final test correct acceptance |
|---|---:|---:|
{class_rows}

The audit found {a['exact_canonical_duplicate_count']} canonical duplicates, {a['perceptual_groups']} perceptual groups, {len(a['cross_label_conflicting_groups'])} cross-label groups involving {a['conflict_images']} images, and {a['invalid_preprocessing']} images rejected by preprocessing ({pct(a['invalid_preprocessing']/a['total_files'])} of the supplied digit corpus). This is a measured preprocessing false-rejection rate across the full source corpus, before classification. Original files and labels remain untouched. Conflicting/invalid images are quarantined in the manifest rather than silently relabeled. Duplicated canonical images contribute one example per split. Review the manifest and contact sheet before assigning confirmed label errors: perceptual similarity alone does not prove a wrong label.

| Split | Unique usable digits | Procedural negatives |
|---|---:|---:|
{split_rows}

Grouping: {load('data/manifest.json')['grouping']}. Groups are assigned within each class using the recorded seed, approximately 70/15/15 by group count, not by raw image count. Near-duplicate detection is heuristic and cannot certify absence of every visually related image. No writer-disjoint claim is possible.

Negative images are generated as a pool, deduplicated canonically and grouped perceptually before 60/20/20 group assignment. Canonical duplicates, including blank images, are not repeated across splits. Negatives perceptually matching supplied digits are omitted ({a['negative_samples']['omitted_digit_perceptual_matches']} candidates) to avoid contradictory cross-split near-duplicates. This makes the synthetic-negative test narrower and potentially easier than arbitrary real-world negatives. Category counts are in `results/dataset_audit.json`. Blank rejection is also tested independently as a deterministic functional test.

Training uses class-weighted loss and mild affine augmentation (rotation ±12°, scaling, translation, shear), attenuation and Gaussian noise. No flips, 90°/180° rotations or identity-changing transforms are used. Raw brightness, blur, perspective and low-resolution changes are measured as fixed post-training diagnostics, not claimed as comprehensive training coverage.

The reported primary test metrics apply to the usable screened subset. Quarantine attrition is disclosed above; those metrics must not be read as whole-corpus accuracy. No valuable dataset was deleted.
''')
    write('technical_report.md',f'''# Technical report

The implementation and controlled evaluations have been executed. The system is **not certified against all requested real-world acceptance targets**. It supports a cropped single complete handwritten digit on plain contrasting paper. Real camera reliability, hands, natural objects, writer-disjoint generalization and printed-digit recognition remain unverified.

## Actual final measurements

| Metric | Measured value |
|---|---:|
| Best checkpoint epoch | {__import__('torch').load(ROOT/'models/best.pt',weights_only=True,map_location='cpu')['epoch']} |
| Train multiclass accuracy (unaugmented, 11 classes) | {pct(m['train']['multiclass_raw_accuracy'])} |
| Validation multiclass accuracy | {pct(m['validation']['multiclass_raw_accuracy'])} |
| Independent test closed-set digit accuracy | {pct(t['closed_set_digit_accuracy'])} |
| Independent test correct accepted digits / all digits | {pct(t['end_to_end_digit_accuracy'])} |
| Accuracy among accepted digits | {pct(t['accepted_digit_accuracy']) if t['accepted_digit_accuracy'] is not None else 'N/A'} |
| Macro digit precision / recall / F1 | {pct(t['macro_precision_digits'])} / {pct(t['macro_recall_digits'])} / {pct(t['macro_f1_digits'])} |
| Non-digit false positive rate | {pct(t['false_positive_rate'])} ({t['false_positive_count']}/{t['negative_samples']}) |
| FPR 95% Wilson interval | {pct(t['fpr_95_percent_wilson'][0])}–{pct(t['fpr_95_percent_wilson'][1])} |
| Valid digit rejection / binary false negative rate | {pct(t['digit_rejection_rate'])} |
| Wrong accepted digits / all digits | {pct(t['digit_wrong_accept_rate'])} |
| Mean end-to-end single-image latency | {p['single_image_end_to_end_mean_ms']:.3f} ms |
| P95 end-to-end latency | {p['p95_ms']:.3f} ms |
| Sequential image throughput | {p['sequential_images_per_second']:.2f} images/s |
| Checkpoint size | {m['model_bytes']:,} bytes |
| Physical camera FPS | Not measured |

False negative rate is binary presence rejection, not multiclass error; wrong accepted digits are reported separately. Digit precision includes digit confusions and false accepts from negatives. Primary denominators: {t['digit_samples']} digits, {t['negative_samples']} synthetic negatives. Wilson intervals are approximate image-level intervals; correlation within perceptual groups or procedural families can make them optimistic. Full confusion matrix, class report and predictions are in `results/metrics.json` and `results/test_predictions.npz`.

## Significant corrections

1. Removed the mismatch between grayscale training and threshold-inverted application input. The same contrast/polarity detection, connected-component ROI checks, aspect-preserving centering and 32×32 normalization now run for training preparation and inference.
2. Replaced the large fixed 64×64 CNN with a 32×32, {m['model_parameters']:,}-parameter CNN: 24/24/48/64 convolution channels, three pooling stages, a 96-unit feature layer and 11 outputs. It uses batch normalization, dropout and an explicit unknown class. No pretrained checkpoint is required for the improved model.
3. Replaced unseeded random splitting with a recorded, grouped manifest and test partition. Preserved the original checkpoint and source files with hashes.
4. Added deterministic seeds, class-weighted cross entropy, AdamW, cosine learning-rate scheduling, early stopping and atomic best-validation-loss checkpoint saving. {len(h['epochs'])} epochs executed in {h['elapsed_seconds']:.1f} seconds. Training graphs use actual augmented batch metrics; report train accuracy above is reevaluated without augmentation.
5. Added validation-only scalar temperature calibration, probability/margin gates, an explicit negative class and normalized feature-distance rejection. Training embeddings define class centers/variances; validation selects gates. Temperature is {c['temperature']:.4f}; confidence cutoff {c['confidence_threshold']}; margin {c['margin_threshold']}; feature-distance cutoff {c['distance_threshold']}. Selection policy: {c['selection_policy']}. Temperature scaling calibrates this validation distribution only; class probability does not prove digit presence.
6. Added safe RGB/grayscale/RGBA/palette input handling, EXIF orientation, transparency compositing, size limits, invalid/corrupt image errors, missing/corrupt checkpoint handling and calibration/model SHA256 binding.
7. Rebuilt the upload UI and added optional headless video processing with a central ROI, five-frame consistency and immediate reset on rejection. Camera unavailable/disconnected handling is simulated in tests; physical hardware is not marked passed.

## Target assessment

| Target | Status |
|---|---|
| ≥99% independent closed-set digit accuracy | {'Met on this screened corpus partition' if t['closed_set_digit_accuracy']>=.99 else 'Not met'} |
| ≥98% representative real-world accuracy | Not established: no representative independent capture set |
| <1% non-digit false positive rate | {'Observed on procedural negatives only' if t['false_positive_rate']<.01 else 'Not met on procedural negatives'} |
| ≥20 camera FPS | Not measured; image throughput is a different measurement |
| Executable functional tests pass | {passed} passed, {counts['failures']} failed, {counts['errors']} errors; {counts['skipped']} hardware test skipped |
| Stable physical real-time predictions | Not established; stability filter and recorded-video path tested |

No test-set threshold or model optimization was performed after final evaluation. See the separate testing and improvement reports for scope and remaining work.
''')
    negatives='\n'.join(f'| {cat} | {v["count"]} | {pct(v["false_positive_rate"])} |' for cat,v in m['negative_categories'].items())
    stress='\n'.join(f'| {kind} | {v["samples"]} | {pct(v["end_to_end_accuracy"])} | {pct(v["rejection_rate"])} |' for kind,v in m['stress_diagnostics'].items())
    write('false_detection_analysis.md',f'''# False-detection analysis

The original app always returned one of ten digit classes: measured non-digit false positive rate {pct(b['original_app_negatives']['false_positive_rate'])}. The improved system observed {t['false_positive_count']} false accepts in {t['negative_samples']} grouped procedural test negatives ({pct(t['false_positive_rate'])}). The cost is {pct(t['digit_rejection_rate'])} rejection of usable test digits. This tradeoff must be considered alongside {pct(t['end_to_end_digit_accuracy'])} correct acceptance.

| Procedural category | Test count | False positive rate |
|---|---:|---:|
{negatives}

Not all generated categories necessarily remain in every partition: canonical/perceptual duplicates are grouped, including the unique canonical blank. Blank images are covered separately by functional tests. No natural photo corpus of hands, arbitrary objects or textured camera backgrounds was available, and these tests were not fabricated. Generated letters can resemble digits; no image-only classifier can reliably resolve genuinely identical O/0 or I/1 symbols without context.

The validation search and threshold-FPR plot are saved in `results/calibration_search.json` and `results/graphs/threshold_fpr.png`. Final test negatives were not used for tuning. Rejection combines foreground geometry, explicit negative-class competition, confidence/margin and training-feature distance. Feature distance is a heuristic, not a formal open-set guarantee.

Visual inspection of incorrect/rejected canonical thumbnails found partially retained strokes after connected-component selection, along with ambiguous 2/7 and 4/6 shapes. A valid-looking wrong crop can still receive high class probability. Fixing those residual segmentation failures needs additional validation; the final test labels, model and thresholds were left unchanged. The supplied 3D printed reference digit was also evaluated diagnostically and returned {reference['prediction']['status']} (`results/reference_prediction.json`); this is one example, not printed-digit validation.

| Fixed post-training stress condition | Samples | Correct accepted | Rejected |
|---|---:|---:|---:|
{stress}

Partial-visibility accuracy measures survival of the original label; it does not imply that every truncated image still contains an identifiable digit. The model accepted {pct(1-m['stress_diagnostics']['partial']['rejection_rate'])} of the partially erased inputs, so reliable rejection of incomplete digits has **not** been established. These are not included in the non-digit FPR denominator because many remaining shapes still resemble valid digits. Rotation and low-resolution results are material limitations: 12-degree raw-image rotation achieved {pct(m['stress_diagnostics']['rotation_12']['end_to_end_accuracy'])}, and 20×20 downsampling achieved {pct(m['stress_diagnostics']['low_resolution']['end_to_end_accuracy'])}. Rotating the raw photograph also rotates its paper borders. The final model was not tuned in response to these test diagnostics. Arbitrary orientations, digit strings, occlusion and severe perspective are unsupported.
''')
    write('improvement_report.md',f'''# Original versus improved

| Pipeline | Measured digit accuracy | Interpretation |
|---|---:|---|
| Original app fixed inverted threshold | {pct(b['original_app_threshold_inverted']['accuracy'])} | Retrospective, possibly seen during original training |
| Original checkpoint, notebook grayscale | {pct(b['notebook_grayscale']['accuracy'])} | Retrospective, possibly seen during original training |
| Improved closed-set classifier | {pct(t['closed_set_digit_accuracy'])} | Group-held-out screened test digits |
| Improved complete rejection pipeline | {pct(t['end_to_end_digit_accuracy'])} | Correct accepted / all screened test digits |

The historical notebook printed {pct(b['notebook_recorded_validation_accuracy'])} validation accuracy, but did not save the split or seed; this is historical output, not a reproduced independent baseline. It also contains an inference-cell NameError. The baseline script measured both original preprocessing variants before improved training. For non-digit inputs the original app FPR was {pct(b['original_app_negatives']['false_positive_rate'])}; improved procedural-test FPR was {pct(t['false_positive_rate'])}. Original checkpoint: {b['model_bytes']:,} bytes; improved checkpoint: {m['model_bytes']:,} bytes.

The principal verified improvements are shared preprocessing, measured rejection, reproducibility, grouped splits, error handling, modular code and automated tests. The direct accuracy comparison is limited by original training contamination and should not be interpreted as a controlled architecture-only gain. The final checkpoint was selected by validation, not the test set.

An executed post-training experiment refreshed batch-normalization statistics on {bn['training_images_used']} unaugmented training images. Validation loss changed from {bn['before']['validation_loss']:.6f} to {bn['after']['validation_loss']:.6f}; validation accuracy changed from {pct(bn['before']['validation_accuracy'])} to {pct(bn['after']['validation_accuracy'])}. Both candidates were then calibrated on validation data. The refreshed candidate was {'selected' if bn['selected'] else 'rejected'} using correct acceptance, wrong acceptance and the validation false-positive bound; see `results/model_selection.json`. The preceding checkpoint is preserved in `models/best_before_bn.pt`. Training curves show the original epoch measurements; this separate experiment is recorded in `results/bn_experiment.json`.

Remaining work requires new evidence: independently captured complete digits, verified writer IDs, natural negatives including hands/objects, physical camera runs, and human review of suspected label conflicts and quarantined photographs. Collect those data before calibrating a deployment threshold. Keep a new locked external test set for that next iteration. Existing source photos alone cannot establish the requested real-world guarantees.
''')
    write('testing_report.md',f'''# Testing report

Actual pytest XML: `results/tests.xml`. Executed: {counts['tests']} cases; {passed} passed, {counts['failures']} failed, {counts['errors']} errors, {counts['skipped']} explicitly skipped. The physical-camera test is skipped and must not be counted as a hardware pass.

Executed coverage includes all ten digit labels, deterministic model inference, image modes/polarity/centering, low-contrast rejection, invalid arrays, corrupted/missing images, multiple foreground regions, original-model preservation, frozen split integrity, missing/corrupt models, calibration/checkpoint binding, non-digit class rejection, no stale temporal predictions, simulated unavailable/disconnected cameras, a generated MJPEG recording through the complete annotation pipeline and Streamlit startup. Digit inference smoke tests verify execution and valid outputs; measured per-class accuracy is in the independent evaluation, not inferred from smoke tests.

The training and evaluation commands were executed against the supplied data in the isolated `.venv`. Dependency consistency was checked with `pip check`; sources were compiled with `compileall`. `requirements-lock.txt` records the installed versions. Performance measurement includes disk image loading, preprocessing and single-image inference over {p['samples']} test images after warmup; it excludes application startup and browser rendering.

Not performed: physical webcam acquisition/disconnection, live FPS measurement, real hands/objects, independent writer/camera generalization and exhaustive human relabeling. No hardware-dependent result is reported as passed. These limitations prevent declaring every real-world acceptance item complete.

Rerun: `.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml`, then `.venv/Scripts/python.exe scripts/build_reports.py`. See README for training, calibration and final evaluation commands.
''')
    write('acceptance_checklist.md',f'''# Final acceptance checklist

This is a scoped engineering delivery, not certification of all requested real-world conditions.

| Item | Verified status and evidence |
|---|---|
| Digits 0–9 supported | Trained on all ten labels; per-class test metrics recorded |
| Model trained and evaluated | {len(h['epochs'])} executed epochs; frozen independent partition evaluated |
| Best checkpoint saved | `models/best.pt`, bound calibration, source checkpoint and candidate retained |
| Independent test results | `results/metrics.json`; {t['digit_samples']} usable digits and {t['negative_samples']} procedural negatives; writer independence unknown |
| Non-digit rejection tested | Explicit unknown class, ROI gates, calibrated margin/probability and feature-distance gates; controlled negatives tested |
| False detections minimized | Observed procedural-negative FPR {pct(t['false_positive_rate'])}; natural scenes and reliable incomplete-digit rejection remain unverified |
| Executable tests pass | {passed} passed; {counts['failures']} failures; {counts['errors']} errors; physical webcam test skipped |
| Critical application defects | No critical crash observed in executed tests; this does not prove correctness for every environment/input |
| Invalid inputs handled | Missing/corrupt images and models, invalid arrays, calibration mismatch and unavailable/disconnected camera simulations tested |
| Application runs | Streamlit startup plus valid/corrupt upload tests; CLI and recorded-video paths executed |
| Dependencies documented | Isolated environment, requirements and exact lock; `pip check` passed |
| Performance graphs | Accuracy/loss, confusion matrix, per-digit, baseline comparison, threshold/FPR and prediction samples saved |
| README and exact commands | Installation, training, selection, evaluation, tests, upload app and optional video commands included |
| Original comparison and preservation | Original app/notebook/model/photo retained with hashes; retrospective comparison caveat documented |
| Remaining limitations | Full-source preprocessing rejection {pct(a['invalid_preprocessing']/a['total_files'])}; weak rotation/low-resolution/partial robustness; no physical camera or natural-negative certification |

The <1% target is an observed result on generated test negatives, not a general false-positive guarantee. Representative real-world ≥98% accuracy and physical ≥20 FPS remain unverified. No test-driven retuning or GitHub push was performed.
''')
    print('Reports generated from actual metrics and test XML')


if __name__=='__main__': main()
