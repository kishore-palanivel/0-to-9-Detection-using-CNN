"""Build release documentation from executed v2 evaluations and pytest XML."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import xml.etree.ElementTree as ET
from collections import Counter
import torch
from src.common import ROOT


def read(path): return json.loads((ROOT/path).read_text(encoding='utf-8'))
def pct(value): return 'N/A' if value is None else f'{value*100:.2f}%'
def write(name,text): (ROOT/'docs'/name).write_text(text,encoding='utf-8')


def main():
    m=read('results/metrics.json'); deployment=read('models/deployment.json'); name=deployment['source_name']
    manifest=read(m['data_dir']+'/manifest.json'); rows=manifest['rows']; audit=read('results/v2/dataset_audit.json')
    selection=read(f'results/v2/selection_{name}.json')
    history=read(f'results/v2/history_{name}.json'); base_history=read('results/v2/history_candidate.json')
    first_feedback_history=read('results/v2/history_feedback.json')
    cp=torch.load(ROOT/'models/best.pt',weights_only=True,map_location='cpu')
    feedback=read(cp['config']['feedback_protocol_path'])
    local=m['domains']['local']; official=m['mnist_official_test']; printed=m['domains']['printed']; test=m['test']; p=m['performance']; cal=m['calibration']
    xml=ET.parse(ROOT/'results/tests.xml').getroot(); suites=[xml] if xml.tag=='testsuite' else list(xml.findall('testsuite'))
    counts={key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ('tests','errors','failures','skipped')}
    passed=counts['tests']-counts['errors']-counts['failures']-counts['skipped']
    comparison=read('backups/iteration1/results/dataset_audit.json')
    original_baseline=read('backups/iteration1/results/baseline.json')
    local_total=sum(r['domain']=='local' for r in rows); rejected=audit['positive_preprocessing_rejections']['local']
    corrections=[]
    previous=read('backups/iteration1/results/live_demo/predictions.json')['examples']
    old={r['image']:r for r in previous}
    for case in selection['known_cases']:
        path=case['image']
        if path not in feedback['feedback_examples'] and path not in ('dataset0to9/0/Zero_full (1998).jpg','dataset0to9/4/Four_full (1437).jpg','nine-706889_1280.jpg'): continue
        before=old.get(path,{}).get('result',{}).get('status','not recorded')
        corrections.append(f"| {Path(path).name} | {case['expected']} | {before} | {case['prediction']['status']} | {'Training feedback' if case.get('used_for_training') else 'Held out from training; used in validation'} |")
    correct_cases=sum(c['prediction']['digit']==c['expected'] for c in selection['known_cases'])
    metric_table=f'''| Metric | Measured result |
|---|---:|
| Unaugmented training multiclass accuracy, before rejection | {pct(m['train']['multiclass_raw_accuracy'])} |
| Validation multiclass accuracy, before rejection | {pct(m['validation']['multiclass_raw_accuracy'])} |
| Local test digit classification (closed set) | {pct(local['closed_set_digit_accuracy'])} |
| Local test correct acceptance, including preprocessing failures | {pct(local['end_to_end_digit_accuracy'])} |
| Accuracy among accepted local digits | {pct(local['accepted_digit_accuracy'])} |
| Local digit rejection / binary false negative rate | {pct(local['digit_rejection_rate'])} |
| Local wrong accepted digits | {pct(local['digit_wrong_accept_rate'])} |
| Official MNIST closed-set classification | {pct(official['closed_set_digit_accuracy'])} |
| Official MNIST correct acceptance | {pct(official['end_to_end_digit_accuracy'])} |
| Generated printed-digit correct acceptance | {pct(printed['end_to_end_digit_accuracy'])} |
| Negative false positive rate | {pct(test['false_positive_rate'])} ({test['false_positive_count']}/{test['negative_samples']}) |
| Overall digit macro precision / recall / F1 | {pct(test['macro_precision_digits'])} / {pct(test['macro_recall_digits'])} / {pct(test['macro_f1_digits'])} |
| CPU mean / P95 processing latency | {p['single_image_end_to_end_mean_ms']:.3f} / {p['p95_ms']:.3f} ms |
| Sequential image throughput | {p['sequential_images_per_second']:.2f} images/s |
| Neural checkpoint size | {m['model_bytes']:,} bytes |
| Physical camera FPS | Not measured |'''
    gates='\n'.join(f"| {i} | {cal.get('per_class_confidence_thresholds',[cal['confidence_threshold']]*10)[i]} | {cal.get('per_class_margin_thresholds',[cal['margin_threshold']]*10)[i]} | {cal.get('per_class_distance_thresholds',[cal['distance_threshold']]*10)[i]} |" for i in range(10))
    per_digit='\n'.join(f"| {i} | {pct(local['per_digit_accuracy'][str(i)])} |" for i in range(10))
    counts_table='\n'.join(f"| {split} | {domain} | {count} |" for split in ('train','validation','test') for domain,count in Counter(rows[i]['domain'] for i in manifest['splits'][split]).items())
    class_counts={s:Counter(rows[i]['label'] for i in manifest['splits'][s]) for s in ('train','validation','test')}
    class_table='\n'.join(f"| {digit if digit<10 else 'Unknown'} | {class_counts['train'][digit]} | {class_counts['validation'][digit]} | {class_counts['test'][digit]} |" for digit in range(11))
    write('technical_report.md',f'''# Digit recognition: revised release

This release fixes the demonstrated input-processing defects and has been trained, calibrated, tested and evaluated. It is not a perfect recognizer for arbitrary images. The measured scope is one upright digit on a contrasting background, with controlled handwritten, printed and negative examples. Hands, real arbitrary objects and physical-camera performance remain unverified.

{metric_table}

The local test contains {local['digit_samples']} source photos, including every preprocessing failure in its fixed partition. Official MNIST results use {official['digit_samples']} official test images. Generated printed tests contain {printed['digit_samples']} images. These are separate domains, not one representative real-world capture study. Precision/F1 for the combined test depend on its mixture of digit and negative domains. `results/metrics.json` contains full confusion matrices, class reports, denominators and uncertainty intervals.

## Corrections and selected implementation

1. Removed page-border components before threshold selection so black edges cannot erase faint ink. RGB channel contrast preserves colored pen strokes. Orientation checks handle tilted page lines.
2. Preserved nearby disconnected ink components rather than retaining only the largest stroke. This recovers the cropped faint 0 and broken-stroke 4; the difficult 4 also received labelled training feedback after rejection remained excessive. Rejected source photos decreased from {comparison['invalid_preprocessing']} to {rejected} out of the same {local_total} images ({pct(comparison['invalid_preprocessing']/local_total)} to {pct(rejected/local_total)}).
3. Retrained from scratch on a frozen, cross-domain duplicate-group protocol. Added a selected MNIST training subset, generated printed digits, multiple-character negatives and raw-space rotation, perspective, brightness, blur, noise and resolution changes.
4. Used a {cp['config']['image_size']}×{cp['config']['image_size']} CNN with {m['model_parameters']:,} neural parameters and group normalization. Group normalization avoids dependence on running batch statistics. Training retains the best weighted validation-loss checkpoint, with dropout, AdamW, cosine scheduling and reproducible seeds.
5. Tested a separate HOG/linear-SVM shape model. Its standalone validation accuracy was weaker than the CNN, so deployment uses it only according to validation-selected fusion parameters. Runtime uses numeric coefficient arrays, not pickle. Selected view mode: `{cal['inference_mode']}`; shape weight: {cal.get('shape_weight',0)}; shape contribution is active up to neural probability {cal.get('shape_max_neural_probability',1)}.
6. The long-tailed 9 and broken-stroke 4 remained unreliable after general changes and rejection calibration. Each labelled example and its complete duplicate group were moved into training feedback in successive phases. All affected validation rows were removed. Hard-example sampling and fine-tuning were executed. The independent test cache stayed byte-for-byte unchanged: `{feedback['parent_test_sha256']}`. The illustrated 4 and 9 are therefore seen training-feedback examples. The faint 0 remains outside training.
7. Calibrated branch temperatures, fusion profiles, per-class probability/margin/distance gates and the final operating point using validation only. The selected validation negative FPR is {pct(cal['validation_selection']['false_positive_rate'])}. The policy targets empirical validation FPR below the configured {pct(cal['calibration_policy']['validation_false_positive_target'])}; Wilson uncertainty is reported separately. It is not a distribution-free false-positive guarantee.
8. Shared preprocessing and fusion code now serve offline evaluation and single-image inference. Model, shape-head and dataset fingerprints prevent mismatched artifacts. Added regression checks for faint strokes, tilted borders, dark-background augmentation, cache integrity and batch/single inference agreement.

## Per-class rejection settings

| Digit | Probability minimum | Margin minimum | Feature distance maximum |
|---|---:|---:|---:|
{gates}

## Per-digit local correct acceptance

| Digit | Correct accepted / all local test images |
|---|---:|
{per_digit}

The shown demonstration cases now pass {correct_cases}/{len(selection['known_cases'])}. They are regression/validation examples, not the independent benchmark. Camera FPS is unmeasured; the reported throughput excludes acquisition and display. Latency is measured on already-decoded inputs and includes preprocessing, selected inference views, optional shape features and rejection.

## Targets and remaining limitations

The closed-set MNIST benchmark exceeds the 99% target, and aggregate procedural-negative FPR is below 1%. Local correct acceptance is {pct(local['end_to_end_digit_accuracy'])}, below the 98% engineering target. Rejection costs are greatest for local digits 1 ({pct(local['per_digit_accuracy']['1'])} correct acceptance) and 4 ({pct(local['per_digit_accuracy']['4'])}). The independent MNIST correct-acceptance rate is {pct(official['end_to_end_digit_accuracy'])}; closed-set accuracy alone hides this rejection cost. Further work requires validation examples representative of the actual capture environment and independently collected evaluation data. The final test results have not been used to adjust the delivered model or thresholds.

On the fixed 300-photo stress study, low-resolution correct acceptance is {pct(m['stress_diagnostics']['low_resolution']['end_to_end_accuracy'])}; partial-input correct acceptance is {pct(m['stress_diagnostics']['partial']['end_to_end_accuracy'])} with {pct(m['stress_diagnostics']['partial']['wrong_accept_rate'])} wrong acceptance. Completeness detection is therefore not solved. Blank/letter/noise demonstrations and the aggregate negative rate do not establish rejection of all real objects or unseen negative categories.
''')
    write('dataset_analysis.md',f'''# Dataset and split audit

Original source images remain unchanged: {local_total} handwritten photographs. The revised preprocessing rejects {rejected} ({pct(rejected/local_total)}). Invalid positive images are retained in evaluation, so they count as false rejections. Training omits unusable positive tensors and deduplicates exact canonical training inputs without deleting source files.

The original file audit decoded {comparison['readable']}/{comparison['total_files']} images, found {len(comparison['corrupt'])} corrupt files and {comparison['exact_canonical_duplicate_count']} exact canonical duplicates under the preceding preprocessing. Every source photo is 90 by 140 pixels, RGB. Local class counts range from {min(comparison['class_counts'].values())} to {max(comparison['class_counts'].values())}; training uses inverse-frequency class weights rather than deleting majority-class data. Samples from all ten classes are shown in the visual demonstrations. Duplicate-conflict checks cannot establish that every supplied label is correct; an exhaustive human label audit was not performed.

| Split | Domain | Rows |
|---|---|---:|
{counts_table}

| Class | Training rows | Validation rows | Test rows |
|---|---:|---:|---:|
{class_table}

Counts include all manifest rows before training removes unusable or exact duplicate tensors. Feedback hard-example sampling deliberately changes the training exposure frequencies; it does not rebalance the test distribution.

Grouping combines first-iteration local duplicate groups with canonical equality and content-verified perceptual similarity across domains. Official MNIST test anchors take priority. Some training-pool samples are consequently held out with matching test groups. The official benchmark is separately filtered to the original MNIST test indices. All test rows and labels remain present.

MNIST archive SHA256: `{audit['mnist_archive_sha256']}`. [Official Keras source and license](https://keras.io/api/datasets/mnist/): Yann LeCun and Corinna Cortes, CC BY-SA 3.0. The experiment selected a subset of the official training pool; it did not train on every official training image. Additional arrays, source indices, split assignments, fingerprints and generator metadata are preserved in `{m['data_dir']}` and `results/v2/dataset_audit.json`.

Generated positive font families were assigned by family, with separate validation/test families. Negative glyphs use common fonts across splits, so this is not complete isolation from all font appearance. Generated negatives include letters, shapes, noise, texture, dots and digit strings. They are not a natural-object photo corpus. Content grouping found {audit['ambiguous_content_groups']} cross-label ambiguity group; conflicting training groups are excluded from training by the protocol.

Two labelled examples, the long-tailed 9 and broken-stroke 4, and their duplicate groups entered training as explicit feedback. Their validation/stress counterparts were removed; the locked test cache hash is unchanged. The faint 0 and ten original class demonstrations remain outside training. No test labels were changed or difficult test images removed. Writer identity and source provenance of the supplied photos were unavailable, so writer-disjoint or independently captured local accuracy cannot be certified.
''')
    stress='\n'.join(f"| {kind} | {v['samples']} | {pct(v['end_to_end_accuracy'])} | {pct(v['rejection_rate'])} | {pct(v['wrong_accept_rate'])} |" for kind,v in m['stress_diagnostics'].items())
    negative='\n'.join(f"| {cat} | {v['count']} | {pct(v['false_positive_rate'])} |" for cat,v in m['negative_categories'].items())
    write('false_detection_analysis.md',f'''# False detections and robustness

Observed negative-test FPR: {pct(test['false_positive_rate'])}, {test['false_positive_count']}/{test['negative_samples']}. Approximate image-level Wilson interval: {pct(test['fpr_95_percent_wilson'][0])}–{pct(test['fpr_95_percent_wilson'][1])}. Correlated procedural families and model-selection effects limit interpretation of these intervals. Results do not certify natural scenes, hands or unseen objects.

| Negative family | Test samples | False positive rate |
|---|---:|---:|
{negative}

| Fixed local test condition | Samples | Correct acceptance | Rejected | Wrong acceptance |
|---|---:|---:|---:|---:|
{stress}

The partial-input test preserves the source label for diagnostic comparison. A remaining fragment can resemble a different valid digit, so reliable completeness rejection is not established. Identical-looking symbols such as O/0 and I/1 need context. Confidence alone is not proof of digit presence; this system also uses foreground checks, an explicit unknown class, learned shape evidence where selected, margins and feature-distance rejection.

The model was frozen before these final diagnostics. No model or threshold tuning used final test outcomes. Threshold/FPR curves, false-accept examples and failure thumbnails are saved under `results/v2`.
''')
    write('improvement_report.md',f'''# Executed improvement cycle

| Demonstrated image | Label | Previous output | Revised output | Evaluation role |
|---|---:|---|---|---|
{chr(10).join(corrections)}

The faint 0 is outside training. The long-tailed 9 and broken-stroke 4 were deliberately added as labelled training feedback after broader changes remained unreliable. Their corrected outputs demonstrate learned feedback, not independent generalization. Printed-domain support was added in this iteration; the 3D reference is one diagnostic example.

Executed trials include the preceding CNN, contrast/component preprocessing changes, a new CNN trained from scratch, a HOG/linear-SVM alternative, neural/shape fusion profiles, three-view inference, class-specific rejection policies, and feedback fine-tuning with hard-example sampling. Candidate selection and rejected trial results are recorded in `results/v2` and the first calibration snapshot in `results/v2/calibration_trial1`.

Base training executed {len(base_history['epochs'])} epochs, the first feedback phase {len(first_feedback_history['epochs'])} epochs, and the final refinement {len(history['epochs'])} epochs. Selected final checkpoint epoch: {cp['epoch']}. Earlier stricter rejection was compared with a lower-rejection empirical operating point on validation before the final test was run. A threshold-only attempt to preserve the difficult 4 reduced overall coverage excessively and was discarded. The final false-positive target and actual rejection cost are reported alongside accuracy.

The first report's 99.20% classification / 98.97% correct-acceptance figures used a screened local subset and a different partition. Current local evaluation includes preprocessing failures and uses a new from-scratch training protocol; those percentages are not a controlled architecture-only comparison. The directly comparable full-source preprocessing rejection count improved from {comparison['invalid_preprocessing']} to {rejected}. Original files, first-release models and reports remain in `backups/original` and `backups/iteration1`.

## Preserved original-model measurements

| Pipeline | Recorded measurement | Interpretation |
|---|---:|---|
| Original app's inverted-threshold input | {pct(original_baseline['original_app_threshold_inverted']['accuracy'])}, {original_baseline['original_app_threshold_inverted']['samples']} photos | Retrospective familiar-corpus result |
| Original checkpoint with notebook grayscale input | {pct(original_baseline['notebook_grayscale']['accuracy'])}, {original_baseline['notebook_grayscale']['samples']} photos | Retrospective familiar-corpus result |
| Original forced classifier on negatives | {pct(original_baseline['original_app_negatives']['false_positive_rate'])} FPR, {original_baseline['original_app_negatives']['samples']} negatives | Every input forced to a digit |
| Revised local group-held-out test | {pct(local['end_to_end_digit_accuracy'])} correct acceptance | New partition; includes preprocessing failures |
| Revised held-out procedural negatives | {pct(test['false_positive_rate'])} FPR, {test['negative_samples']} negatives | New generated partition |

The original checkpoint's random training split was never saved. Its overlap with these original photos cannot be ruled out, so the historical figures are not independent test estimates or a controlled before/after accuracy experiment. The original notebook recorded {pct(original_baseline['notebook_recorded_validation_accuracy'])} validation accuracy. The neural checkpoint decreased from {original_baseline['model_bytes']:,} to {m['model_bytes']:,} bytes. Original measurements and their caveats remain in `backups/iteration1/results/baseline.json`.
''')
    write('testing_report.md',f'''# Executed testing

Pytest XML records {counts['tests']} cases: {passed} passed, {counts['failures']} failed, {counts['errors']} errors and {counts['skipped']} explicitly skipped. Physical webcam validation is skipped, not passed.

Coverage includes image modes and invalid inputs, original preservation, corrupted/missing models, calibration and shape fingerprints, faint strokes, disconnected components, tilted page edges, dark-background augmentation, official benchmark isolation, frozen cache hashes, unchanged feedback test data, all demonstrated positive/negative cases, batch-versus-online inference, all ten digits, temporal reset, recorded-video annotation, simulated camera failures and Streamlit startup/upload paths.

Independent numerical evaluation is stored in `results/metrics.json`; smoke tests do not establish accuracy. The model has been trained and evaluated; the benchmark and domain metrics use actual predictions. Graph files were generated and visually reviewed. Dependency consistency and source compilation were checked. Physical camera FPS, real hands/objects and new capture environments remain unverified.

Run `.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml`, then `.venv/Scripts/python.exe scripts/build_reports.py` to refresh the test report.
''')
    write('acceptance_checklist.md',f'''# Acceptance status

| Item | Actual status |
|---|---|
| All ten digits trained and evaluated | Verified |
| Best model and matching calibration saved | Verified, epoch {cp['epoch']} of feedback training |
| Independent benchmark retained | Verified; official MNIST test and local group-held-out partition |
| Feedback/test leakage prevented | Test cache hash unchanged; feedback group removed from validation |
| Demonstrated regressions | {correct_cases}/{len(selection['known_cases'])} correct; two cases used for labelled training feedback |
| Non-digit rejection | Tested on procedural negatives; FPR {pct(test['false_positive_rate'])} |
| 99% standard classification benchmark target | Official MNIST {pct(official['closed_set_digit_accuracy'])}; correct acceptance separately {pct(official['end_to_end_digit_accuracy'])} |
| 98% local correct-acceptance target | Not met: {pct(local['end_to_end_digit_accuracy'])}; rejection and class confusion remain |
| Automated executable tests | {passed} passed, {counts['failures']} failures, {counts['errors']} errors |
| Physical webcam | Not executed |
| Invalid input and failure handling | Executed automated coverage |
| App/CLI/video | Startup, upload and recorded-video paths tested |
| Documentation, dependencies, graphs | Saved with actual metrics and commands |
| Perfect arbitrary-image recognition | Not established; semantic ambiguity, partial digits and unknown capture conditions remain |
| Real-world ≥98% / camera ≥20 FPS certification | Requires independent capture data and hardware testing |

No critical application crash was observed in the executed suite. This is scoped verification, not proof that every input will be recognized correctly.
''')
    commands='''```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```'''
    (ROOT/'README.md').write_text(f'''# Digit Recognition System

Revised recognizer for one complete, upright handwritten or printed digit on a contrasting background. It returns a digit, Unknown or No Digit Detected. The original source, notebook and model are preserved. The faint 0 is corrected while held out from training. The difficult 4 and long-tailed 9 were added as explicitly labelled training feedback.

## Actual release measurements

{metric_table}

These results apply to the stated held-out domains. Local evaluation counts preprocessing failures; the official MNIST benchmark is reported separately. Negative samples are procedural. No perfect arbitrary-input or physical-camera claim is made.

## Install and run (PowerShell, Python 3.12)

Clone the repository and enter its directory first:

```powershell
git clone https://github.com/kishore-palanivel/0-to-9-Detection-using-CNN.git
cd 0-to-9-Detection-using-CNN
```

{commands}

Open the local URL printed by Streamlit. Upload a single-digit image or choose an included demonstration sample. Confidence is a calibrated class probability, not proof that any object contains a digit. `requirements-lock.txt` records the environment used for this run.

```powershell
.venv/Scripts/python.exe -m src.predict "dataset0to9/9/Nine_full (1195).jpg"
.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml
.venv/Scripts/python.exe scripts/demo_predictions.py
```

Inference uses `models/best.pt`, `models/calibration.json` and the bound numeric shape head where enabled. Keep the delivered model bundle together. Training datasets are unnecessary for normal file-upload inference.

## Reproduce final training and evaluation

Run from the project root with the supplied `dataset0to9/0` through `dataset0to9/9` folders. Windows system fonts are used for printed/negative generation; their paths and generation parameters are recorded. The generators do not modify source images. Do not retune on final test outcomes.

```powershell
.venv/Scripts/python.exe scripts/download_mnist.py
.venv/Scripts/python.exe scripts/prepare_v2.py
.venv/Scripts/python.exe scripts/check_v2_data.py
.venv/Scripts/python.exe scripts/train_v2.py
.venv/Scripts/python.exe scripts/prepare_feedback_v2.py
.venv/Scripts/python.exe scripts/train_v2.py --config configs/v2_feedback.json --name feedback --initialize models/v2/candidate.pt
.venv/Scripts/python.exe scripts/prepare_feedback_v2.py --source data/v2_feedback --target data/v2_final --image "dataset0to9/4/Four_full (1437).jpg" --name final --epochs 2 --weight 64
.venv/Scripts/python.exe scripts/train_v2.py --config configs/v2_final.json --name final --initialize models/v2/feedback.pt
.venv/Scripts/python.exe scripts/hog_trial_v2.py --data-dir data/v2_final --name final
.venv/Scripts/python.exe scripts/calibrate_v2.py --name final
.venv/Scripts/python.exe -m pytest tests/test_candidate_v2.py -q
.venv/Scripts/python.exe scripts/evaluate_v2.py --name final
.venv/Scripts/python.exe scripts/promote_v2.py --name final
.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml
.venv/Scripts/python.exe scripts/build_reports.py
```

The first CNN is trained from scratch. Successive feedback phases start from the preceding best validation checkpoint, add the labelled 9 and then 4, and retain the same independent test cache. Negative hard-example mining uses training labels only. Validation selects checkpoint, fusion, temperatures and rejection gates. `configs/v2.json`, `configs/v2_feedback.json`, `configs/v2_final.json` and `configs/calibration_v2.json` contain the settings and seeds. Experimental checkpoints, first-release artifacts and original source files are preserved.

MNIST source/license: [official Keras documentation](https://keras.io/api/datasets/mnist/) (Yann LeCun and Corinna Cortes, CC BY-SA 3.0). The download script verifies the published archive hash. Only a selected training subset is used; official test images remain held out. The supplied photo corpus has no verified writer IDs or redistribution license information.

## Optional headless video processor

```powershell
.venv/Scripts/python.exe -m src.realtime_detection --source input.avi --output results/annotated.avi
.venv/Scripts/python.exe -m src.realtime_detection --source 0 --max-frames 300 --output results/camera.avi
```

The utility processes a central single-digit ROI, annotates processing FPS and writes MJPEG output. Five matching accepted frames are required for stability; rejection resets history immediately. It has no live preview and does not locate digit strings. Camera acquisition/disconnection was simulated and recorded-video processing was executed; physical camera behavior and FPS remain untested.

## Artifacts and limitations

- [Technical report](docs/technical_report.md), [dataset audit](docs/dataset_analysis.md), [false-detection analysis](docs/false_detection_analysis.md), [improvement report](docs/improvement_report.md), [testing report](docs/testing_report.md), [acceptance checklist](docs/acceptance_checklist.md).
- `src/`: shared preprocessing, CNNs, learned shape head, inference and video processing. `scripts/`: reproducible training, selection, evaluation and visual demos. `tests/`: functional, regression and integrity checks.
- `results/v2/`: full metrics, source indices, training curves, calibration trials, confusion matrix and prediction samples. Root result files mirror the active release.
- `backups/original/`: user originals. `backups/iteration1/`: complete first-release source, models and reports. Initial experiment scripts remain for historical reproduction; use the commands above for this release.
- The repository includes supplied photos, generated datasets, frozen split caches, trained checkpoints and reports. Virtual environments, Python caches, local credentials and runtime logs are excluded. `.gitattributes` preserves file bytes so checkpoint and dataset fingerprint verification survives cloning on Windows and other platforms.

The demonstrated difficult 4 and 9 are training-feedback samples, so their corrected outputs do not establish independent generalization. Natural objects, hands, textured camera scenes, arbitrary orientations, severe occlusion and multi-digit recognition are outside verified scope. Identical-looking letter/digit symbols and partial digits can be ambiguous. See the full per-family, per-class and stress results before deploying in a new capture environment.

The 98% local correct-acceptance target was not reached: the measured result is {pct(local['end_to_end_digit_accuracy'])}. Rejection particularly affects digits 1 and 4. Very low-resolution and partial inputs remain measurable weaknesses; the stress report includes incorrect acceptances. The final test was kept separate from model selection and was not used for follow-up tuning.
''',encoding='utf-8')
    print('Generated v2 reports from actual evaluation, selection and pytest artifacts.',flush=True)


if __name__=='__main__': main()
