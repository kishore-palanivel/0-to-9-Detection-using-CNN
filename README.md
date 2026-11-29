# Digit Recognition System

Revised recognizer for one complete, upright handwritten or printed digit on a contrasting background. It returns a digit, Unknown or No Digit Detected. The original source, notebook and model are preserved. The faint 0 is corrected while held out from training. The difficult 4 and long-tailed 9 were added as explicitly labelled training feedback.

## Actual release measurements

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

These results apply to the stated held-out domains. Local evaluation counts preprocessing failures; the official MNIST benchmark is reported separately. Negative samples are procedural. No perfect arbitrary-input or physical-camera claim is made.

## Install and run (PowerShell, Python 3.12)

Clone the repository and enter its directory first:

```powershell
git clone https://github.com/kishore-palanivel/0-to-9-Detection-using-CNN.git
cd 0-to-9-Detection-using-CNN
```

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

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

The 98% local correct-acceptance target was not reached: the measured result is 97.41%. Rejection particularly affects digits 1 and 4. Very low-resolution and partial inputs remain measurable weaknesses; the stress report includes incorrect acceptances. The final test was kept separate from model selection and was not used for follow-up tuning.
