# Handwritten Digit Recognition

An upload application and CPU CNN for one complete handwritten digit (0–9) on plain contrasting paper. The system can return **Unknown** or **No Digit Detected**. It combines foreground checks, an explicit non-digit class, validation temperature scaling, probability/margin gates and an embedding-distance gate. These measures reduce forced predictions; they do not establish general object recognition.

Measured results, limitations and acceptance status are in [the technical report](docs/technical_report.md), [dataset analysis](docs/dataset_analysis.md), [testing report](docs/testing_report.md), and [improvement report](docs/improvement_report.md). Machine-readable measurements are saved in `results/`.

See the [acceptance checklist](docs/acceptance_checklist.md) and [false-detection analysis](docs/false_detection_analysis.md) for unresolved real-world requirements and stress-test failures.

## Install (PowerShell, Python 3.12)

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip check
```

`requirements-lock.txt` records the exact packages installed for this run. For the same Windows/Python environment, install the CPU wheels first, then `pip install -r requirements-lock.txt`. Other OS/Python versions may need their own compatible lock. GPU installation requires appropriate PyTorch wheels; this run uses CPU only.

## Run the application

```powershell
.venv/Scripts/python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a JPG, PNG, BMP or WebP containing one upright handwritten digit. Keep the digit complete, dark on a light background or light on a dark background, with space around it. The displayed class probability is not a probability that an arbitrary object is a digit.

Command-line inference:

```powershell
.venv/Scripts/python.exe -m src.predict "dataset0to9/9/Nine_full (1).jpg"
```

## Reproduce the experiment

Run these from the project root, in order. Data preparation scans the original `dataset0to9/0` through `dataset0to9/9` directories without modifying their contents. It regenerates cached arrays and the manifest. Do not change the manifest, split policy or test data in response to final test results.

```powershell
.venv/Scripts/python.exe scripts/prepare_data.py
.venv/Scripts/python.exe scripts/baseline.py
.venv/Scripts/python.exe -m src.train
.venv/Scripts/python.exe scripts/recalibrate_bn.py
.venv/Scripts/python.exe scripts/select_model.py
.venv/Scripts/python.exe -m src.evaluate
.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml
.venv/Scripts/python.exe scripts/build_reports.py
```

Training parameters and seeds are in `configs/default.json`; `--config` accepts another JSON configuration and `--name` preserves an experiment separately. The checkpoint with the lowest validation loss is saved, with early stopping. Calibration loads training and validation data only. Evaluation never changes model parameters or thresholds. The original checkpoint is measured separately using both original training and original app preprocessing.

The batch-normalization experiment refreshes statistics on unaugmented training images. `select_model.py` calibrates both the original and refreshed candidates on validation data and selects by correct acceptance with a false-positive constraint. Its source checkpoint is preserved as `models/best_before_bn.pt`; actual before/after scores and final selection are in `results/bn_experiment.json` and `results/model_selection.json`. To recalibrate only the already selected checkpoint, use `python -m src.calibrate`. An interrupted data audit can resume with `scripts/prepare_data.py --reuse-positives`, which first verifies every source hash.

Synthetic-negative generation uses the installed Windows fonts listed in `results/dataset_audit.json`; absent fonts fall back to Pillow's default font. Reuse the supplied caches/manifests for exact evaluation reproduction across machines. Duplicate grouping is conservative and heuristic; writer identity and dataset licensing were not supplied.

## Tests

```powershell
.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml
```

Tests cover preprocessing, invalid inputs, split integrity, inference on all classes, model binding, blank rejection, temporal stability, unavailable/disconnected camera simulations, recorded-video processing and Streamlit startup. Recognition quality is measured by the evaluation script; a passing smoke test for a digit does not mean every sample of that digit is recognized correctly. Physical webcam testing is explicitly skipped.

## Optional video/camera processing

The original project supported uploads only. An additional headless utility annotates a central single-digit ROI and writes MJPEG video. It requires five consecutive matching accepted predictions and clears its history immediately on rejection.

```powershell
.venv/Scripts/python.exe -m src.realtime_detection --source input.avi --output results/annotated.avi
.venv/Scripts/python.exe -m src.realtime_detection --source 0 --max-frames 300 --output results/camera.avi
```

The second command needs an available physical camera and is not a hardware performance guarantee. Processing FPS excludes video encoding and camera acquisition; the reports distinguish sequential image throughput from camera FPS. This utility has no live preview window and does not detect multiple digits.

## Layout and preservation

- `backups/original/`: original app, notebook, checkpoint and reference photo, with SHA256 inventory.
- `dataset0to9/`: untouched supplied images, with original labels.
- `data/`: fixed manifest, canonical image caches, grouped procedural negatives.
- `src/`: shared preprocessing, model, train, calibration, evaluation, prediction and optional video pipeline.
- `models/best.pt`: selected improved checkpoint; `models/calibration.json`: bound calibration.
- `tests/`: executable regression and integration tests.
- `results/`: metrics, baseline, training history, XML test output, figures and prediction samples.
- `docs/`: audit, technical, testing and improvement reports.

Dataset originals, backups and the virtual environment are ignored by Git. No repository push is performed. Confirm dataset redistribution rights before publishing images. The preserved notebook is historical; use the modular scripts for reproducible training.

## Scope and known limitations

The independent test partition is held out from the improved model and grouped by canonical equality and perceptual similarity. It is from the same supplied corpus; there is no verified writer-disjoint or independently captured camera dataset. The original model's split was not saved and its evaluation on these images is potentially contaminated by its prior training.

Procedural negatives are useful controlled tests, but are not a representative set of hands, objects, backgrounds or partial digits. Visually identical symbols such as letter O and digit 0 cannot reliably be separated from pixels alone. Printed digits, multi-digit text, severe blur, arbitrary backgrounds, tiny digits and partial visibility are unsupported. See actual rejection/accuracy tradeoffs in the reports; performance targets are not silently treated as passed.
