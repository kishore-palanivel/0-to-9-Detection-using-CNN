# Testing report

Actual pytest XML: `results/tests.xml`. Executed: 53 cases; 52 passed, 0 failed, 0 errors, 1 explicitly skipped. The physical-camera test is skipped and must not be counted as a hardware pass.

Executed coverage includes all ten digit labels, deterministic model inference, image modes/polarity/centering, low-contrast rejection, invalid arrays, corrupted/missing images, multiple foreground regions, original-model preservation, frozen split integrity, missing/corrupt models, calibration/checkpoint binding, non-digit class rejection, no stale temporal predictions, simulated unavailable/disconnected cameras, a generated MJPEG recording through the complete annotation pipeline and Streamlit startup. Digit inference smoke tests verify execution and valid outputs; measured per-class accuracy is in the independent evaluation, not inferred from smoke tests.

The training and evaluation commands were executed against the supplied data in the isolated `.venv`. Dependency consistency was checked with `pip check`; sources were compiled with `compileall`. `requirements-lock.txt` records the installed versions. Performance measurement includes disk image loading, preprocessing and single-image inference over 300 test images after warmup; it excludes application startup and browser rendering.

Not performed: physical webcam acquisition/disconnection, live FPS measurement, real hands/objects, independent writer/camera generalization and exhaustive human relabeling. No hardware-dependent result is reported as passed. These limitations prevent declaring every real-world acceptance item complete.

Rerun: `.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml`, then `.venv/Scripts/python.exe scripts/build_reports.py`. See README for training, calibration and final evaluation commands.
