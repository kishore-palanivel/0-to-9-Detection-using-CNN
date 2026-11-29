# Executed testing

Pytest XML records 79 cases: 78 passed, 0 failed, 0 errors and 1 explicitly skipped. Physical webcam validation is skipped, not passed.

Coverage includes image modes and invalid inputs, original preservation, corrupted/missing models, calibration and shape fingerprints, faint strokes, disconnected components, tilted page edges, dark-background augmentation, official benchmark isolation, frozen cache hashes, unchanged feedback test data, all demonstrated positive/negative cases, batch-versus-online inference, all ten digits, temporal reset, recorded-video annotation, simulated camera failures and Streamlit startup/upload paths.

Independent numerical evaluation is stored in `results/metrics.json`; smoke tests do not establish accuracy. The model has been trained and evaluated; the benchmark and domain metrics use actual predictions. Graph files were generated and visually reviewed. Dependency consistency and source compilation were checked. Physical camera FPS, real hands/objects and new capture environments remain unverified.

Run `.venv/Scripts/python.exe -m pytest -q --junitxml=results/tests.xml`, then `.venv/Scripts/python.exe scripts/build_reports.py` to refresh the test report.
