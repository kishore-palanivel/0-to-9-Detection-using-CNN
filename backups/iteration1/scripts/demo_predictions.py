"""Rerun the real recognizer and show original inputs beside measured results.

Uses the first held-out example of each digit, without replacing failures.
Also reruns known difficult cases and controlled non-digit examples. No model
weights, calibration thresholds, or benchmark results are changed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import asdict
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.common import ROOT, save_json
from src.predict import Recognizer

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/.matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = ROOT / "results/live_demo"


def run_example(recognizer, path, expected, name, category):
    started = time.perf_counter()
    result = recognizer.predict(path)
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "name": name,
        "image": path.relative_to(ROOT).as_posix(),
        "category": category,
        "expected": expected,
        "result": asdict(result),
        "correct": result.digit == expected,
        "elapsed_ms": elapsed,
    }


def plot_examples(examples, path, title, subtitle, columns=5):
    rows = (len(examples) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.8, rows * 3.6), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.axis("off")
    for ax, record in zip(axes.flat, examples):
        with Image.open(ROOT / record["image"]) as image:
            ax.imshow(image.convert("RGB"))
        prediction = record["result"]
        text = str(prediction["digit"]) if prediction["digit"] is not None else prediction["status"]
        expected = str(record["expected"]) if record["expected"] is not None else "reject"
        color = "#166534" if record["correct"] else "#b91c1c"
        ax.set_title(f'{record["name"]}\nExpected: {expected}\nOutput: {text}', fontsize=10, color=color, pad=10)
        if prediction["reason"] in ("accepted", "rejection_gate"):
            detail = f'Top digit probability: {prediction["confidence"]:.1%}'
        else:
            detail = "Foreground check rejected input"
        ax.text(0.5, -0.045, detail, ha="center", va="top", transform=ax.transAxes, fontsize=9)
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.985)
    fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=10)
    fig.tight_layout(rect=(0, 0.01, 1, 0.91), h_pad=3, w_pad=2)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recognizer = Recognizer()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    digit_examples = []
    for digit in range(10):
        row = next(manifest["rows"][i] for i in manifest["splits"]["test"] if manifest["rows"][i]["label"] == digit)
        digit_examples.append(run_example(recognizer, ROOT / row["path"], digit, f"Digit {digit}", "first_test_example"))

    rng = np.random.default_rng(20261129)
    negative_images = {"Blank paper": Image.new("RGB", (96, 96), "white")}
    alphabet = Image.new("RGB", (96, 96), "white")
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 68) if font_path.exists() else ImageFont.load_default(size=68)
    draw = ImageDraw.Draw(alphabet)
    draw.text((24, 3), "A", font=font, fill="black")
    negative_images["Letter A"] = alphabet
    negative_images["Random noise"] = Image.fromarray(rng.integers(0, 256, (96, 96), dtype=np.uint8))
    triangle = Image.new("RGB", (96, 96), "white")
    ImageDraw.Draw(triangle).line([(48, 12), (12, 80), (84, 80), (48, 12)], fill="black", width=5)
    negative_images["Triangle"] = triangle

    other_examples = []
    for number, (name, image) in enumerate(negative_images.items()):
        path = OUT / f"negative_{number}.png"
        image.save(path)
        other_examples.append(run_example(recognizer, path, None, name, "controlled_negative"))

    # This supplied reference is deliberately labeled outside the supported domain.
    other_examples.append(run_example(recognizer, ROOT / "nine-706889_1280.jpg", None, "3D printed 9 (out of scope)", "out_of_scope_reference"))

    old = np.load(ROOT / "results/test_predictions.npz")
    test_ids = manifest["splits"]["test"]
    for digit in (0, 4, 9):
        positions = np.flatnonzero((old["labels"] == digit) & ((old["predictions"] != digit) | ~old["accepted"]))
        if len(positions):
            row = manifest["rows"][test_ids[int(positions[0])]]
            other_examples.append(run_example(recognizer, ROOT / row["path"], digit, f"Difficult digit {digit}", "previous_failure_rerun"))

    plot_examples(digit_examples, OUT / "digits.png", "Actual model predictions: handwritten digits 0-9", "First held-out image from each class; failures are kept. Green = correct, red = wrong or rejected.")
    plot_examples(other_examples, OUT / "rejections_and_errors.png", "Actual model predictions: rejection checks and difficult images", "Controlled negatives and previously observed failures. Printed digits are outside the supported domain.", columns=4)
    summary = {
        "model_sha256": hashlib.sha256((ROOT / "models/best.pt").read_bytes()).hexdigest(),
        "selection": "First test sample per digit; four controlled negatives; supplied printed reference; first known failure for digits 0, 4, 9. No replacement based on new results.",
        "digit_correct": sum(r["correct"] for r in digit_examples),
        "digit_total": len(digit_examples),
        "controlled_negatives_rejected": sum(r["correct"] for r in other_examples if r["category"] == "controlled_negative"),
        "controlled_negative_total": len(negative_images),
        "examples": digit_examples + other_examples,
        "note": "This is a visual demonstration, not a new benchmark. Probabilities do not prove digit presence. Model and thresholds remain unchanged.",
    }
    save_json(OUT / "predictions.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=2))
    for row in summary["examples"]:
        print(f'{row["name"]}: expected={row["expected"]}, predicted={row["result"]["status"]}, probability={row["result"]["confidence"]:.4f}, correct={row["correct"]}')


if __name__ == "__main__":
    main()
