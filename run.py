"""Grading entry point. Run with no arguments:

    python run.py

Writes 5 annotated prediction images to graded_images/1.png .. graded_images/5.png,
each showing the detected digit boxes and the final assembled number overlaid on
the source image. Uses the VGG16 classifier - the better-performing of the two
trained models (see reports/*_summary.txt and the sequence-accuracy comparison
in notebooks/train_vgg_colab.ipynb).

This script only wires together existing pipeline code (src/predict.py) - all
paths below are relative to this file's own directory (the submission root),
not hardcoded absolute paths, so it works regardless of where the submission
is unpacked. The full train/predict/evaluate development CLI lives separately
in src/cli.py, since this file's job is specifically to need zero arguments.

Image selection: currently a RANDOM sample of 5 images from data/sample_test
(placeholder - DEMO_IMAGES below should be replaced with specific hand-picked
images once chosen, to deliberately demonstrate scale/orientation/location/
lighting invariance per the assignment's requirement, rather than whatever a
random draw happens to produce).
"""

import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "data_prep"))

import torch  # noqa: E402

from predict import assemble_number, classify_and_assemble, draw_detections, load_model, propose_regions_for_image  # noqa: E402

MODEL_NAME = "vgg16"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "vgg16.pt"
SAMPLE_DIR = BASE_DIR / "data" / "sample_test"
OUT_DIR = BASE_DIR / "graded_images"
N_IMAGES = 5
RANDOM_SEED = 0  # fixed seed so the placeholder selection is at least reproducible

# Placeholder - replace with 5 specific chosen filenames (e.g. "DEMO_IMAGES =
# ['123.png', '456.png', ...]") once picked, to guarantee coverage of scale/
# orientation/location/lighting invariance rather than relying on a random draw.
DEMO_IMAGES = None


def pick_demo_images():
    if DEMO_IMAGES is not None:
        return DEMO_IMAGES
    with open(SAMPLE_DIR / "digitStruct.json") as f:
        annotations = json.load(f)
    names = list(annotations.keys())
    random.Random(RANDOM_SEED).shuffle(names)
    return names[:N_IMAGES]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_NAME, CHECKPOINT_PATH, device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image_names = pick_demo_images()

    for i, name in enumerate(image_names, start=1):
        image_path = SAMPLE_DIR / "images" / name
        image, boxes = propose_regions_for_image(str(image_path), device=device, verbose=False)
        detections = classify_and_assemble(image, boxes, model, MODEL_NAME, device=device, verbose=False)
        out_path = OUT_DIR / f"{i}.png"
        draw_detections(image, detections, out_path)
        print(f"{i}.png <- {name}  predicted: {assemble_number(detections)!r}")

    print(f"Wrote {len(image_names)} annotated images to {OUT_DIR}/")


if __name__ == "__main__":
    main()
