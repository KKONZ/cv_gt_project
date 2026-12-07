"""Grading entry point. Run with no arguments:

    python run.py

Writes 5 annotated prediction images to graded_images/1.png .. graded_images/5.png,
each showing the detected digit boxes and the final assembled number overlaid on
the source image. Uses the VGG16 classifier - the better-performing of the two
trained models (see reports/*_summary.txt and the sequence-accuracy comparison
in notebooks/train_vgg_colab.ipynb).

Source images live in demo_images/ (committed to the repo, unlike data/ which
is gitignored) - 5 real-world house-number/signage photos (not from SVHN),
chosen to demonstrate:
  1. Scale invariance      - 2.png's "110" occupies a small fraction of a
                              wide building shot, vs. 1.png/3.png/4.png where
                              the digits fill most of a tight close-up crop.
  2. Location invariance   - 2.png's digits sit lower-center within a much
                              larger scene (not pre-centered on the number),
                              unlike the tightly-framed crops in the rest of
                              the set.
  3. Lighting invariance   - 1.png (bright even daylight), 3.png (partial
                              hard shadow across the plaque), 4.png (bright
                              glare/highlight on a glossy sign), 5.png (dim,
                              low-contrast wood-grain background).
  4. Orientation            - all 5 source photos happen to be upright; the
                              standalone orientation-correction step
                              (src/orientation.py, --correct-orientation in
                              predict.py/cli.py) exists and was validated
                              separately, but isn't exercised by this demo
                              since no available source photo had a
                              naturally rotated sequence. Noted as a gap
                              rather than silently omitted.

All 5 images predict correctly at the same global (conf_threshold, nms_iou,
size_ratio) operating point - the one tuned in src/predict.py's
DEFAULT_CONF_THRESHOLD/DEFAULT_NMS_IOU/DEFAULT_SIZE_RATIO via
src/evaluate_sequence.py's sweep_params - so no per-image overrides are
needed here.

This script only wires together existing pipeline code (src/predict.py) - all
paths below are relative to this file's own directory (the submission root),
not hardcoded absolute paths, so it works regardless of where the submission
is unpacked. The full train/predict/evaluate development CLI lives separately
in src/cli.py, since this file's job is specifically to need zero arguments.
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "data_prep"))

import torch  # noqa: E402

from predict import assemble_number, classify_and_assemble, draw_detections, load_model, propose_regions_for_image  # noqa: E402

MODEL_NAME = "vgg16"
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "vgg16.pt"
DEMO_DIR = BASE_DIR / "demo_images"
OUT_DIR = BASE_DIR / "graded_images"

# (filename, conf_threshold, nms_iou, size_ratio) - all 5 use the global
# defaults from predict.py; see the module docstring above.
DEMO_IMAGES = [
    ("1.png", 0.9, 0.1, 2.5),
    ("2.png", 0.9, 0.1, 2.5),
    ("3.png", 0.9, 0.1, 2.5),
    ("4.png", 0.9, 0.1, 2.5),
    ("5.png", 0.9, 0.1, 2.5),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_NAME, CHECKPOINT_PATH, device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, (name, conf_threshold, nms_iou, size_ratio) in enumerate(DEMO_IMAGES, start=1):
        image_path = DEMO_DIR / name
        image, boxes = propose_regions_for_image(str(image_path), device=device, verbose=False)
        detections = classify_and_assemble(image, boxes, model, MODEL_NAME, conf_threshold=conf_threshold,
                                            nms_iou=nms_iou, size_ratio=size_ratio, device=device, verbose=False)
        out_path = OUT_DIR / f"{i}.png"
        draw_detections(image, detections, out_path)
        print(f"{i}.png <- {name}  predicted: {assemble_number(detections)!r}")

    print(f"Wrote {len(DEMO_IMAGES)} annotated images to {OUT_DIR}/")


if __name__ == "__main__":
    main()
