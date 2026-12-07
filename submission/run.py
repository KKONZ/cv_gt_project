"""Grading entry point.

Run with no arguments: python run.py

Writes 5 annotated prediction images to graded_images/1.png .. 5.png, using
the VGG16 classifier on 5 real-world photos in demo_images/ (not SVHN
images). See README.md for details.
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
# defaults from predict.py.
DEMO_IMAGES = [
    ("1.png", 0.9, 0.1, 2.5),
    ("2.png", 0.9, 0.1, 2.5),
    ("3.png", 0.9, 0.1, 2.5),
    ("4.png", 0.9, 0.1, 2.5),
    ("5.png", 0.9, 0.1, 2.5),
]


def main():
    """Run the VGG16 pipeline over DEMO_IMAGES and write annotated outputs."""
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
