"""Build a dataset for the standalone orientation-detection classifier:
whole-image crops labeled by synthetic 0/90/180/270 rotation.
"""

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from orientation import ANGLES, rotate_by, to_square  # noqa: E402


def build_split(sample_dir, out_dir):
    """Build one orientation-dataset split from a folder of source images.

    Args:
        sample_dir: Directory with an images/ subfolder.
        out_dir: Output directory for images/ + labels.json.
    """
    sample_dir, out_dir = Path(sample_dir), Path(out_dir)
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    labels = {}
    idx = 0
    for image_path in sorted((sample_dir / "images").iterdir()):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        square = to_square(image)
        for label, angle in enumerate(ANGLES):
            rotated = rotate_by(square, angle)
            fname = f"{idx}.png"
            cv2.imwrite(str(images_out / fname), rotated)
            labels[fname] = label
            idx += 1

    with open(out_dir / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)
    print(f"{out_dir}: {len(labels)} crops ({len(labels) // len(ANGLES)} images x {len(ANGLES)} rotations)")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data"
    build_split(base / "sample_train", base / "orientation" / "train")
    build_split(base / "sample_test", base / "orientation" / "test")
