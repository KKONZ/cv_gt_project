"""Build the crop-level classification dataset from a curated SVHN sample.

Reads data/sample_<split>/{images/,digitStruct.json} (see make_sample_data.py)
and writes data/classification/<split>/{images/,labels.json}: positives cropped
from ground-truth digit boxes (SVHN label 10 remapped to class 0), negatives
auto-mined from region proposals that don't overlap any ground-truth box
(class 10 = "not a digit"). This keeps the classification training set
separate from detection ground truth, matching the required two-stage design.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from box_utils import iou  # noqa: E402
from models import BACKGROUND_CLASS  # noqa: E402
from preprocess import Preprocess  # noqa: E402

STORE_SIZE = 64
PAD_RATIO = 0.15
NEG_PER_POS = 2


def remap_label(label):
    label = int(label)
    return 0 if label == 10 else label


def padded_box(box, pad_ratio, img_w, img_h):
    x, y, w, h = box
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    x -= pad_x
    y -= pad_y
    w += 2 * pad_x
    h += 2 * pad_y
    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    return (x, y, w, h)


def crop_and_resize(image, box):
    x, y, w, h = box
    img_h, img_w = image.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, img_w - x), min(h, img_h - y)
    if w <= 0 or h <= 0:
        return None
    return cv2.resize(image[y:y + h, x:x + w], (STORE_SIZE, STORE_SIZE))


def gt_boxes_from_annotation(ann):
    boxes, labels = [], []
    fields = zip(ann["label"], ann["left"], ann["top"], ann["width"], ann["height"])
    for label, left, top, width, height in fields:
        boxes.append((int(left), int(top), int(width), int(height)))
        labels.append(remap_label(label))
    return boxes, labels


def get_proposals(preprocessor, image, method):
    if method == "both":
        return preprocessor.propose_regions(image, method="mser") + \
            preprocessor.propose_regions(image, method="sliding_window")
    return preprocessor.propose_regions(image, method=method)


def build_split(sample_dir, out_dir, proposal_method, neg_per_pos, seed):
    rng = random.Random(seed)
    sample_dir, out_dir = Path(sample_dir), Path(out_dir)
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    with open(sample_dir / "digitStruct.json") as f:
        annotations = json.load(f)

    preprocessor = Preprocess(None)
    labels = {}
    crop_idx = 0

    for name, ann in annotations.items():
        image = cv2.imread(str(sample_dir / "images" / name))
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        gt_boxes, gt_labels = gt_boxes_from_annotation(ann)

        for box, label in zip(gt_boxes, gt_labels):
            crop = crop_and_resize(image, padded_box(box, PAD_RATIO, img_w, img_h))
            if crop is None:
                continue
            labels[f"{crop_idx}.png"] = label
            cv2.imwrite(str(images_out / f"{crop_idx}.png"), crop)
            crop_idx += 1

        proposals = get_proposals(preprocessor, image, proposal_method)
        negatives = [box for box in proposals if all(iou(box, gt) < 0.1 for gt in gt_boxes)]
        rng.shuffle(negatives)
        n_negatives = min(len(negatives), neg_per_pos * max(1, len(gt_boxes)))

        for box in negatives[:n_negatives]:
            crop = crop_and_resize(image, box)
            if crop is None:
                continue
            labels[f"{crop_idx}.png"] = BACKGROUND_CLASS
            cv2.imwrite(str(images_out / f"{crop_idx}.png"), crop)
            crop_idx += 1

    with open(out_dir / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)

    counts = {}
    for v in labels.values():
        counts[v] = counts.get(v, 0) + 1
    print(f"{out_dir}: {len(labels)} crops, class counts: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--data-dir", default=base / "data")
    parser.add_argument("--proposal-method", choices=["mser", "sliding_window", "both"], default="mser")
    parser.add_argument("--neg-per-pos", type=int, default=NEG_PER_POS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    build_split(data_dir / "sample_train", data_dir / "classification" / "train",
                args.proposal_method, args.neg_per_pos, args.seed)
    build_split(data_dir / "sample_test", data_dir / "classification" / "test",
                args.proposal_method, args.neg_per_pos, args.seed)
