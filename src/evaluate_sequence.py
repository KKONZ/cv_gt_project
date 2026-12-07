"""End-to-end SEQUENCE-level evaluation: run the full region-proposal ->
classify -> NMS -> assemble pipeline (predict.py) against sample_test's
labeled images and report exact-sequence-match accuracy.

This is a different, complementary metric from evaluate.py's per-crop 11-class
classifier accuracy. Per-crop accuracy measures "is this one 64x64 patch a 7,
or background?" - the right metric for comparing the two classifiers in
isolation (see train.py/evaluate.py). Sequence accuracy measures the
assignment's actual headline task: "does the full pipeline correctly read
the whole number off this image?" (e.g. predicting "123" for a "123 Main
Street" photo) - a stricter, all-or-nothing metric across the full
region-proposal + classification + assembly pipeline together.
"""

import argparse
import json
from pathlib import Path

from predict import assemble_number, predict


def remap_label(label):
    """0 is stored as SVHN label 10 in digitStruct - same remap used when
    building the classification dataset (data_prep/make_classification_dataset.py)."""
    label = int(label)
    return 0 if label == 10 else label


def ground_truth_sequence(ann):
    return "".join(str(remap_label(label)) for label in ann["label"])


def classify_failure(ground_truth, predicted):
    """Buckets a wrong prediction by likely root cause, so we can tell region
    proposal/NMS problems (wrong digit count) apart from classification/
    ordering problems (right count, wrong digits) - very different fixes."""
    if predicted == ground_truth:
        return "correct"
    if len(predicted) < len(ground_truth):
        return "too_short (missed digit - MSER/confidence-threshold likely)"
    if len(predicted) > len(ground_truth):
        return "too_long (spurious extra digit - MSER/NMS likely)"
    return "same_length_wrong_digits (misclassification or ordering)"


def evaluate_sequences(sample_dir, model_name, checkpoint_path=None, proposal_method="mser",
                        conf_threshold=0.5, nms_iou=0.3, max_images=None):
    sample_dir = Path(sample_dir)
    with open(sample_dir / "digitStruct.json") as f:
        annotations = json.load(f)

    items = list(annotations.items())
    if max_images is not None:
        items = items[:max_images]

    results = []
    for name, ann in items:
        image_path = sample_dir / "images" / name
        ground_truth = ground_truth_sequence(ann)
        detections = predict(str(image_path), model_name, checkpoint_path=checkpoint_path,
                              proposal_method=proposal_method, conf_threshold=conf_threshold,
                              nms_iou=nms_iou, verbose=False)
        predicted = assemble_number(detections)
        failure_mode = classify_failure(ground_truth, predicted)
        results.append({"image": name, "ground_truth": ground_truth, "predicted": predicted,
                         "correct": predicted == ground_truth, "failure_mode": failure_mode})

    correct = sum(r["correct"] for r in results)
    accuracy = correct / len(results) if results else 0.0
    print(f"Sequence accuracy for {model_name} ({proposal_method}): "
          f"{correct}/{len(results)} = {accuracy:.4f}")

    counts = {}
    for r in results:
        counts[r["failure_mode"]] = counts.get(r["failure_mode"], 0) + 1
    print("Failure mode breakdown:")
    for mode, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {mode}: {count} ({100 * count / len(results):.1f}%)")

    return accuracy, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    parser.add_argument("--sample-dir", default=base / "data" / "sample_test",
                         help="Directory with images/ + digitStruct.json (see data_prep/make_sample_data.py)")
    parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    parser.add_argument("--proposal-method", choices=["mser", "sliding_window"], default="mser")
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--max-images", type=int, default=None,
                         help="Evaluate only the first N images - full region proposal "
                              "runs per image, so this is slow at full test-set scale")
    args = parser.parse_args()
    evaluate_sequences(args.sample_dir, args.model, checkpoint_path=args.checkpoint,
                        proposal_method=args.proposal_method, conf_threshold=args.conf_threshold,
                        nms_iou=args.nms_iou, max_images=args.max_images)
