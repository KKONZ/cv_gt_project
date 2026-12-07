"""End-to-end sequence evaluation: runs the full region-proposal, classify,
suppress, assemble pipeline against labeled images and reports exact-match
accuracy and character error rate (CER)."""

import argparse
import json
from pathlib import Path

import torch

from box_utils import class_aware_non_max_suppression
from models import BACKGROUND_CLASS
from predict import (DEFAULT_CONF_THRESHOLD, DEFAULT_NMS_IOU, assemble_number, build_transform,
                      classify_and_assemble, classify_boxes, draw_detections, filter_by_size_consistency,
                      load_model, propose_regions_for_image)


def remap_label(label):
    """Remap SVHN's label 10 (digit "0") to class 0.

    Args:
        label: Raw SVHN label.

    Returns:
        Remapped int label.
    """
    label = int(label)
    return 0 if label == 10 else label


def ground_truth_sequence(ann):
    """Build the ground-truth digit string from a digitStruct annotation.

    Args:
        ann: Annotation dict with a "label" list.

    Returns:
        String of digits, e.g. "123".
    """
    return "".join(str(remap_label(label)) for label in ann["label"])


def edit_distance(a, b):
    """Compute Levenshtein distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Minimum number of single-character insertions/deletions/
        substitutions to turn a into b.
    """
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
        previous = current
    return previous[-1]


def character_error_rate(ground_truth, predicted):
    """Compute edit distance normalized by ground-truth length.

    Args:
        ground_truth: True digit string.
        predicted: Predicted digit string.

    Returns:
        float CER; 0 for an exact match.
    """
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    return edit_distance(ground_truth, predicted) / len(ground_truth)


def classify_failure(ground_truth, predicted):
    """Bucket a wrong prediction by likely root cause.

    Args:
        ground_truth: True digit string.
        predicted: Predicted digit string.

    Returns:
        One of "correct", "too_short (...)", "too_long (...)",
        "same_length_wrong_digits (...)".
    """
    if predicted == ground_truth:
        return "correct"
    if len(predicted) < len(ground_truth):
        return "too_short (missed digit - MSER/confidence-threshold likely)"
    if len(predicted) > len(ground_truth):
        return "too_long (spurious extra digit - MSER/NMS likely)"
    return "same_length_wrong_digits (misclassification or ordering)"


def _print_report(model_name, proposal_method, results):
    """Print accuracy, mean CER, and a failure-mode breakdown.

    Args:
        model_name: Label for the printed report.
        proposal_method: Label for the printed report.
        results: List of per-image result dicts (see evaluate_sequences).

    Returns:
        float exact-match accuracy.
    """
    correct = sum(r["correct"] for r in results)
    accuracy = correct / len(results) if results else 0.0
    mean_cer = sum(r["cer"] for r in results) / len(results) if results else 0.0
    print(f"Sequence accuracy for {model_name} ({proposal_method}): "
          f"{correct}/{len(results)} = {accuracy:.4f}   mean CER = {mean_cer:.4f}")

    counts = {}
    for r in results:
        counts[r["failure_mode"]] = counts.get(r["failure_mode"], 0) + 1
    print("Failure mode breakdown:")
    for mode, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {mode}: {count} ({100 * count / len(results):.1f}%)")
    return accuracy


def evaluate_sequences(sample_dir, model_name, checkpoint_path=None, proposal_method="mser",
                        conf_threshold=DEFAULT_CONF_THRESHOLD, nms_iou=DEFAULT_NMS_IOU, max_images=None):
    """Evaluate one model's full-pipeline sequence accuracy.

    Args:
        sample_dir: Directory with images/ + digitStruct.json.
        model_name: "scratch" or "vgg16".
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt.
        proposal_method: "mser" or "sliding_window".
        conf_threshold: Minimum softmax confidence to keep a detection.
        nms_iou: IoU threshold for class-aware non-max suppression.
        max_images: If set, evaluate only the first N images.

    Returns:
        (accuracy, results) where results is a list of per-image dicts with
        keys image/ground_truth/predicted/correct/failure_mode/cer.
    """
    sample_dir = Path(sample_dir)
    with open(sample_dir / "digitStruct.json") as f:
        annotations = json.load(f)

    items = list(annotations.items())
    if max_images is not None:
        items = items[:max_images]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_name, checkpoint_path, device)

    results = []
    for name, ann in items:
        image_path = sample_dir / "images" / name
        ground_truth = ground_truth_sequence(ann)
        image, boxes = propose_regions_for_image(str(image_path), proposal_method=proposal_method,
                                                  device=device, verbose=False)
        detections = classify_and_assemble(image, boxes, model, model_name, conf_threshold=conf_threshold,
                                            nms_iou=nms_iou, device=device, verbose=False)
        predicted = assemble_number(detections)
        failure_mode = classify_failure(ground_truth, predicted)
        results.append({"image": name, "ground_truth": ground_truth, "predicted": predicted,
                         "correct": predicted == ground_truth, "failure_mode": failure_mode,
                         "cer": character_error_rate(ground_truth, predicted)})

    accuracy = _print_report(model_name, proposal_method, results)
    return accuracy, results


def evaluate_sequences_multi(sample_dir, model_names, checkpoint_paths=None, proposal_method="mser",
                              conf_threshold=DEFAULT_CONF_THRESHOLD, nms_iou=DEFAULT_NMS_IOU, max_images=None):
    """Evaluate multiple models' sequence accuracy on the same images,
    sharing one region-proposal pass per image across all models.

    Args:
        sample_dir: Directory with images/ + digitStruct.json.
        model_names: List of model names to evaluate.
        checkpoint_paths: Optional {model_name: path} override dict.
        proposal_method: "mser" or "sliding_window".
        conf_threshold: Minimum softmax confidence to keep a detection.
        nms_iou: IoU threshold for class-aware non-max suppression.
        max_images: If set, evaluate only the first N images.

    Returns:
        {model_name: (accuracy, results)}, see evaluate_sequences.
    """
    sample_dir = Path(sample_dir)
    checkpoint_paths = checkpoint_paths or {}
    with open(sample_dir / "digitStruct.json") as f:
        annotations = json.load(f)

    items = list(annotations.items())
    if max_images is not None:
        items = items[:max_images]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {name: load_model(name, checkpoint_paths.get(name), device) for name in model_names}
    results = {name: [] for name in model_names}

    for name, ann in items:
        image_path = sample_dir / "images" / name
        ground_truth = ground_truth_sequence(ann)
        image, boxes = propose_regions_for_image(str(image_path), proposal_method=proposal_method,
                                                  device=device, verbose=False)
        for model_name in model_names:
            detections = classify_and_assemble(image, boxes, models[model_name], model_name,
                                                conf_threshold=conf_threshold, nms_iou=nms_iou,
                                                device=device, verbose=False)
            predicted = assemble_number(detections)
            failure_mode = classify_failure(ground_truth, predicted)
            results[model_name].append({"image": name, "ground_truth": ground_truth, "predicted": predicted,
                                         "correct": predicted == ground_truth, "failure_mode": failure_mode,
                                         "cer": character_error_rate(ground_truth, predicted)})

    summary = {}
    for model_name in model_names:
        accuracy = _print_report(model_name, proposal_method, results[model_name])
        summary[model_name] = (accuracy, results[model_name])
    return summary


def sweep_params(sample_dir, model_name, conf_thresholds, nms_ious, size_ratios=(None,),
                  checkpoint_path=None, proposal_method="mser", max_images=None):
    """Grid-search conf_threshold/nms_iou/size_ratio against cached predictions.

    Classifies each image's candidate regions once, then re-filters at every
    parameter combination, so the expensive region-proposal and
    classification steps aren't repeated per combination.

    Args:
        sample_dir: Directory with images/ + digitStruct.json.
        model_name: "scratch" or "vgg16".
        conf_thresholds: Iterable of confidence thresholds to try.
        nms_ious: Iterable of NMS IoU thresholds to try.
        size_ratios: Iterable of size-consistency ratios to try (None disables
            the filter).
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt.
        proposal_method: "mser" or "sliding_window".
        max_images: If set, evaluate only the first N images.

    Returns:
        (accuracy, conf_threshold, nms_iou, size_ratio, mean_cer) for the
        best combination found (highest accuracy, CER breaks ties).
    """
    sample_dir = Path(sample_dir)
    with open(sample_dir / "digitStruct.json") as f:
        annotations = json.load(f)
    items = list(annotations.items())
    if max_images is not None:
        items = items[:max_images]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_name, checkpoint_path, device)
    transform = build_transform(model_name, train=False)

    cached = []
    for name, ann in items:
        image_path = sample_dir / "images" / name
        ground_truth = ground_truth_sequence(ann)
        image, boxes = propose_regions_for_image(str(image_path), proposal_method=proposal_method,
                                                  device=device, verbose=False)
        if not boxes:
            cached.append((ground_truth, [], [], []))
            continue
        preds, confidences = classify_boxes(model, image, boxes, transform, device)
        cached.append((ground_truth, boxes, preds, confidences))

    best = None
    for conf_threshold in conf_thresholds:
        for nms_iou in nms_ious:
            for size_ratio in size_ratios:
                correct = 0
                total_cer = 0.0
                counts = {}
                for ground_truth, boxes, preds, confidences in cached:
                    detections = [(box, pred, conf) for box, pred, conf in zip(boxes, preds, confidences)
                                  if pred != BACKGROUND_CLASS and conf >= conf_threshold]
                    if detections:
                        keep = class_aware_non_max_suppression(
                            [d[0] for d in detections], [d[2] for d in detections],
                            [d[1] for d in detections], iou_threshold=nms_iou)
                        detections = [detections[i] for i in keep]
                        detections = filter_by_size_consistency(detections, max_ratio=size_ratio)
                    predicted = assemble_number(detections)
                    correct += predicted == ground_truth
                    total_cer += character_error_rate(ground_truth, predicted)
                    mode = classify_failure(ground_truth, predicted)
                    counts[mode] = counts.get(mode, 0) + 1

                accuracy = correct / len(cached) if cached else 0.0
                mean_cer = total_cer / len(cached) if cached else 0.0
                breakdown = "  ".join(f"{k.split(' ')[0]}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
                print(f"conf_threshold={conf_threshold:.2f}  nms_iou={nms_iou:.2f}  size_ratio={size_ratio}: "
                      f"accuracy={accuracy:.4f} ({correct}/{len(cached)})  mean_cer={mean_cer:.4f}   {breakdown}")
                if best is None or accuracy > best[0] or (accuracy == best[0] and mean_cer < best[4]):
                    best = (accuracy, conf_threshold, nms_iou, size_ratio, mean_cer)

    print(f"\nBest: accuracy={best[0]:.4f} (mean_cer={best[4]:.4f}) at "
          f"conf_threshold={best[1]}, nms_iou={best[2]}, size_ratio={best[3]}")
    return best


def save_example_visualizations(sample_dir, model_name, image_names, checkpoint_path=None,
                                 proposal_method="mser", conf_threshold=DEFAULT_CONF_THRESHOLD, nms_iou=DEFAULT_NMS_IOU,
                                 out_dir="demo_predictions"):
    """Run the pipeline on specific images and save annotated visualizations.

    Args:
        sample_dir: Directory with an images/ subfolder.
        model_name: "scratch" or "vgg16".
        image_names: List of image filenames under sample_dir/images.
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt.
        proposal_method: "mser" or "sliding_window".
        conf_threshold: Minimum softmax confidence to keep a detection.
        nms_iou: IoU threshold for class-aware non-max suppression.
        out_dir: Directory to write annotated images to.

    Returns:
        List of written output paths.
    """
    sample_dir = Path(sample_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_name, checkpoint_path, device)

    saved_paths = []
    for name in image_names:
        image_path = sample_dir / "images" / name
        image, boxes = propose_regions_for_image(str(image_path), proposal_method=proposal_method,
                                                  device=device, verbose=False)
        detections = classify_and_assemble(image, boxes, model, model_name, conf_threshold=conf_threshold,
                                            nms_iou=nms_iou, device=device, verbose=False)
        out_path = out_dir / f"{model_name}_{name}"
        draw_detections(image, detections, out_path)
        saved_paths.append(out_path)

    print(f"Saved {len(saved_paths)} annotated images to {out_dir}")
    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    parser.add_argument("--sample-dir", default=base / "data" / "sample_test",
                         help="Directory with images/ + digitStruct.json (see data_prep/make_sample_data.py)")
    parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    parser.add_argument("--proposal-method", choices=["mser", "sliding_window"], default="mser")
    parser.add_argument("--conf-threshold", type=float, default=DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--nms-iou", type=float, default=DEFAULT_NMS_IOU)
    parser.add_argument("--max-images", type=int, default=None,
                         help="Evaluate only the first N images - full region proposal "
                              "runs per image, so this is slow at full test-set scale")
    args = parser.parse_args()
    evaluate_sequences(args.sample_dir, args.model, checkpoint_path=args.checkpoint,
                        proposal_method=args.proposal_method, conf_threshold=args.conf_threshold,
                        nms_iou=args.nms_iou, max_images=args.max_images)
