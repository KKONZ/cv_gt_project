"""End-to-end SEQUENCE-level evaluation: run the full region-proposal ->
classify -> NMS -> assemble pipeline (predict.py) against sample_test's
labeled images and report exact-sequence-match accuracy AND character error
rate (CER).

This is a different, complementary metric from evaluate.py's per-crop 11-class
classifier accuracy. Per-crop accuracy measures "is this one 64x64 patch a 7,
or background?" - the right metric for comparing the two classifiers in
isolation (see train.py/evaluate.py). Sequence accuracy measures the
assignment's actual headline task: "does the full pipeline correctly read
the whole number off this image?" (e.g. predicting "123" for a "123 Main
Street" photo) - a stricter, all-or-nothing metric across the full
region-proposal + classification + assembly pipeline together.

Exact-match accuracy alone treats predicting "124" for ground truth "123"
identically to predicting "" or "999" - all equally "wrong," no partial
credit for being close. CER (edit distance / ground-truth length, the same
idea as Word Error Rate in speech recognition) fixes that: it's 0 for a
perfect match, small for a near-miss, and grows smoothly worse the further
off the prediction is - a good complementary metric to exact-match accuracy,
not a replacement for it (the assignment's headline task is still "did it
read the whole number correctly," which exact-match measures directly).
"""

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
    """0 is stored as SVHN label 10 in digitStruct - same remap used when
    building the classification dataset (data_prep/make_classification_dataset.py)."""
    label = int(label)
    return 0 if label == 10 else label


def ground_truth_sequence(ann):
    return "".join(str(remap_label(label)) for label in ann["label"])


def edit_distance(a, b):
    """Levenshtein distance (insert/delete/substitute, cost 1 each) between
    two strings - the basis for character error rate below."""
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
    """Edit distance normalized by ground-truth length - 0 for a perfect
    match, grows smoothly for near-misses instead of exact-match's binary
    right/wrong. Can exceed 1 if predicted is much longer than ground truth
    (e.g. several spurious extra digits)."""
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    return edit_distance(ground_truth, predicted) / len(ground_truth)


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


def _print_report(model_name, proposal_method, results):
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
    """Evaluate ONE model's sequence accuracy. For comparing multiple models
    on the same images, use evaluate_sequences_multi instead - it shares the
    (expensive, model-independent) region-proposal pass across models rather
    than redundantly re-running MSER/sliding-window once per model."""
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
    loading each model once and running region proposal once per image -
    reused across all models, since proposal doesn't depend on which
    classifier runs afterward. This is what the notebook should call instead
    of looping evaluate_sequences() per model, which redundantly re-runs the
    single-threaded CPU proposal step (and previously, model loading) once
    per model for identical/wasted work."""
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
    """Classify each image's candidate regions ONCE, then try every
    (conf_threshold, nms_iou, size_ratio) combination against that same
    cached (box, pred, confidence) data - none of these three parameters
    affect region proposal or classification, so all can be swept together
    without redoing either. Useful when 'too_long' (spurious extra digit)
    dominates the failure-mode breakdown: a stricter confidence threshold, a
    more aggressive (lower) nms_iou, and a tighter size_ratio
    (filter_by_size_consistency) each independently reduce it through
    different signals (confidence, spatial overlap, box-size outliers) -
    sweeping all three finds the actual joint optimum instead of tuning one
    at a time. size_ratios defaults to (None,) (disabled) to keep this a 2D
    sweep unless explicitly asked for the 3rd dimension."""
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
                # Exact-match accuracy is still the primary criterion (it's the
                # assignment's actual headline task), but ties happen (see
                # project notes: two settings both hit 137/300 with very
                # different error profiles) - CER breaks ties toward the
                # setting that's closer on average when it's not exactly right.
                if best is None or accuracy > best[0] or (accuracy == best[0] and mean_cer < best[4]):
                    best = (accuracy, conf_threshold, nms_iou, size_ratio, mean_cer)

    print(f"\nBest: accuracy={best[0]:.4f} (mean_cer={best[4]:.4f}) at "
          f"conf_threshold={best[1]}, nms_iou={best[2]}, size_ratio={best[3]}")
    return best


def save_example_visualizations(sample_dir, model_name, image_names, checkpoint_path=None,
                                 proposal_method="mser", conf_threshold=DEFAULT_CONF_THRESHOLD, nms_iou=DEFAULT_NMS_IOU,
                                 out_dir="demo_predictions"):
    """Re-run the pipeline on a specific handful of images (e.g. the
    correct/incorrect examples printed after evaluate_sequences_multi) and
    save annotated visualizations (boxes + predicted number, via
    predict.py's draw_detections) instead of just the text summary. Cheap to
    re-run on a small example list rather than saving a visualization for
    every evaluated image up front."""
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
