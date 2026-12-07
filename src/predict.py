from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from box_utils import class_aware_non_max_suppression
from models import BACKGROUND_CLASS, build_model
from orientation import correct_orientation, load_orientation_model
from preprocess import Preprocess
from train import CHECKPOINT_DIR, build_transform

BATCH_SIZE = 256

# Empirically tuned via src/evaluate_sequence.py's sweep_params (grid search
# over a 300-image sample_test subset, VGG16): the naive defaults (0.5, 0.3,
# disabled) gave 31.7% sequence accuracy. Switching NMS to class-aware (only
# suppress overlapping boxes that predict the SAME digit, see
# box_utils.class_aware_non_max_suppression) plus retuning all three found
# (0.9, 0.1, 2.5) -> 47.0% - a ~15pt improvement with zero retraining.
# nms_iou=0.1 won at every confidence threshold tested (MSER frequently
# proposes multiple nested/partial boxes around one physical digit that a
# looser nms_iou doesn't merge); size_ratio only helps when kept loose -
# tighter values (1.3-1.8) over-filter legitimate digit-size variation and
# scored worse than disabling it entirely.
DEFAULT_CONF_THRESHOLD = 0.9
DEFAULT_NMS_IOU = 0.1
# Digits within one real sequence are printed at a consistent height - see
# filter_by_size_consistency.
DEFAULT_SIZE_RATIO = 2.5


def load_model(model_name, checkpoint_path, device):
    model = build_model(model_name)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_DIR / f"{model_name}.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def classify_boxes(model, image, boxes, transform, device):
    """Crop each candidate box, batch them through the model in one pass (the
    main runtime mitigation for an otherwise expensive per-window forward
    pass), and return (predicted_class, confidence) per box."""
    crops = []
    for x, y, w, h in boxes:
        crop = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        crops.append(transform(crop))
    batch = torch.stack(crops).to(device)

    probs = []
    with torch.no_grad():
        for i in range(0, len(batch), BATCH_SIZE):
            logits = model(batch[i:i + BATCH_SIZE])
            probs.append(F.softmax(logits, dim=1))
    probs = torch.cat(probs)

    confidences, preds = probs.max(dim=1)
    return preds.tolist(), confidences.tolist()


def assemble_number(detections):
    """Read the final per-digit detections in sequence order to reconstruct
    the full number (e.g. three separate "1", "2", "3" detections -> "123").
    This is the payoff of localizing each digit independently via
    MSER/sliding-window: a geometric ordering step, not a learned joint
    detection+classification stage.

    Picks left-to-right (by x) or top-to-bottom (by y) ordering based on
    which axis the detection-box centers actually spread across, so
    vertically-mounted number signage (stacked digits) reads correctly
    instead of being forced through a horizontal-only sort. Doesn't handle
    arbitrary diagonal/rotated sequences - see project notes for that
    still-open, harder generalization (sorting along a fitted line)."""
    if len(detections) <= 1:
        return "".join(str(digit) for _, digit, _ in detections)

    centers = [(x + w / 2, y + h / 2) for (x, y, w, h), _, _ in detections]
    x_spread = max(c[0] for c in centers) - min(c[0] for c in centers)
    y_spread = max(c[1] for c in centers) - min(c[1] for c in centers)

    if y_spread > x_spread:
        ordered = sorted(detections, key=lambda d: d[0][1] + d[0][3] / 2)  # top-to-bottom
    else:
        ordered = sorted(detections, key=lambda d: d[0][0] + d[0][2] / 2)  # left-to-right
    return "".join(str(digit) for _, digit, _ in ordered)


def filter_by_size_consistency(detections, max_ratio=None):
    """Digits within one real house-number sequence are printed at a
    consistent size - if one detected box's HEIGHT is way bigger or smaller
    than the group's median height, it's more likely a false positive
    (background clutter, or an oversized/undersized MSER artifact) than a
    genuine same-sequence digit. Uses height specifically, not width or
    area: width varies a lot between digits even at the same font size (a
    '1' is much narrower than an '8'), but height stays consistent. No-op
    if max_ratio is None (disabled) or there's 0-1 detections (nothing to
    compare against)."""
    if max_ratio is None or len(detections) <= 1:
        return detections
    heights = sorted(box[3] for box, _, _ in detections)
    median_h = heights[len(heights) // 2]
    return [d for d in detections if median_h / max_ratio <= d[0][3] <= median_h * max_ratio]


def draw_detections(image, detections, out_path, min_display_size=400):
    """Draws per-digit boxes/labels plus the final assembled number. Many
    SVHN source images are tiny (some well under 100px) - a fixed font/box
    size overflows a frame that small and renders as an illegible blob, so
    small images are upscaled first (detection boxes scaled to match) to
    guarantee a legible minimum size regardless of source resolution."""
    vis = image.copy()
    h, w = vis.shape[:2]
    scale = max(1.0, min_display_size / min(h, w))
    if scale > 1.0:
        vis = cv2.resize(vis, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)

    font_scale = max(0.4, min(1.0, vis.shape[1] / 500))
    thickness = max(1, round(font_scale * 2))

    for (x, y, bw, bh), digit, conf in detections:
        x, y, bw, bh = (int(round(v * scale)) for v in (x, y, bw, bh))
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), max(1, thickness - 1))
        cv2.putText(vis, f"{digit} ({conf:.2f})", (x, max(0, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.6, (0, 255, 0), thickness)

    number = assemble_number(detections)
    cv2.putText(vis, f"Predicted: {number}", (10, int(30 * font_scale) + 10),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
    cv2.imwrite(str(out_path), vis)


def propose_regions_for_image(image_path, proposal_method="mser", correct_rotation=False,
                               orientation_checkpoint=None, device=None, verbose=True):
    """Read an image and run region proposal once. Region proposal (MSER/
    sliding-window) is purely image-based - it doesn't depend on which
    classifier runs afterward - so code comparing multiple models on the same
    image (evaluate_sequence.py) should call this once per image and reuse
    the result, rather than re-running the expensive single-threaded CPU
    proposal step once per model for identical output."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = Preprocess(image_path)
    image = preprocessor.read_image()

    if correct_rotation:
        # Separate, independent check from the main digit pipeline: detect and
        # undo gross image rotation before region proposal ever runs.
        orientation_path = Path(orientation_checkpoint) if orientation_checkpoint \
            else CHECKPOINT_DIR / "orientation.pt"
        orientation_model = load_orientation_model(device, orientation_path)
        image, detected_angle = correct_orientation(image, orientation_model, device)
        if verbose:
            print(f"Orientation check: detected {detected_angle} degree rotation"
                  + (", corrected" if detected_angle else " (already upright)"))

    boxes = preprocessor.propose_regions(image, method=proposal_method)
    if verbose:
        print(f"{image_path}: {len(boxes)} candidate regions from '{proposal_method}' proposer")
    return image, boxes


def classify_and_assemble(image, boxes, model, model_name, conf_threshold=DEFAULT_CONF_THRESHOLD,
                           nms_iou=DEFAULT_NMS_IOU, size_ratio=DEFAULT_SIZE_RATIO, device=None, verbose=True):
    """Classify already-proposed boxes with an already-loaded model and
    assemble the final digit sequence - the per-model half of predict(),
    split out so propose_regions_for_image's result can be shared across
    multiple models on the same image instead of re-proposing per model.
    Takes an already-loaded `model` (not a checkpoint path) so callers
    evaluating many images (evaluate_sequence.py) load each model once
    rather than reconstructing it (and, for vgg16, rebuilding the full
    pretrained architecture) on every single call - that redundant reload
    was the dominant cost making vgg16 evaluation far slower than scratch's."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not boxes:
        if verbose:
            print("No candidate regions found")
        return []

    transform = build_transform(model_name, train=False)
    preds, confidences = classify_boxes(model, image, boxes, transform, device)

    detections = [
        (box, pred, conf)
        for box, pred, conf in zip(boxes, preds, confidences)
        if pred != BACKGROUND_CLASS and conf >= conf_threshold
    ]

    if detections:
        keep = class_aware_non_max_suppression([d[0] for d in detections], [d[2] for d in detections],
                                                [d[1] for d in detections], iou_threshold=nms_iou)
        detections = [detections[i] for i in keep]
        detections = filter_by_size_consistency(detections, max_ratio=size_ratio)

    if verbose:
        print(f"{len(detections)} digit(s) detected:")
        for box, digit, conf in detections:
            print(f"  box={box} digit={digit} confidence={conf:.2f}")
        print(f"Predicted number: {assemble_number(detections)!r}")

    return detections


def predict(image_path, model_name, checkpoint_path=None, proposal_method="mser",
            conf_threshold=DEFAULT_CONF_THRESHOLD, nms_iou=DEFAULT_NMS_IOU, save_vis=None,
            correct_rotation=False, orientation_checkpoint=None, verbose=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_name, checkpoint_path, device)
    image, boxes = propose_regions_for_image(image_path, proposal_method=proposal_method,
                                              correct_rotation=correct_rotation,
                                              orientation_checkpoint=orientation_checkpoint,
                                              device=device, verbose=verbose)
    detections = classify_and_assemble(image, boxes, model, model_name,
                                        conf_threshold=conf_threshold, nms_iou=nms_iou,
                                        device=device, verbose=verbose)

    if save_vis:
        draw_detections(image, detections, save_vis)
        if verbose:
            print(f"Annotated image saved to {save_vis}")

    return detections
