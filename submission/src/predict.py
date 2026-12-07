"""Core pipeline: region proposal, classification, and sequence assembly."""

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

# Empirically tuned via evaluate_sequence.py's sweep_params (see report.md).
DEFAULT_CONF_THRESHOLD = 0.9
DEFAULT_NMS_IOU = 0.1
DEFAULT_SIZE_RATIO = 2.5


def load_model(model_name, checkpoint_path, device):
    """Build a model and load a trained checkpoint into it.

    Args:
        model_name: "scratch" or "vgg16".
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt if falsy.
        device: torch device to load the model onto.

    Returns:
        Model in eval mode.
    """
    model = build_model(model_name)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_DIR / f"{model_name}.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def classify_boxes(model, image, boxes, transform, device):
    """Crop each candidate box and classify them in one batched forward pass.

    Args:
        image: BGR image as a numpy array.
        boxes: List of (x, y, w, h) candidate boxes.
        transform: Preprocessing transform to apply to each crop.
        device: torch device to run inference on.

    Returns:
        (preds, confidences) as two lists, one entry per box.
    """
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
    """Order detections into a digit-sequence string.

    Picks left-to-right (by x) or top-to-bottom (by y) ordering based on
    which axis the detection centers spread across more.

    Args:
        detections: List of (box, digit, confidence) tuples.

    Returns:
        Digit string, e.g. "123".
    """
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
    """Drop detections whose box height is an outlier vs. the sequence median.

    Args:
        detections: List of (box, digit, confidence) tuples.
        max_ratio: Max allowed ratio between a box's height and the median
            height; None disables the filter.

    Returns:
        Filtered list of (box, digit, confidence) tuples.
    """
    if max_ratio is None or len(detections) <= 1:
        return detections
    heights = sorted(box[3] for box, _, _ in detections)
    median_h = heights[len(heights) // 2]
    return [d for d in detections if median_h / max_ratio <= d[0][3] <= median_h * max_ratio]


def draw_detections(image, detections, out_path, min_display_size=400):
    """Draw per-digit boxes/labels and the assembled number, then save.

    Upscales images below min_display_size so boxes/text stay legible.

    Args:
        image: BGR image as a numpy array.
        detections: List of (box, digit, confidence) tuples.
        out_path: Path to write the annotated PNG to.
        min_display_size: Minimum output dimension in pixels.
    """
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
    """Read an image and run region proposal (and optional orientation fix).

    Args:
        image_path: Path to the source image.
        proposal_method: "mser" or "sliding_window".
        correct_rotation: If True, detect/undo gross 0/90/180/270 rotation
            before region proposal.
        orientation_checkpoint: Path to the orientation checkpoint; defaults
            to checkpoints/orientation.pt.
        device: torch device; defaults to cuda if available.
        verbose: If True, print status.

    Returns:
        (image, boxes): the (possibly rotation-corrected) image and a list
        of (x, y, w, h) candidate boxes.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = Preprocess(image_path)
    image = preprocessor.read_image()

    if correct_rotation:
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
    """Classify candidate boxes and assemble them into a digit sequence.

    Args:
        image: BGR image as a numpy array.
        boxes: List of (x, y, w, h) candidate boxes from region proposal.
        model: Loaded classifier model (see load_model).
        model_name: "scratch" or "vgg16", selects the input transform.
        conf_threshold: Minimum softmax confidence to keep a detection.
        nms_iou: IoU threshold for class-aware non-max suppression.
        size_ratio: Max height ratio vs. sequence median before a box is
            dropped as a size outlier; None disables the filter.
        device: torch device; defaults to cuda if available.
        verbose: If True, print per-digit detections and the final number.

    Returns:
        List of (box, digit, confidence) tuples for surviving detections.
    """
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
    """Run the full pipeline on a single image: load model, propose, classify.

    Args:
        image_path: Path to the source image.
        model_name: "scratch" or "vgg16".
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt.
        proposal_method: "mser" or "sliding_window".
        conf_threshold: Minimum softmax confidence to keep a detection.
        nms_iou: IoU threshold for class-aware non-max suppression.
        save_vis: Optional path to save an annotated output image.
        correct_rotation: If True, detect/undo gross image rotation first.
        orientation_checkpoint: Path to the orientation checkpoint; defaults
            to checkpoints/orientation.pt.
        verbose: If True, print status and detections.

    Returns:
        List of (box, digit, confidence) tuples for surviving detections.
    """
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
