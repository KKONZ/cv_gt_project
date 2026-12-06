from pathlib import Path

import cv2
import torch
import torch.nn.functional as F

from box_utils import non_max_suppression
from models import BACKGROUND_CLASS, build_model
from orientation import correct_orientation, load_orientation_model
from preprocess import Preprocess
from train import CHECKPOINT_DIR, build_transform

BATCH_SIZE = 256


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
    """Read the final per-digit detections off left-to-right by box x-position
    to reconstruct the full number sequence (e.g. three separate "1", "2", "3"
    detections -> "123"). This is the payoff of localizing each digit
    independently via MSER/sliding-window: a geometric ordering step, not a
    learned joint detection+classification stage."""
    ordered = sorted(detections, key=lambda d: d[0][0])
    return "".join(str(digit) for _, digit, _ in ordered)


def draw_detections(image, detections, out_path):
    vis = image.copy()
    for (x, y, w, h), digit, conf in detections:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, f"{digit} ({conf:.2f})", (x, max(0, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(out_path), vis)


def predict(image_path, model_name, checkpoint_path=None, proposal_method="mser",
            conf_threshold=0.5, nms_iou=0.3, save_vis=None, correct_rotation=False,
            orientation_checkpoint=None, verbose=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_name, checkpoint_path, device)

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
        keep = non_max_suppression([d[0] for d in detections], [d[2] for d in detections], iou_threshold=nms_iou)
        detections = [detections[i] for i in keep]

    if verbose:
        print(f"{len(detections)} digit(s) detected:")
        for box, digit, conf in detections:
            print(f"  box={box} digit={digit} confidence={conf:.2f}")
        print(f"Predicted number: {assemble_number(detections)!r}")

    if save_vis:
        draw_detections(image, detections, save_vis)
        if verbose:
            print(f"Annotated image saved to {save_vis}")

    return detections
