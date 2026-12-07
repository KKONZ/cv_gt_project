"""Shared inference/reporting helpers used by evaluate.py and train.py."""

import torch
from sklearn.metrics import confusion_matrix

from models import BACKGROUND_CLASS

CLASS_NAMES = [str(i) for i in range(BACKGROUND_CLASS)] + ["not-a-digit"]


def run_inference(model, loader, device):
    """Run a model over a data loader and collect predictions.

    Args:
        model: Trained classifier in eval mode (set here).
        loader: DataLoader yielding (images, labels) batches.
        device: torch device to run inference on.

    Returns:
        (labels, preds) as two flat Python lists.
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return all_labels, all_preds


def format_confusion_matrix(labels, preds):
    """Format a confusion matrix as an aligned text table.

    Args:
        labels: List of true class ids.
        preds: List of predicted class ids.

    Returns:
        Multi-line string, rows=true, cols=predicted.
    """
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES))))
    lines = ["Confusion matrix (rows=true, cols=predicted):"]
    lines.append("        " + " ".join(f"{name:>5}" for name in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, cm):
        lines.append(f"{name:>7} " + " ".join(f"{v:>5d}" for v in row))
    return "\n".join(lines)
