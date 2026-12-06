"""Shared inference/reporting helpers used by both evaluate.py (standalone
CLI) and train.py (automatic post-training test evaluation). Split out so
train.py can reuse this logic without circularly importing evaluate.py
(which itself imports from train.py)."""

import torch
from sklearn.metrics import confusion_matrix

from models import BACKGROUND_CLASS

CLASS_NAMES = [str(i) for i in range(BACKGROUND_CLASS)] + ["not-a-digit"]


def run_inference(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return all_labels, all_preds


def format_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES))))
    lines = ["Confusion matrix (rows=true, cols=predicted):"]
    lines.append("        " + " ".join(f"{name:>5}" for name in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, cm):
        lines.append(f"{name:>7} " + " ".join(f"{v:>5d}" for v in row))
    return "\n".join(lines)
