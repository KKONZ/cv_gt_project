"""Evaluate a trained checkpoint on its held-out test split: accuracy,
per-class precision/recall/F1, and a confusion matrix."""

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_prep"))
from datasets import DigitCropDataset  # noqa: E402

from eval_utils import CLASS_NAMES, format_confusion_matrix, run_inference
from models import build_model
from train import CHECKPOINT_DIR, build_transform


def evaluate(data_dir, model_name, checkpoint_path=None, batch_size=64, num_workers=4):
    """Evaluate a checkpoint on the held-out test split and print a report.

    Args:
        data_dir: Directory with a test/ crop subfolder.
        model_name: "scratch" or "vgg16".
        checkpoint_path: Path to a saved state_dict; defaults to
            checkpoints/<model_name>.pt.
        batch_size: Evaluation batch size.
        num_workers: DataLoader worker count.
    """
    data_dir = Path(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_DIR / f"{model_name}.pt"
    model = build_model(model_name)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device).eval()

    test_ds = DigitCropDataset(data_dir / "test", transform=build_transform(model_name, train=False))
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    labels, preds = run_inference(model, loader, device)

    print(f"Evaluated {model_name} ({checkpoint_path}) on {len(labels)} test crops\n")
    print(classification_report(labels, preds, labels=list(range(len(CLASS_NAMES))),
                                 target_names=CLASS_NAMES, digits=4, zero_division=0))
    print(format_confusion_matrix(labels, preds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--model", choices=["scratch", "vgg16"], required=True)
    parser.add_argument("--data-dir", default=base / "data" / "classification")
    parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<model>.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.data_dir, args.model, checkpoint_path=args.checkpoint,
             batch_size=args.batch_size, num_workers=args.num_workers)
