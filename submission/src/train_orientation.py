"""Train the standalone orientation-detection classifier (orientation.py).

Run standalone, independent of cli.py train. See
data_prep/make_orientation_dataset.py for the dataset this expects.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_prep"))
from datasets import DigitCropDataset  # noqa: E402

from orientation import OrientationCNN, build_transform
from train import CHECKPOINT_DIR, run_training

CHECKPOINT_NAME = "orientation.pt"


def train_orientation(data_dir, epochs=10, batch_size=32, lr=1e-3, num_workers=4,
                       validations_per_epoch=5, patience=10):
    """Train the orientation classifier and save its checkpoint.

    Args:
        data_dir: Directory with train/ and test/ subfolders (see
            make_orientation_dataset.py).
        epochs: Maximum number of epochs.
        batch_size: Training/validation batch size.
        lr: Learning rate for Adam.
        num_workers: DataLoader worker count.
        validations_per_epoch: How many validation checks to run per epoch.
        patience: Stop early after this many validation checks with no
            improvement.
    """
    data_dir = Path(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_ds = DigitCropDataset(data_dir / "train", transform=build_transform(train=True))
    val_ds = DigitCropDataset(data_dir / "test", transform=build_transform(train=False))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)

    print(f"Training orientation classifier on {device}: {len(train_ds)} train / {len(val_ds)} val crops")

    model = OrientationCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / CHECKPOINT_NAME

    run_training(model, train_loader, val_loader, optimizer, criterion, device, epochs,
                 checkpoint_path, validations_per_epoch=validations_per_epoch, patience=patience)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent.parent
    parser.add_argument("--data-dir", default=base / "data" / "orientation")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--validations-per-epoch", type=int, default=5)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    train_orientation(args.data_dir, epochs=args.epochs, batch_size=args.batch_size,
                       lr=args.lr, num_workers=args.num_workers,
                       validations_per_epoch=args.validations_per_epoch, patience=args.patience)
