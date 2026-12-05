import json
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset


class DigitCropDataset(Dataset):
    """Reads the crop-level classification dataset built by
    make_classification_dataset.py (images/ + labels.json)."""

    def __init__(self, root_dir, transform=None, max_items=None, seed=0):
        self.root_dir = Path(root_dir)
        with open(self.root_dir / "labels.json") as f:
            labels = json.load(f)
        self.items = list(labels.items())
        if max_items is not None and max_items < len(self.items):
            self.items = random.Random(seed).sample(self.items, max_items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name, label = self.items[idx]
        image = cv2.imread(str(self.root_dir / "images" / name))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class AddGaussianNoise:
    """Training-time augmentation: randomly inject Gaussian noise onto a
    normalized tensor, so the classifier itself learns to be robust to the
    sensor noise the preprocessing stage doesn't fully remove."""

    def __init__(self, std=0.05, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if random.random() < self.p:
            tensor = tensor + torch.randn_like(tensor) * self.std
        return tensor
