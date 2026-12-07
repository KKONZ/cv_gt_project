"""The two digit classifiers: a from-scratch CNN and a fine-tuned VGG16."""

import torch.nn as nn
import torchvision.models as tv_models

NUM_CLASSES = 11  # digits 0-9 + "not a digit"
BACKGROUND_CLASS = NUM_CLASSES - 1

INPUT_SIZE = {
    "scratch": 32,
    "vgg16": 64,
}


class ScratchCNN(nn.Module):
    """From-scratch CNN: three conv-relu-maxpool blocks plus an FC head."""

    def __init__(self, num_classes=NUM_CLASSES):
        """Build the network.

        Args:
            num_classes: Number of output classes.
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 16 -> 8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        """Classify a batch of images.

        Args:
            x: Image batch, shape (N, 3, 32, 32).

        Returns:
            Logits, shape (N, num_classes).
        """
        return self.classifier(self.features(x))


class VGG16Classifier(nn.Module):
    """ImageNet-pretrained VGG16 backbone, fine-tuned end-to-end, with a
    smaller head sized for 64x64 input instead of VGG16's native 224x224."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        """Build the network.

        Args:
            num_classes: Number of output classes.
            pretrained: If True, load ImageNet-pretrained backbone weights.
        """
        super().__init__()
        base_model = tv_models.vgg16(pretrained=pretrained)
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        """Classify a batch of images.

        Args:
            x: Image batch, shape (N, 3, 64, 64).

        Returns:
            Logits, shape (N, num_classes).
        """
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


def build_model(name):
    """Construct a classifier by name.

    Args:
        name: "scratch" or "vgg16".

    Returns:
        An un-trained nn.Module instance.
    """
    if name == "scratch":
        return ScratchCNN()
    elif name == "vgg16":
        return VGG16Classifier()
    raise ValueError(f"Unknown model: {name}")
