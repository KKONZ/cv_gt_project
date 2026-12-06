import torch.nn as nn
import torchvision.models as tv_models

NUM_CLASSES = 11  # digits 0-9 + "not a digit"
BACKGROUND_CLASS = NUM_CLASSES - 1

INPUT_SIZE = {
    "scratch": 32,
    "vgg16": 64,
}


class ScratchCNN(nn.Module):
    """From-scratch architecture, no pretrained weights. Scaled up a bit from
    the CIFAR10 tutorial conv-relu-pool stack since real-world digit crops
    (varying lighting/noise/background) are a harder problem than CIFAR10."""

    def __init__(self, num_classes=NUM_CLASSES):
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
        return self.classifier(self.features(x))


class VGG16Classifier(nn.Module):
    """ImageNet-pretrained VGG16 conv backbone, fine-tuned end-to-end (all
    layers stay trainable), with a SMALLER custom classifier head instead of
    VGG16's original FC stack - this is what lets INPUT_SIZE["vgg16"] be 64
    instead of the standard 224. The original FC head hard-requires 224x224
    input (its first Linear layer expects a flattened 7x7x512 feature map);
    forcing our crops through that meant a ~3.5x upscale on top of crops that
    are frequently already-blurry upscales of tiny native digit boxes (median
    ~14px - see project notes). AdaptiveAvgPool2d((2,2)) matches the 2x2x512
    feature map VGG16's 5 stride-2 maxpools actually produce from a 64x64
    input (64 / 2^5 = 2), avoiding both the extra upscale and a mismatched
    pretrained FC head."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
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
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


def build_model(name):
    if name == "scratch":
        return ScratchCNN()
    elif name == "vgg16":
        return VGG16Classifier()
    raise ValueError(f"Unknown model: {name}")
