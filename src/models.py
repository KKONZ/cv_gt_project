import torch.nn as nn
import torchvision.models as tv_models

NUM_CLASSES = 11  # digits 0-9 + "not a digit"
BACKGROUND_CLASS = NUM_CLASSES - 1

INPUT_SIZE = {
    "scratch": 32,
    "vgg16": 224,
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
    """ImageNet-pretrained VGG16, fine-tuned end-to-end (all layers stay
    trainable - this is the "finetuning the convnet" approach from the
    assignment's reference tutorial, not frozen feature-extraction). Only the
    final classifier layer is replaced, since the task has 11 classes instead
    of ImageNet's 1000."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        self.vgg16 = tv_models.vgg16(pretrained=pretrained)
        in_features = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.vgg16(x)



# class VGG16Classifier(nn.Module):
#     """
#     ImageNet-pretrained VGG16 adapted for 11-class digit-region
#     classification. Replaces the original ImageNet classifier with
#     a smaller spatially-aware classification head.
#     """

#     def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
#         super().__init__()

#         # Support both older and newer torchvision APIs.
#         if hasattr(tv_models, "VGG16_Weights"):
#             weights = (
#                 tv_models.VGG16_Weights.DEFAULT
#                 if pretrained else None
#             )
#             base_model = tv_models.vgg16(weights=weights)
#         else:
#             base_model = tv_models.vgg16(pretrained=pretrained)

#         # Retain pretrained convolutional layers.
#         self.features = base_model.features

#         # Preserve spatial information.
#         self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

#         # Smaller classification head.
#         self.classifier = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(512 * 4 * 4, 512),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.5),
#             nn.Linear(512, num_classes)
#         )

#     def forward(self, x):
#         x = self.features(x)
#         x = self.avgpool(x)
#         return self.classifier(x)

#     def freeze_backbone(self):
#         for param in self.features.parameters():
#             param.requires_grad = False

#     def unfreeze_last_block(self):
#         for param in self.features[24:].parameters():
#             param.requires_grad = True

#     def unfreeze_backbone(self):
#         for param in self.features.parameters():
#             param.requires_grad = True


def build_model(name):
    if name == "scratch":
        return ScratchCNN()
    elif name == "vgg16":
        return VGG16Classifier()
    raise ValueError(f"Unknown model: {name}")
