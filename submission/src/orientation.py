"""Standalone classifier that detects and corrects gross 0/90/180/270 degree
image rotation, run upstream of the main digit pipeline."""

import cv2
import torch
import torch.nn as nn
from torchvision import transforms

ANGLES = [0, 90, 180, 270]
INPUT_SIZE = 64
MEAN, STD = [0.5] * 3, [0.5] * 3

# Rotating an upright image BY this angle simulates label == ANGLES.index(angle).
_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
# Undoing a detected rotation of this angle restores upright.
_UNROTATE = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


class OrientationCNN(nn.Module):
    """4-class CNN: which of ANGLES was this image rotated by?"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 16 -> 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, len(ANGLES)),
        )

    def forward(self, x):
        """Classify a batch of images.

        Args:
            x: Image batch, shape (N, 3, 64, 64).

        Returns:
            Logits, shape (N, len(ANGLES)).
        """
        return self.classifier(self.features(x))


def to_square(image):
    """Pad an image to square (no cropping), then resize to INPUT_SIZE.

    Args:
        image: BGR image as a numpy array.

    Returns:
        Square BGR image, INPUT_SIZE x INPUT_SIZE.
    """
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(square, (INPUT_SIZE, INPUT_SIZE))


def rotate_by(image, angle):
    """Rotate an image by a multiple of 90 degrees.

    Args:
        image: BGR image as a numpy array.
        angle: One of ANGLES.

    Returns:
        Rotated BGR image.
    """
    return image if angle == 0 else cv2.rotate(image, _ROTATE[angle])


def build_transform(train=False):
    """Build the preprocessing transform for orientation crops.

    Args:
        train: If True, include lighting augmentation (no rotation
            augmentation, since rotation is the label).

    Returns:
        A torchvision transforms.Compose.
    """
    ops = [transforms.ToPILImage(), transforms.Resize((INPUT_SIZE, INPUT_SIZE))]
    if train:
        ops.append(transforms.ColorJitter(brightness=0.3, contrast=0.3))
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def load_orientation_model(device, checkpoint_path):
    """Load a trained OrientationCNN checkpoint.

    Args:
        device: torch device to load the model onto.
        checkpoint_path: Path to a saved state_dict.

    Returns:
        OrientationCNN in eval mode.
    """
    model = OrientationCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def correct_orientation(image, model, device):
    """Detect an image's gross rotation and undo it.

    Args:
        image: BGR image as a numpy array.
        model: Loaded OrientationCNN.
        device: torch device to run inference on.

    Returns:
        (image, angle) where image is upright and angle is the detected
        rotation in ANGLES.
    """
    square = to_square(image)
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    tensor = build_transform()(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor).argmax(dim=1).item()
    angle = ANGLES[pred]
    if angle == 0:
        return image, angle
    return cv2.rotate(image, _UNROTATE[angle]), angle
