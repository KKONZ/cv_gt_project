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
    """Standalone 4-class classifier: is this whole number-region image
    rotated 0/90/180/270 degrees? A single digit glyph doesn't carry a
    reliable orientation signal (see box_utils/minAreaRect experiments - round
    digits have no stable principal axis), but a whole sequence's aggregate
    stroke/spacing pattern does. Trained and used completely independently of
    the digit classifiers in models.py, as a dedicated pre-processing check."""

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
        return self.classifier(self.features(x))


def to_square(image):
    """Pad (not crop) to square so no content is lost, then resize - keeps
    the whole scene's layout intact for orientation to be read off correctly."""
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(square, (INPUT_SIZE, INPUT_SIZE))


def rotate_by(image, angle):
    return image if angle == 0 else cv2.rotate(image, _ROTATE[angle])


def build_transform(train=False):
    ops = [transforms.ToPILImage(), transforms.Resize((INPUT_SIZE, INPUT_SIZE))]
    if train:
        # Lighting robustness only - no rotation/shear augmentation here, since
        # rotation IS this model's label and perturbing it would corrupt the
        # training signal.
        ops.append(transforms.ColorJitter(brightness=0.3, contrast=0.3))
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(ops)


def load_orientation_model(device, checkpoint_path):
    model = OrientationCNN()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def correct_orientation(image, model, device):
    """Detect the image's gross rotation and undo it, so the main per-digit
    pipeline always runs on a canonically upright image. Returns (image, angle)."""
    square = to_square(image)
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    tensor = build_transform()(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor).argmax(dim=1).item()
    angle = ANGLES[pred]
    if angle == 0:
        return image, angle
    return cv2.rotate(image, _UNROTATE[angle]), angle
