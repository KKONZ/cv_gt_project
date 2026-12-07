import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data_prep"))
from datasets import AddGaussianNoise, DigitCropDataset  # noqa: E402

from eval_utils import CLASS_NAMES, format_confusion_matrix, run_inference
from models import INPUT_SIZE, NUM_CLASSES, build_model
from report import plot_training_curve, write_summary

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

LOG_EVERY = 10
MIN_DELTA = 1e-3  # minimum val_acc improvement to reset early-stopping patience


def build_transform(model_name, train):
    size = INPUT_SIZE[model_name]
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if model_name == "vgg16" else ([0.5] * 3, [0.5] * 3)

    ops = [transforms.ToPILImage(), transforms.Resize((size, size))]
    if train:
        # Address lighting/pose/scale variation the preprocessing stage doesn't
        # fully normalize, on top of Preprocess.normalize_lighting/denoise.
        # Gross 0/90/180/270 rotation is handled upstream by the standalone
        # orientation classifier, so here degrees is limited to realistic
        # camera-tilt range - full ±180 made most digits visually ambiguous
        # with each other and collapsed training to the majority class.
        # translate/scale/shear cover the "transformed images" case
        # (off-center crops, varying distance, slight camera tilt);
        # RandomPerspective covers viewpoint distortion from off-angle photos.
        ops += [
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=10),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        ]
    ops.append(transforms.ToTensor())
    if train:
        # Gaussian-noise robustness, learned directly by the classifier.
        ops.append(AddGaussianNoise(std=0.05, p=0.5))
    ops.append(transforms.Normalize(mean, std))
    return transforms.Compose(ops)


def run_val_epoch(model, loader, device, criterion):
    model.eval()
    correct = 0
    total_loss, total_count = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_loss += loss.item() * images.size(0)
            total_count += images.size(0)
    return correct / len(loader.dataset), total_loss / total_count


def run_training(model, train_loader, val_loader, optimizer, criterion, device,
                  epochs, checkpoint_path, validations_per_epoch=5, patience=10,
                  use_cosine_schedule=True):
    """Shared training loop (used by both digit classifiers and the standalone
    orientation classifier): validates `validations_per_epoch` times per epoch
    instead of once, tracks the best checkpoint by validation accuracy, and
    stops early once validation hasn't meaningfully improved (by MIN_DELTA)
    for `patience` consecutive checks. Uses a cosine LR schedule across the
    full epochs*steps_per_epoch budget by default - if early stopping fires
    first, the LR simply won't reach the schedule's trough, a minor
    inefficiency rather than a bug. Returns (best_val_acc, best_step,
    train_history, val_history): best_step is the training step the saved
    checkpoint came from (for marking it on the training-curve plot),
    train_history is a per-STEP list of {step, loss} (dense - every step,
    not just validation checks, so the training-curve plot shows the actual
    noisy per-step signal), and val_history is a per-validation-check list
    of {step, val_loss, val_acc, lr} (sparse - only as often as validation
    actually runs). Callers that don't need these (train_orientation.py) can
    just ignore the extra return values."""
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    validate_every = max(1, steps_per_epoch // validations_per_epoch)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps) \
        if use_cosine_schedule else None

    best_val_acc = 0.0
    best_step = 0
    reference_val_acc = 0.0
    checks_without_improvement = 0
    global_step = 0
    running_loss, running_count = 0.0, 0
    train_history = []
    val_history = []
    start = time.time()

    for epoch in range(epochs):
        print(f"epoch {epoch + 1}/{epochs}", flush=True)
        model.train()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss += loss.item() * images.size(0)
            running_count += images.size(0)
            global_step += 1
            train_history.append({"step": global_step, "loss": loss.item()})

            if global_step % LOG_EVERY == 0:
                elapsed = time.time() - start
                eta = (elapsed / global_step) * (total_steps - global_step)
                print(f"  step {global_step}/{total_steps}  loss={loss.item():.4f}  "
                      f"elapsed={elapsed:.1f}s  eta={eta:.1f}s", flush=True)

            if global_step % validate_every == 0:
                val_acc, val_loss = run_val_epoch(model, val_loader, device, criterion)
                model.train()
                train_loss = running_loss / running_count
                running_loss, running_count = 0.0, 0
                lr = optimizer.param_groups[0]["lr"]
                print(f"  [val check] step {global_step}/{total_steps}  train_loss={train_loss:.4f}  "
                      f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  lr={lr:.2e}", flush=True)
                val_history.append({"step": global_step, "val_loss": val_loss, "val_acc": val_acc, "lr": lr})

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_step = global_step
                    torch.save(model.state_dict(), checkpoint_path)

                if val_acc > reference_val_acc + MIN_DELTA:
                    reference_val_acc = val_acc
                    checks_without_improvement = 0
                else:
                    checks_without_improvement += 1
                    if checks_without_improvement >= patience:
                        print(f"Early stopping: no improvement for {patience} validation checks")
                        print(f"Best val_acc={best_val_acc:.4f}, checkpoint saved to {checkpoint_path}")
                        return best_val_acc, best_step, train_history, val_history

    print(f"Best val_acc={best_val_acc:.4f}, checkpoint saved to {checkpoint_path}")
    return best_val_acc, best_step, train_history, val_history


def split_train_val(data_dir, model_name, val_fraction=0.15, seed=0,
                     max_train_samples=None, max_val_samples=None):
    """Carve a genuine validation set out of the TRAIN split, rather than using
    the held-out "test" split as validation during training. Using "test" as
    the training-time validation set (the original approach here) means
    early-stopping/checkpoint-selection implicitly tunes to it, so a later
    evaluate.py run against "test" would be optimistic, not a true measure of
    generalization. The "test" split is now reserved exclusively for
    evaluate.py, never touched during training."""
    full = DigitCropDataset(data_dir / "train")  # read items only; transform added below
    items = list(full.items)
    random.Random(seed).shuffle(items)
    n_val = max(1, int(len(items) * val_fraction))
    val_items, train_items = items[:n_val], items[n_val:]

    if max_train_samples is not None:
        train_items = train_items[:max_train_samples]
    if max_val_samples is not None:
        val_items = val_items[:max_val_samples]

    train_ds = DigitCropDataset(data_dir / "train", transform=build_transform(model_name, train=True))
    train_ds.items = train_items
    val_ds = DigitCropDataset(data_dir / "train", transform=build_transform(model_name, train=False))
    val_ds.items = val_items
    return train_ds, val_ds


def compute_class_weights(dataset, num_classes, device):
    """Sqrt-dampened inverse-frequency class weights, so the majority "not a
    digit" class (~65% of crops) doesn't dominate the loss. Raw inverse
    frequency (sklearn 'balanced' formula) spans a wide range here, which
    combined with Adam's adaptive per-parameter LR produced gradient spikes
    large enough to stall training at chance-level loss entirely (confirmed
    empirically - sqrt dampening fixes it while still correcting for the
    imbalance). Also previously tried as a WeightedRandomSampler instead of a
    loss weight - reverted back to this after a full-strength sampler
    measurably hurt overall accuracy without a clear benefit over this
    approach (see train.py git history / project notes)."""
    counts = torch.zeros(num_classes)
    for _, label in dataset.items:
        counts[label] += 1
    counts = counts.clamp(min=1)
    weights = torch.sqrt(counts.sum() / (num_classes * counts))
    return weights.to(device)


def train(data_dir, model_name, epochs=10, batch_size=32, lr=1e-2, num_workers=4,
          max_train_samples=None, max_val_samples=None, validations_per_epoch=5, patience=10,
          val_fraction=0.15):
    data_dir = Path(data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_ds, val_ds = split_train_val(data_dir, model_name, val_fraction=val_fraction,
                                        max_train_samples=max_train_samples, max_val_samples=max_val_samples)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)

    print(f"Training {model_name} on {device}: {len(train_ds)} train / {len(val_ds)} val crops "
          f"(val carved out of the train split, {val_fraction:.0%} held out; test split is never "
          f"touched during training - see evaluate.py), batch_size={batch_size}, num_workers={num_workers}")

    class_weights = compute_class_weights(train_ds, NUM_CLASSES, device)
    print(f"Class weights (sqrt-dampened inverse frequency): {class_weights.tolist()}")

    model = build_model(model_name).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}.pt"

    best_val_acc, best_step, train_history, val_history = run_training(
        model, train_loader, val_loader, optimizer, criterion, device, epochs, checkpoint_path,
        validations_per_epoch=validations_per_epoch, patience=patience)

    # Reload the best checkpoint (not necessarily the last epoch's weights)
    # before the final test-set evaluation below.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    test_ds = DigitCropDataset(data_dir / "test", transform=build_transform(model_name, train=False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_memory)
    test_labels, test_preds = run_inference(model, test_loader, device)
    test_accuracy = sum(l == p for l, p in zip(test_labels, test_preds)) / len(test_labels)
    test_report = classification_report(test_labels, test_preds, labels=list(range(len(CLASS_NAMES))),
                                         target_names=CLASS_NAMES, digits=4, zero_division=0)
    test_confusion = format_confusion_matrix(test_labels, test_preds)
    print(f"Test accuracy (held out entirely during training): {test_accuracy:.4f}")

    plot_training_curve(train_history, val_history, model_name, best_step)
    write_summary(model_name, train_history, val_history, best_val_acc, test_accuracy,
                  test_report, test_confusion, best_step)
