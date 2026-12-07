"""Save training-curve plots and text/JSON summaries, called from train.py
after each model finishes training."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless (CLI/Colab, no display) - must be set before pyplot import
import matplotlib.pyplot as plt

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def plot_training_curve(train_history, val_history, model_name, best_step=None):
    """Save a two-panel PNG: train/val loss, and validation accuracy.

    Args:
        train_history: List of {"step", "loss"} dicts, one per training step.
        val_history: List of {"step", "val_loss", "val_acc", "lr"} dicts,
            one per validation check.
        model_name: Used in the plot title and output filename.
        best_step: If given, marked with a dotted vertical line on both panels.

    Returns:
        Path to the saved PNG.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_steps = [h["step"] for h in train_history]
    train_losses = [h["loss"] for h in train_history]
    val_steps = [h["step"] for h in val_history]
    val_losses = [h["val_loss"] for h in val_history]
    val_accs = [h["val_acc"] for h in val_history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(train_steps, train_losses, linewidth=0.8, alpha=0.6, label="train loss (per step)")
    ax1.plot(val_steps, val_losses, marker="o", markersize=4, color="tab:orange", label="val loss")
    ax1.set_xlabel("training step")
    ax1.set_ylabel("loss")
    ax1.set_title(f"{model_name}: train vs. val loss")

    ax2.plot(val_steps, val_accs, marker="o", markersize=3, color="tab:orange")
    ax2.set_xlabel("training step")
    ax2.set_ylabel("validation accuracy")
    ax2.set_title(f"{model_name}: validation accuracy")

    if best_step is not None:
        ax1.axvline(best_step, linestyle="--", color="gray", label=f"best checkpoint (step {best_step})")
        ax2.axvline(best_step, linestyle="--", color="gray")
    ax1.legend()

    fig.tight_layout()
    out_path = REPORTS_DIR / f"{model_name}_training_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curve to {out_path}")
    return out_path


def write_summary(model_name, train_history, val_history, best_val_acc, test_accuracy,
                   test_report, test_confusion, best_step=None):
    """Write a plain-text summary and a JSON history dump.

    Args:
        model_name: Used in output filenames.
        train_history: List of {"step", "loss"} dicts, one per training step.
        val_history: List of {"step", "val_loss", "val_acc", "lr"} dicts.
        best_val_acc: Best validation accuracy seen during training.
        test_accuracy: Held-out test-set accuracy.
        test_report: Pre-formatted sklearn classification_report string.
        test_confusion: Pre-formatted confusion-matrix string.
        best_step: Training step the saved checkpoint came from.

    Returns:
        (txt_path, json_path) of the written files.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    txt_path = REPORTS_DIR / f"{model_name}_summary.txt"
    with open(txt_path, "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Best validation accuracy (checkpoint-selection signal): {best_val_acc:.4f}"
                + (f" at step {best_step}\n" if best_step is not None else "\n"))
        f.write(f"Test accuracy (held out entirely during training): {test_accuracy:.4f}\n\n")
        f.write("Test classification report:\n")
        f.write(test_report + "\n")
        f.write(test_confusion + "\n")

    json_path = REPORTS_DIR / f"{model_name}_history.json"
    with open(json_path, "w") as f:
        json.dump({
            "model_name": model_name,
            "best_val_acc": best_val_acc,
            "best_step": best_step,
            "test_accuracy": test_accuracy,
            "train_history": train_history,
            "val_history": val_history,
        }, f, indent=2)

    print(f"Saved summary to {txt_path} and {json_path}")
    return txt_path, json_path
