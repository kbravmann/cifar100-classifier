"""
Evaluation script — loads the best checkpoint and produces:
  results/accuracy_curve.png
  results/loss_curve.png
  results/confusion_matrix.png

Usage:
    python src/evaluate.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.dataset import load_data
from src.model import CIFAR100CNN


CHECKPOINT_PATH   = os.path.join("checkpoints", "best_model.pth")
HISTORY_PATH      = os.path.join("results", "training_history.json")
RESULTS_DIR       = "results"


# ──────────────────────────────────────────
# Core evaluation
# ──────────────────────────────────────────

def evaluate(loader, model, loss_fn, device="cpu"):
    """Run inference on a DataLoader and return (avg_loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            pred  = model(X)
            total_loss += loss_fn(pred, y).item() * X.size(0)
            correct    += (pred.argmax(1) == y).sum().item()
            total      += y.size(0)
    return total_loss / total, correct / total


def get_predictions(loader, model, device="cpu"):
    """Return (all_preds, all_labels) arrays for the full dataset."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X, y in loader:
            out = model(X.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    return np.array(preds), np.array(labels)


# ──────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────

def plot_training_curves(history: dict, save_dir: str = RESULTS_DIR):
    """Plot and save accuracy and loss curves from training history."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_acc"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_acc"], label="Train accuracy", linewidth=2)
    ax.plot(epochs, history["test_acc"],  label="Test accuracy",  linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("CIFAR-100 — Accuracy over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(save_dir, "accuracy_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_loss"], label="Train loss", linewidth=2)
    ax.plot(epochs, history["test_loss"],  label="Test loss",  linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CIFAR-100 — Loss over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = os.path.join(save_dir, "loss_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_confusion_matrix(preds, labels, class_names, save_dir: str = RESULTS_DIR, top_n: int = 20):
    """
    Plot and save a confusion matrix.
    With 100 classes the full matrix is unreadable, so we show the top_n
    most-confused classes by default.
    """
    from sklearn.metrics import confusion_matrix

    os.makedirs(save_dir, exist_ok=True)
    num_classes = len(class_names)
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    worst_idx = np.argsort(per_class_acc)[:top_n]
    cm_sub     = cm[np.ix_(worst_idx, worst_idx)]
    sub_names  = [class_names[i] for i in worst_idx]

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_sub, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(top_n), yticks=range(top_n),
        xticklabels=sub_names, yticklabels=sub_names,
        xlabel="Predicted", ylabel="True",
        title=f"Confusion Matrix — {top_n} most-confused classes",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    fig.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    _, test_loader, class_names, num_classes = load_data()

    model = CIFAR100CNN(num_classes=num_classes).to(device)
    ckpt  = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint — epoch {ckpt['epoch'] + 1}, "
          f"best acc {ckpt['best_accuracy']:.4f}")

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    test_loss, test_acc = evaluate(test_loader, model, loss_fn, device)
    print(f"\nTest accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Test loss     : {test_loss:.4f}")

    preds, labels = get_predictions(test_loader, model, device)
    plot_confusion_matrix(preds, labels, class_names)

    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            history = json.load(f)
        plot_training_curves(history)
    else:
        print(f"No training history found at {HISTORY_PATH} — skipping curves.")


if __name__ == "__main__":
    main()
