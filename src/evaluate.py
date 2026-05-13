"""
Evaluation and visualisation script for CIFAR-100 classifier.

Generates four publication-quality figures and saves them to results/:
  - accuracy_curve.png      training vs validation accuracy over epochs
  - loss_curve.png          training vs validation loss over epochs
  - training_dashboard.png  2×2 combined overview panel
  - confusion_matrix.png    top-N most-confused classes heatmap

Usage (standalone):
    python src/evaluate.py

Called automatically by src/train.py at the end of a training run.
"""

import json
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
import torch.nn as nn

# ── paths ────────────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pth")
HISTORY_PATH    = os.path.join("results",     "training_history.json")
RESULTS_DIR     = "results"

# ── colour palette ───────────────────────────────────────────────────────────
BLUE   = "#2563EB"
ORANGE = "#F97316"
GREY   = "#6B7280"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _apply_style(ax, xlabel: str, ylabel: str, title: str):
    """Apply consistent professional styling to an Axes object."""
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title,   fontsize=13, fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(fontsize=10, framealpha=0.9)


def _save(fig, filename: str):
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(loader, model, loss_fn, device="cpu"):
    """Return (average_loss, accuracy) for one pass through *loader*."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out   = model(X)
            total_loss += loss_fn(out, y).item() * X.size(0)
            correct    += (out.argmax(1) == y).sum().item()
            n          += y.size(0)
    return total_loss / n, correct / n


def get_predictions(loader, model, device="cpu"):
    """Return numpy arrays (predictions, true_labels) for the full loader."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X, y in loader:
            out = model(X.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    return np.array(preds), np.array(labels)


# ─────────────────────────────────────────────────────────────────────────────
# Individual plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_curve(history: dict, save_dir: str = RESULTS_DIR):
    """Line plot: training accuracy vs validation accuracy over epochs."""
    epochs = range(1, len(history["train_acc"]) + 1)
    best   = max(history["test_acc"])
    best_e = history["test_acc"].index(best) + 1

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [v * 100 for v in history["train_acc"]],
            color=BLUE,   linewidth=2,   label="Train accuracy")
    ax.plot(epochs, [v * 100 for v in history["test_acc"]],
            color=ORANGE, linewidth=2,   label="Validation accuracy")
    ax.axvline(best_e, color=GREY, linestyle=":", linewidth=1.2)
    ax.annotate(
        f"Best val: {best*100:.1f}%  (epoch {best_e})",
        xy=(best_e, best * 100),
        xytext=(best_e + max(len(epochs) * 0.04, 2), best * 100 - 4),
        fontsize=9, color=GREY,
        arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0),
    )
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    _apply_style(ax,
                 xlabel="Epoch",
                 ylabel="Accuracy (%)",
                 title="CIFAR-100 — Training vs Validation Accuracy")
    _save(fig, "accuracy_curve.png")


def plot_loss_curve(history: dict, save_dir: str = RESULTS_DIR):
    """Line plot: training loss vs validation loss over epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_loss"],
            color=BLUE,   linewidth=2, label="Train loss")
    ax.plot(epochs, history["test_loss"],
            color=ORANGE, linewidth=2, label="Validation loss")
    _apply_style(ax,
                 xlabel="Epoch",
                 ylabel="Cross-Entropy Loss",
                 title="CIFAR-100 — Training vs Validation Loss")
    _save(fig, "loss_curve.png")


def plot_dashboard(history: dict, save_dir: str = RESULTS_DIR):
    """2×2 combined panel: accuracy (top-left), loss (top-right),
    per-epoch improvement (bottom-left), LR proxy (bottom-right)."""
    epochs = range(1, len(history["train_acc"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("CIFAR-100 CNN — Training Dashboard",
                 fontsize=15, fontweight="bold", y=1.01)

    # ── top-left: accuracy ───────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(epochs, [v * 100 for v in history["train_acc"]],
            color=BLUE,   linewidth=2, label="Train")
    ax.plot(epochs, [v * 100 for v in history["test_acc"]],
            color=ORANGE, linewidth=2, label="Validation")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    _apply_style(ax, "Epoch", "Accuracy (%)", "Accuracy")

    # ── top-right: loss ──────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(epochs, history["train_loss"],
            color=BLUE,   linewidth=2, label="Train")
    ax.plot(epochs, history["test_loss"],
            color=ORANGE, linewidth=2, label="Validation")
    _apply_style(ax, "Epoch", "Cross-Entropy Loss", "Loss")

    # ── bottom-left: generalisation gap ─────────────────────────────────────
    ax = axes[1, 0]
    gap = [tr - te for tr, te in
           zip(history["train_acc"], history["test_acc"])]
    ax.fill_between(epochs, [g * 100 for g in gap], alpha=0.3, color=BLUE)
    ax.plot(epochs, [g * 100 for g in gap], color=BLUE, linewidth=1.5)
    ax.axhline(0, color=GREY, linewidth=0.8, linestyle="--")
    _apply_style(ax, "Epoch", "Train − Val accuracy (pp)",
                 "Generalisation Gap")

    # ── bottom-right: rolling 5-epoch val accuracy ───────────────────────────
    ax = axes[1, 1]
    val = history["test_acc"]
    window = 5
    smoothed = [
        np.mean(val[max(0, i - window + 1): i + 1]) * 100
        for i in range(len(val))
    ]
    ax.plot(epochs, [v * 100 for v in val],
            color=ORANGE, linewidth=1, alpha=0.4, label="Raw")
    ax.plot(epochs, smoothed,
            color=ORANGE, linewidth=2, label=f"{window}-epoch avg")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    _apply_style(ax, "Epoch", "Validation Accuracy (%)",
                 "Smoothed Validation Accuracy")

    fig.tight_layout()
    _save(fig, "training_dashboard.png")


def plot_confusion_matrix(preds: np.ndarray,
                          labels: np.ndarray,
                          class_names: list,
                          save_dir: str = RESULTS_DIR,
                          top_n: int = 20):
    """
    Heatmap of the confusion matrix.
    With 100 classes the full matrix is unreadable; shows the *top_n*
    worst-performing classes (lowest per-class accuracy).
    """
    from sklearn.metrics import confusion_matrix as sk_cm

    os.makedirs(save_dir, exist_ok=True)
    num_classes = len(class_names)
    cm          = sk_cm(labels, preds, labels=list(range(num_classes)))

    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    worst_idx     = np.argsort(per_class_acc)[:top_n]
    cm_sub        = cm[np.ix_(worst_idx, worst_idx)]
    sub_names     = [class_names[i] for i in worst_idx]

    # normalise row-wise so colour encodes recall, not raw counts
    row_sums = cm_sub.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm  = cm_sub.astype(float) / row_sums

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (row-normalised)", fontsize=11)

    ax.set_xticks(range(top_n))
    ax.set_yticks(range(top_n))
    ax.set_xticklabels(sub_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sub_names, fontsize=8)
    ax.set_xlabel("Predicted label", fontsize=12, labelpad=10)
    ax.set_ylabel("True label",      fontsize=12, labelpad=10)
    ax.set_title(
        f"Confusion Matrix — {top_n} most-confused classes\n"
        f"(row-normalised; diagonal = per-class recall)",
        fontsize=13, fontweight="bold", pad=14,
    )

    # annotate cells with recall value where it is large enough to read
    for i in range(top_n):
        for j in range(top_n):
            val = cm_norm[i, j]
            if val > 0.08:
                ax.text(j, i, f"{val:.2f}",
                        ha="center", va="center",
                        fontsize=6,
                        color="white" if val > 0.5 else "black")

    fig.tight_layout()
    _save(fig, "confusion_matrix.png")


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (also called by train.py)
# ─────────────────────────────────────────────────────────────────────────────

def run_all(test_loader=None, class_names=None, device="cpu"):
    """
    Generate every available plot.

    Can be called with pre-built loaders (end of training) or standalone
    (loads checkpoint and data itself).
    """
    from src.model import CIFAR100CNN

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── load model ───────────────────────────────────────────────────────────
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"No checkpoint found at {CHECKPOINT_PATH}. Train the model first.")
        return

    ckpt        = torch.load(CHECKPOINT_PATH, map_location=device)
    num_classes = ckpt.get("num_classes", 100)
    model       = CIFAR100CNN(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint — epoch {ckpt['epoch'] + 1}, "
          f"best acc {ckpt['best_accuracy']:.4f}")

    # ── load data if not supplied ─────────────────────────────────────────────
    if test_loader is None or class_names is None:
        from src.dataset import load_data
        _, test_loader, class_names, _ = load_data()

    # ── evaluate ─────────────────────────────────────────────────────────────
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    test_loss, test_acc = evaluate(test_loader, model, loss_fn, device)
    print(f"\nTest accuracy : {test_acc * 100:.2f}%")
    print(f"Test loss     : {test_loss:.4f}")

    # ── confusion matrix (always possible) ───────────────────────────────────
    print("\nGenerating confusion matrix …")
    preds, true_labels = get_predictions(test_loader, model, device)
    plot_confusion_matrix(preds, true_labels, class_names)

    # ── training curves (need saved history) ─────────────────────────────────
    if os.path.exists(HISTORY_PATH):
        print("Generating training curves …")
        with open(HISTORY_PATH) as f:
            history = json.load(f)
        plot_accuracy_curve(history)
        plot_loss_curve(history)
        plot_dashboard(history)
    else:
        print(
            f"\nNo training history found at {HISTORY_PATH}.\n"
            "Accuracy and loss curves will be generated automatically\n"
            "the next time you run: python src/train.py"
        )

    print(f"\nAll plots saved to {RESULTS_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_all()
