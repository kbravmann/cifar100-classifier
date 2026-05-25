"""
Generate sample prediction visualizations from the trained CIFAR-100 model.

Outputs:
    assets/predictions.png        — 5×5 grid of random test images with
                                    predicted label, true label, and confidence.
                                    Green title = correct, red = incorrect.
    assets/misclassifications.png — 4×5 grid of confidently wrong predictions,
                                    showing what the model thought vs. reality.

Usage:
    python generate_predictions.py
"""

import os
import pickle

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import transforms

from src.model import CIFAR100CNN

# ── paths ─────────────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pth")
DATA_DIR        = os.path.join("data", "cifar-100")
ASSETS_DIR      = "assets"

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

CORRECT_COLOR   = "#16a34a"   # green
INCORRECT_COLOR = "#dc2626"   # red
BG_COLOR        = "#f8fafc"


# ── helpers ───────────────────────────────────────────────────────────────────

def unpickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


def load_test_data():
    """Return raw uint8 images (N,3,32,32), fine labels, and class names."""
    test_raw    = unpickle(os.path.join(DATA_DIR, "test_batch"))
    meta        = unpickle(os.path.join(DATA_DIR, "batches.meta"))
    images      = np.array(test_raw[b"data"])            # (10000, 3072)
    labels      = test_raw[b"fine_labels"]
    class_names = [n.decode() for n in meta[b"fine_label_names"]]
    return images, labels, class_names


def to_display(raw_row):
    """Convert a flat 3072-dim uint8 row into a (32,32,3) float array for imshow."""
    return raw_row.reshape(3, 32, 32).transpose(1, 2, 0).astype(np.float32) / 255.0


def to_tensor(raw_row):
    """Apply inference transforms to a flat 3072-dim uint8 row → (1,3,32,32)."""
    img = raw_row.reshape(3, 32, 32).transpose(1, 2, 0)   # HWC uint8
    tf  = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    from PIL import Image
    pil = Image.fromarray(img)
    return tf(pil).unsqueeze(0)                            # (1,3,32,32)


def load_model(num_classes=100, device="cpu"):
    model = CIFAR100CNN(num_classes=num_classes).to(device)
    ckpt  = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint — epoch {ckpt['epoch']+1}, "
          f"best acc {ckpt['best_accuracy']:.4f}")
    return model


def run_inference(model, images, device="cpu"):
    """
    Run inference on all images in one batched pass.
    Returns (predicted_classes, confidences) as numpy arrays.
    """
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    from PIL import Image

    tensors = []
    for row in images:
        img = row.reshape(3, 32, 32).transpose(1, 2, 0)
        tensors.append(tf(Image.fromarray(img)))
    batch = torch.stack(tensors).to(device)               # (N,3,32,32)

    with torch.no_grad():
        logits  = model(batch)
        probs   = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

    return preds.cpu().numpy(), confs.cpu().numpy()


# ── plot: sample predictions (5×5) ───────────────────────────────────────────

def plot_predictions(images, labels, preds, confs, class_names,
                     n_rows=5, n_cols=5, seed=42):
    """
    Random grid of test images. Title colour indicates correct (green) / wrong (red).
    """
    rng     = np.random.default_rng(seed)
    indices = rng.choice(len(labels), size=n_rows * n_cols, replace=False)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.4, n_rows * 2.8),
        facecolor=BG_COLOR,
    )
    fig.suptitle(
        "CIFAR-100 — Sample Test Predictions",
        fontsize=16, fontweight="bold", y=1.01, color="#1e293b",
    )

    for ax, idx in zip(axes.flat, indices):
        correct = int(preds[idx]) == int(labels[idx])
        color   = CORRECT_COLOR if correct else INCORRECT_COLOR

        ax.imshow(to_display(images[idx]), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

        pred_name  = class_names[preds[idx]]
        true_name  = class_names[labels[idx]]
        conf_pct   = confs[idx] * 100

        if correct:
            title = f"✓ {pred_name}\n{conf_pct:.1f}%"
        else:
            title = f"✗ {pred_name} ({conf_pct:.1f}%)\nTrue: {true_name}"

        ax.set_title(title, fontsize=7.5, color=color,
                     fontweight="bold", pad=4, linespacing=1.4)

    # legend
    legend_handles = [
        mpatches.Patch(color=CORRECT_COLOR,   label="Correct prediction"),
        mpatches.Patch(color=INCORRECT_COLOR, label="Incorrect prediction"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=2, fontsize=10, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    path = os.path.join(ASSETS_DIR, "predictions.png")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── plot: misclassifications (4×5) ───────────────────────────────────────────

def plot_misclassifications(images, labels, preds, confs, class_names,
                             n_rows=4, n_cols=5):
    """
    Shows the most confidently wrong predictions.
    Red title = what the model predicted (wrong). Grey subtitle = true label.
    """
    wrong_mask = preds != np.array(labels)
    wrong_idx  = np.where(wrong_mask)[0]
    # sort by confidence descending so we see the model's biggest mistakes
    sorted_idx = wrong_idx[np.argsort(confs[wrong_idx])[::-1]]
    selected   = sorted_idx[: n_rows * n_cols]

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.4, n_rows * 2.9),
        facecolor=BG_COLOR,
    )
    fig.suptitle(
        "CIFAR-100 — Most Confident Misclassifications",
        fontsize=16, fontweight="bold", y=1.01, color="#1e293b",
    )

    for ax, idx in zip(axes.flat, selected):
        pred_name = class_names[preds[idx]]
        true_name = class_names[labels[idx]]
        conf_pct  = confs[idx] * 100

        ax.imshow(to_display(images[idx]), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(INCORRECT_COLOR)
            spine.set_linewidth(2.5)

        ax.set_title(
            f"Pred: {pred_name} ({conf_pct:.1f}%)\nTrue: {true_name}",
            fontsize=7.5, color=INCORRECT_COLOR,
            fontweight="bold", pad=4, linespacing=1.4,
        )

    fig.tight_layout()
    path = os.path.join(ASSETS_DIR, "misclassifications.png")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading test data …")
    images, labels, class_names = load_test_data()
    print(f"  {len(labels):,} test images  |  {len(class_names)} classes")

    print("Loading model …")
    model = load_model(num_classes=len(class_names), device=device)

    print("Running inference …")
    preds, confs = run_inference(model, images, device)
    accuracy = (preds == np.array(labels)).mean()
    print(f"  Overall accuracy: {accuracy*100:.2f}%")

    print("Generating visualizations …")
    plot_predictions(images, labels, preds, confs, class_names)
    plot_misclassifications(images, labels, preds, confs, class_names)

    print("\nDone. Files written to assets/")


if __name__ == "__main__":
    main()
