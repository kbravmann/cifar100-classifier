"""
Training script for CIFAR-100 image classification.

Usage:
    python src/train.py

Checkpoints are saved to checkpoints/best_model.pth whenever test accuracy
improves. Training history is written to results/training_history.json after
every epoch so evaluate.py can plot curves without re-running training.
"""

import json
import os

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.dataset import load_data
from src.evaluate import evaluate
from src.model import CIFAR100CNN


# ──────────────────────────────────────────
# Config
# ──────────────────────────────────────────
CHECKPOINT_PATH = os.path.join("checkpoints", "best_model.pth")
HISTORY_PATH    = os.path.join("results",      "training_history.json")
BATCH_SIZE      = 256
EPOCHS          = 100
LR              = 0.001
WEIGHT_DECAY    = 1e-4
NUM_WORKERS     = 4
USE_COARSE      = False   # True → 20 superclasses,  False → 100 fine classes

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results",     exist_ok=True)


# ──────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────

def save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy):
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_accuracy":        best_accuracy,
        "num_classes":          model.classifier[-1].out_features,
    }, CHECKPOINT_PATH)
    print(f"  [checkpoint saved → epoch {epoch + 1}, best acc {best_accuracy:.4f}]")


def load_checkpoint(model, optimizer, scheduler, num_classes):
    if not os.path.exists(CHECKPOINT_PATH):
        print("No checkpoint found — starting fresh.")
        return -1, 0.0

    ckpt           = torch.load(CHECKPOINT_PATH, map_location="cpu")
    saved_classes  = ckpt.get("num_classes")

    if saved_classes is not None and saved_classes != num_classes:
        print(f"Checkpoint has {saved_classes} classes but data has {num_classes}. "
              "Starting fresh (incompatible architecture).")
        return -1, 0.0

    try:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        epoch    = ckpt["epoch"]
        best_acc = ckpt["best_accuracy"]
        print(f"Resumed from epoch {epoch + 1}  |  best accuracy so far: {best_acc:.4f}")
        return epoch, best_acc
    except Exception as exc:
        print(f"Could not load checkpoint ({exc}). Starting fresh.")
        return -1, 0.0


# ──────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────

def train_one_epoch(loader, model, loss_fn, optimizer, device="cpu"):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        pred  = model(X)
        loss  = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct    += (pred.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / total, correct / total


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    train_loader, test_loader, _, num_classes = load_data(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        use_coarse=USE_COARSE,
    )

    model     = CIFAR100CNN(num_classes=num_classes).to(device)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch, best_accuracy = load_checkpoint(model, optimizer, scheduler, num_classes)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    print(f"\nTraining for {EPOCHS} epochs\n{'─' * 55}")

    for epoch in range(start_epoch + 1, EPOCHS):
        train_loss, train_acc = train_one_epoch(train_loader, model, loss_fn, optimizer, device)
        test_loss,  test_acc  = evaluate(test_loader, model, loss_fn, device)
        scheduler.step()

        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc,   6))
        history["test_loss"].append(round(test_loss,   6))
        history["test_acc"].append(round(test_acc,     6))

        with open(HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch {epoch + 1:3d}/{EPOCHS}  "
            f"train loss: {train_loss:.4f}  train acc: {train_acc:.4f}  |  "
            f"test loss: {test_loss:.4f}  test acc: {test_acc:.4f}"
        )

        if test_acc > best_accuracy:
            best_accuracy = test_acc
            save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy)

    print(f"\nDone. Best test accuracy: {best_accuracy:.4f}")

    print("\n── Generating visualisations ───────────────────────────────────")
    from src.evaluate import run_all
    run_all(test_loader=test_loader, class_names=class_names, device=device)


if __name__ == "__main__":
    main()
