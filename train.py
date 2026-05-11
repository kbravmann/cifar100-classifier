import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR

# ──────────────────────────────────────────
# Config
# ──────────────────────────────────────────
DATA_DIR        = "input/cifar-10-batches-py"
OUTPUT_DIR      = "output"
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "cifar_checkpoint_v3.pth")
BATCH_SIZE      = 256
EPOCHS          = 100
LR              = 0.001
USE_COARSE      = False   # True → 20 superclasses, False → all fine classes

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────
# Custom Dataset
# ──────────────────────────────────────────
def unpickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


class CIFARDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data          # (N, 3072) uint8
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.data[idx].reshape(3, 32, 32).transpose(1, 2, 0)  # HWC
        img = torch.tensor(img, dtype=torch.float32) / 255.0
        img = img.permute(2, 0, 1)  # CHW
        if self.transform:
            from torchvision.transforms.functional import to_pil_image
            img = self.transform(to_pil_image((img * 255).byte()))
        label = self.labels[idx]
        return img, label


def load_data():
    label_key = b"coarse_labels" if USE_COARSE else b"fine_labels"

    # Training batch (single file with all 50k samples)
    train_raw  = unpickle(os.path.join(DATA_DIR, "data_batch_1"))
    train_data = np.array(train_raw[b"data"])
    train_lbls = train_raw[label_key]

    # Test batch
    test_raw   = unpickle(os.path.join(DATA_DIR, "test_batch"))
    test_data  = np.array(test_raw[b"data"])
    test_lbls  = test_raw[label_key]

    # Class names
    meta       = unpickle(os.path.join(DATA_DIR, "batches.meta"))
    name_key   = b"coarse_label_names" if USE_COARSE else b"fine_label_names"
    classes    = [n.decode() for n in meta[name_key]]

    num_classes = len(classes)
    print(f"Dataset: {'coarse' if USE_COARSE else 'fine'} labels — {num_classes} classes")
    print(f"Train samples: {len(train_lbls)}  |  Test samples: {len(test_lbls)}")

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                             (0.2675, 0.2565, 0.2761)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408),
                             (0.2675, 0.2565, 0.2761)),
    ])

    train_ds = CIFARDataset(train_data, train_lbls, transform=transform_train)
    test_ds  = CIFARDataset(test_data,  test_lbls,  transform=transform_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    return train_loader, test_loader, classes, num_classes


# ──────────────────────────────────────────
# Model
# ──────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Change 1: doubled filters (3→32→64→128→256)
        # Change 2: stride=2 convolutions replace every MaxPool2d
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),   # 32×32 → 16×16
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 16×16 → 8×8
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 8×8 → 4×4
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),# 4×4 → 2×2
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        # Change 3: deeper classifier (flattened size is now 256*2*2 = 1024)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ──────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────
def save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy):
    torch.save({
        "epoch":              epoch,
        "model_state_dict":   model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_accuracy":      best_accuracy,
        "num_classes":        model.classifier[-1].out_features,
    }, CHECKPOINT_PATH)
    print(f"  [checkpoint saved → epoch {epoch+1}, best acc {best_accuracy:.4f}]")


def load_checkpoint(model, optimizer, scheduler, num_classes):
    if not os.path.exists(CHECKPOINT_PATH):
        print("No checkpoint found — starting fresh.")
        return -1, 0.0

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    saved_classes = ckpt.get("num_classes", None)

    if saved_classes is not None and saved_classes != num_classes:
        print(f"Checkpoint has {saved_classes} output classes but data has "
              f"{num_classes}. Starting fresh (incompatible architecture).")
        return -1, 0.0

    try:
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        epoch       = ckpt["epoch"]
        best_acc    = ckpt["best_accuracy"]
        print(f"Resumed from epoch {epoch+1}  |  best accuracy so far: {best_acc:.4f}")
        return epoch, best_acc
    except Exception as e:
        print(f"Could not load checkpoint ({e}). Starting fresh.")
        return -1, 0.0


# ──────────────────────────────────────────
# Train / Test loops
# ──────────────────────────────────────────
def train_one_epoch(loader, model, loss_fn, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * X.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total


def evaluate(loader, model, loss_fn):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            pred = model(X)
            running_loss += loss_fn(pred, y).item() * X.size(0)
            correct += (pred.argmax(1) == y).sum().item()
            total += y.size(0)
    return running_loss / total, correct / total


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────
def main():
    train_loader, test_loader, classes, num_classes = load_data()

    model     = CNN(num_classes=num_classes)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    start_epoch, best_accuracy = load_checkpoint(model, optimizer, scheduler, num_classes)

    print(f"\nStarting training — {EPOCHS} total epochs\n{'─'*50}")

    for epoch in range(start_epoch + 1, EPOCHS):
        train_loss, train_acc = train_one_epoch(train_loader, model, loss_fn, optimizer)
        test_loss,  test_acc  = evaluate(test_loader, model, loss_fn)
        scheduler.step()

        print(f"Epoch {epoch+1:3d}/{EPOCHS}  "
              f"train loss: {train_loss:.4f}  train acc: {train_acc:.4f}  |  "
              f"test loss: {test_loss:.4f}  test acc: {test_acc:.4f}")

        if test_acc > best_accuracy:
            best_accuracy = test_acc
            save_checkpoint(epoch, model, optimizer, scheduler, best_accuracy)

    print(f"\nDone. Best test accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
