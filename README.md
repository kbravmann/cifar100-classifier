# CIFAR-100 Image Classifier

A convolutional neural network trained from scratch on the CIFAR-100 dataset,
built with PyTorch. The project includes a custom CNN architecture, a full
training pipeline, and an evaluation script that generates accuracy curves and
a confusion matrix.

## Results

| Metric | Value |
|---|---|
| Dataset | CIFAR-100 (100 fine-grained classes) |
| Best test accuracy | 50.66% |
| Epochs trained | 100 |
| Optimizer | AdamW (lr=0.001, weight\_decay=1e-4) |
| Scheduler | Cosine Annealing LR |

> CIFAR-100 is significantly harder than CIFAR-10 — random chance is 1%.
> State-of-the-art models (WideResNet, ViT) reach ~85–90%.

## Project Structure

```
cifar100-classifier/
│
├── README.md
├── pyproject.toml          # Dependencies (torch, torchvision, etc.)
├── uv.lock
├── .gitignore
│
├── notebooks/
│   └── cifar100_experiments.ipynb   # Original Colab exploration notebook
│
├── src/
│   ├── dataset.py          # CIFAR100Dataset, transforms, load_data()
│   ├── model.py            # CIFAR100CNN architecture
│   ├── train.py            # Training loop, checkpoint saving, main entry point
│   └── evaluate.py         # Evaluation + accuracy/loss/confusion matrix plots
│
├── checkpoints/
│   └── best_model.pth      # Best model weights (not committed — see below)
│
├── data/
│   └── cifar-100/          # Raw CIFAR-100 binary files (not committed)
│       ├── data_batch_1
│       ├── test_batch
│       └── batches.meta
│
└── results/
    ├── training_history.json
    ├── accuracy_curve.png
    ├── loss_curve.png
    └── confusion_matrix.png
```

## Model Architecture

```
Input (3 × 32 × 32)
  └─ Conv2d(3→32,   stride=2)  + BN + ReLU   → 32 × 16 × 16
  └─ Conv2d(32→64,  stride=2)  + BN + ReLU   → 64 × 8 × 8
  └─ Conv2d(64→128, stride=2)  + BN + ReLU   → 128 × 4 × 4
  └─ Conv2d(128→256,stride=2)  + BN + ReLU   → 256 × 2 × 2
  └─ Flatten                                  → 1024
  └─ Linear(1024→512) + ReLU + Dropout(0.4)
  └─ Linear(512→256)  + ReLU + Dropout(0.3)
  └─ Linear(256→128)  + ReLU + Dropout(0.2)
  └─ Linear(128→100)
```

Total parameters: **1,091,300**

## Getting Started

### 1. Install dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

Or with `uv`:

```bash
uv sync
```

### 2. Get the data

Download the CIFAR-100 dataset from https://www.cs.toronto.edu/~kriz/cifar.html
and place the binary files in `data/cifar-100/`:

```
data/cifar-100/
├── data_batch_1
├── test_batch
└── batches.meta
```

### 3. Train the model

```bash
python src/train.py
```

Checkpoints are saved to `checkpoints/best_model.pth` whenever test accuracy
improves. Training history is written to `results/training_history.json`.

### 4. Evaluate and generate plots

```bash
python src/evaluate.py
```

This loads `checkpoints/best_model.pth` and writes three plots to `results/`:
- `accuracy_curve.png`
- `loss_curve.png`
- `confusion_matrix.png` (top-20 most-confused classes)

## Training Configuration

Key hyperparameters (all in `src/train.py`):

| Parameter | Value |
|---|---|
| Batch size | 256 |
| Epochs | 100 |
| Learning rate | 0.001 |
| LR schedule | Cosine Annealing |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Augmentation | RandomCrop, RandomHFlip, RandomRotation(15°), ColorJitter |

## Notes on Large Files

**Dataset** and **checkpoints** are excluded from git (see `.gitignore`).
To share model weights, either:
- Use [Git LFS](https://git-lfs.github.com/): `git lfs track "checkpoints/*.pth"`
- Upload as a [GitHub Release asset](https://docs.github.com/en/repositories/releasing-projects-on-github)
# cifar100-classifier
