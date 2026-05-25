# CIFAR-100 Image Classifier

A convolutional neural network trained from scratch on the CIFAR-100 dataset,
built with PyTorch. The project includes a custom CNN architecture, a full
training pipeline, evaluation metrics, and prediction visualizations.

## Results

| Metric | Value |
|---|---|
| Dataset | CIFAR-100 (100 fine-grained classes) |
| Best test accuracy | 50.66% |
| Epochs trained | 100 |
| Optimizer | AdamW (lr=0.001, weight\_decay=1e-4) |
| Scheduler | Cosine Annealing LR |

> **Note:** CIFAR-100 is significantly harder than CIFAR-10 — random chance is 1%.
> State-of-the-art models (WideResNet, ViT) achieve ~85–90% accuracy. This project
> demonstrates foundational CNN training techniques on a challenging 100-class dataset.

---

## Example Predictions

The model runs inference on the 10,000-image test set. Below are sample outputs
from `generate_predictions.py` — **green borders** indicate correct predictions,
**red borders** indicate mistakes. Each tile shows the predicted class and the
model's confidence score.

### Sample Test Predictions
![Sample Predictions](assets/predictions.png)

### Most Confident Misclassifications
These are the cases where the model was *most certain* but completely wrong —
a useful diagnostic for understanding where the model's learned representations
break down (e.g. visually similar superclasses like *pickup truck* vs *bus*).

![Misclassifications](assets/misclassifications.png)

---

## Training Curves

### Accuracy
![Accuracy Curve](results/accuracy_curve.png)

### Loss
![Loss Curve](results/loss_curve.png)

### Full Training Dashboard
![Training Dashboard](results/training_dashboard.png)

### Confusion Matrix (Top-20 Most-Confused Classes)
![Confusion Matrix](results/confusion_matrix.png)

---

## Project Structure

```
cifar100-classifier/
│
├── README.md
├── pyproject.toml              # Dependencies (torch, torchvision, etc.)
├── uv.lock
├── .gitignore
├── generate_predictions.py     # Generates assets/predictions.png and
│                               # assets/misclassifications.png
│
├── src/
│   ├── dataset.py              # CIFAR100Dataset, transforms, load_data()
│   ├── model.py                # CIFAR100CNN architecture
│   ├── train.py                # Training loop, checkpoint saving, main entry point
│   └── evaluate.py             # Evaluation + accuracy/loss/confusion matrix plots
│
├── notebooks/
│   └── cifar100_experiments.ipynb   # Original Colab exploration notebook
│
├── assets/
│   ├── predictions.png         # Sample predictions grid (green = correct)
│   └── misclassifications.png  # Most confident wrong predictions
│
├── results/
│   ├── training_history.json
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── training_dashboard.png
│   └── confusion_matrix.png
│
├── checkpoints/
│   └── best_model.pth          # Best model weights (not committed — see below)
│
└── data/
    └── cifar-100/              # Raw CIFAR-100 binary files (not committed)
        ├── data_batch_1
        ├── test_batch
        └── batches.meta
```

---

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

---

## Getting Started

### 1. Install dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn pillow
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
All plots are generated automatically when training completes.

### 4. Evaluate and generate plots

```bash
python src/evaluate.py
```

Writes four plots to `results/`: accuracy curve, loss curve, training dashboard,
and a confusion matrix for the 20 most-confused classes.

### 5. Generate prediction visualizations

```bash
python generate_predictions.py
```

Writes `assets/predictions.png` and `assets/misclassifications.png` using the
best saved checkpoint.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Batch size | 256 |
| Epochs | 100 |
| Learning rate | 0.001 |
| LR schedule | Cosine Annealing |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Augmentation | RandomCrop, RandomHFlip, RandomRotation(15°), ColorJitter |

---

## What I Learned

- **CNN Fundamentals:** Designing convolutional architectures with batch normalization
  and strided convolutions for spatial downsampling on small images (32×32).

- **Overfitting & Regularization:** Using dropout, weight decay, and data augmentation
  to reduce the gap between training and test accuracy on a 100-class dataset.

- **Data Augmentation:** Applying RandomCrop, RandomHFlip, RandomRotation, and
  ColorJitter to improve model generalization.

- **Learning Rate Scheduling:** Implementing Cosine Annealing LR decay for smooth
  convergence.

- **Evaluation & Visualization:** Generating training curves, confusion matrices, and
  per-image prediction grids to gain insight into model behavior.

- **Experiment Organization:** Structuring the project with separate modules for data,
  model, training, and evaluation — making it easy to iterate and reproduce results.

---

## Notes on Large Files

**Dataset** and **checkpoints** are excluded from git (see `.gitignore`).
To share model weights, either:
- Use [Git LFS](https://git-lfs.github.com/): `git lfs track "checkpoints/*.pth"`
- Upload as a [GitHub Release asset](https://docs.github.com/en/repositories/releasing-projects-on-github)
