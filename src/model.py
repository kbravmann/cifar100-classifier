import torch.nn as nn


class CIFAR100CNN(nn.Module):
    """
    Custom CNN for CIFAR-100 classification.

    Architecture:
        4 convolutional blocks with stride-2 convolutions (replacing MaxPool),
        BatchNorm, and ReLU activations — followed by a 4-layer MLP classifier
        with Dropout regularization.

    Input:  (N, 3, 32, 32)
    Output: (N, num_classes)

    Spatial progression: 32 → 16 → 8 → 4 → 2  (flattened to 256*2*2 = 1024)
    """

    def __init__(self, num_classes: int = 100):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # 32×32 → 16×16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16×16 → 8×8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 8×8 → 4×4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),# 4×4 → 2×2
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
