import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms


DATA_DIR = os.path.join("data", "cifar-100")

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)


def unpickle(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


class CIFAR100Dataset(Dataset):
    """
    PyTorch Dataset for locally stored CIFAR-100 binary files.

    Args:
        data:      NumPy array of shape (N, 3072) with uint8 pixel values.
        labels:    List of integer class labels.
        transform: Optional torchvision transform pipeline applied per sample.
    """

    def __init__(self, data: np.ndarray, labels: list, transform=None):
        self.data      = data
        self.labels    = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.data[idx].reshape(3, 32, 32).transpose(1, 2, 0)  # HWC uint8
        img = torch.tensor(img, dtype=torch.float32) / 255.0
        img = img.permute(2, 0, 1)                                   # CHW float

        if self.transform:
            from torchvision.transforms.functional import to_pil_image
            img = self.transform(to_pil_image((img * 255).byte()))

        return img, self.labels[idx]


def get_transforms(augment: bool = True):
    """Return the appropriate transform pipeline for train or test."""
    if augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])


def load_data(
    data_dir: str = DATA_DIR,
    batch_size: int = 256,
    num_workers: int = 4,
    use_coarse: bool = False,
):
    """
    Load CIFAR-100 data from local binary files and return DataLoaders.

    Args:
        data_dir:    Path to directory containing data_batch_1, test_batch,
                     and batches.meta.
        batch_size:  Samples per mini-batch.
        num_workers: DataLoader worker processes.
        use_coarse:  If True, use 20 superclass labels instead of 100 fine labels.

    Returns:
        train_loader, test_loader, class_names, num_classes
    """
    label_key = b"coarse_labels" if use_coarse else b"fine_labels"
    name_key  = b"coarse_label_names" if use_coarse else b"fine_label_names"

    train_raw  = unpickle(os.path.join(data_dir, "data_batch_1"))
    train_data = np.array(train_raw[b"data"])
    train_lbls = train_raw[label_key]

    test_raw  = unpickle(os.path.join(data_dir, "test_batch"))
    test_data = np.array(test_raw[b"data"])
    test_lbls = test_raw[label_key]

    meta         = unpickle(os.path.join(data_dir, "batches.meta"))
    class_names  = [n.decode() for n in meta[name_key]]
    num_classes  = len(class_names)

    print(f"Labels: {'coarse' if use_coarse else 'fine'} ({num_classes} classes)")
    print(f"Train: {len(train_lbls):,} samples  |  Test: {len(test_lbls):,} samples")

    train_ds = CIFAR100Dataset(train_data, train_lbls, transform=get_transforms(augment=True))
    test_ds  = CIFAR100Dataset(test_data,  test_lbls,  transform=get_transforms(augment=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader, class_names, num_classes
