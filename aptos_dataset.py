"""
aptos_dataset.py
================
PyTorch Dataset for the APTOS 2019 Blindness Detection dataset.

CSV format expected:
  train_1.csv  →  columns: id_code, diagnosis   (0-4 DR grade)
  test.csv     →  columns: id_code               (no label column)

Images are stored as <img_dir>/<id_code>.png
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


# ---------------------------------------------------------------------
# Per-channel statistics computed on APTOS training images.
# Using ImageNet stats is a reasonable proxy when training from scratch.
# ---------------------------------------------------------------------
APTOS_MEAN = [0.485, 0.456, 0.406]
APTOS_STD  = [0.229, 0.224, 0.225]

NUM_CLASSES = 5          # DR grades 0-4
IMG_SIZE    = 224        # resize target


def get_transforms(split="train"):
    """Return torchvision transforms for train / val / test splits."""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(APTOS_MEAN, APTOS_STD),
        ])
    else:                # val / test — deterministic
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(APTOS_MEAN, APTOS_STD),
        ])


class AptosDataset(Dataset):
    """
    Parameters
    ----------
    csv_path : str
        Path to the CSV file (must contain 'id_code'; optionally 'diagnosis').
    img_dir  : str
        Directory containing <id_code>.png images.
    split    : str
        One of 'train', 'val', 'test'.
    transform : callable, optional
        Custom transform; if None, get_transforms(split) is used.
    """

    def __init__(self, csv_path, img_dir, split="train", transform=None):
        self.df      = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.split   = split
        self.transform = transform if transform is not None else get_transforms(split)

        self.has_labels = "diagnosis" in self.df.columns
        if self.has_labels:
            self.targets = self.df["diagnosis"].values.astype(int)
        else:
            self.targets = None

    # ------------------------------------------------------------------
    def get_cls_num_list(self):
        """Return list of per-class sample counts (needed for LDAM loss)."""
        if not self.has_labels:
            raise RuntimeError("Dataset has no labels; cannot compute cls_num_list.")
        counts = np.bincount(self.targets, minlength=NUM_CLASSES)
        return counts.tolist()

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["id_code"] + ".png")

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        if self.has_labels:
            label = int(row["diagnosis"])
            return image, label
        else:
            return image, row["id_code"]  # return id for test-set inference
