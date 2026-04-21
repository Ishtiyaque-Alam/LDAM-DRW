"""
ham10000_dataset.py
==================
PyTorch Dataset utilities for HAM10000.

Expected Kaggle layout:
  /kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000/
    - HAM10000_metadata.csv
    - HAM10000_images_part_1/
    - HAM10000_images_part_2/
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torchvision.transforms as transforms


# HAM10000 lesion-class mapping used by the metadata "dx" column.
CLASS_MAP_HAM = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}

CLASS_NAMES_HAM = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

NUM_CLASSES_HAM = 7
IMG_SIZE = 224

# Using ImageNet normalization as a strong baseline for transfer learning.
HAM_MEAN = [0.485, 0.456, 0.406]
HAM_STD = [0.229, 0.224, 0.225]


def get_transforms(split: str = "train"):
    """Return torchvision transforms for train / val / test splits."""
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(HAM_MEAN, HAM_STD),
        ])

    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(HAM_MEAN, HAM_STD),
    ])


def _build_image_index(*image_dirs: str) -> Dict[str, str]:
    """
    Build a map: image_id -> full file path by scanning the HAM folders once.
    """
    id_to_path: Dict[str, str] = {}

    for image_dir in image_dirs:
        if not image_dir or not os.path.isdir(image_dir):
            continue

        for filename in os.listdir(image_dir):
            full_path = os.path.join(image_dir, filename)
            if not os.path.isfile(full_path):
                continue

            stem, ext = os.path.splitext(filename)
            if ext.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            # Keep first occurrence if duplicates exist across folders.
            if stem not in id_to_path:
                id_to_path[stem] = full_path

    return id_to_path


def build_ham_dataframe(
    metadata_csv: str,
    image_dir_1: str,
    image_dir_2: str,
    class_map: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Load metadata and attach integer labels + resolved image file paths.

    Returns a DataFrame with at least:
      image_id, dx, label, filepath
    """
    class_map = class_map or CLASS_MAP_HAM

    df = pd.read_csv(metadata_csv)
    if "image_id" not in df.columns or "dx" not in df.columns:
        raise ValueError("HAM metadata must include 'image_id' and 'dx' columns.")

    image_index = _build_image_index(image_dir_1, image_dir_2)

    df["label"] = df["dx"].map(class_map)
    df["filepath"] = df["image_id"].map(image_index)

    # Drop unknown classes and samples with missing images.
    df = df.dropna(subset=["label", "filepath"]).copy()
    df["label"] = df["label"].astype(int)

    return df.reset_index(drop=True)


def split_ham_dataframe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return stratified train/test split by integer label."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


class Ham10000Dataset(Dataset):
    """
    Dataset from a prepared DataFrame containing:
      - filepath
      - label (optional for inference)
      - image_id (optional, for prediction export)
    """

    def __init__(self, dataframe: pd.DataFrame, split: str = "train", transform=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.split = split
        self.transform = transform if transform is not None else get_transforms(split)

        self.has_labels = "label" in self.df.columns
        if self.has_labels:
            self.targets: Optional[np.ndarray] = self.df["label"].astype(int).values
        else:
            self.targets = None

    def __len__(self) -> int:
        return len(self.df)

    def get_cls_num_list(self) -> List[int]:
        """Return per-class sample counts for LDAM/DRW."""
        if self.targets is None:
            raise RuntimeError("Dataset has no labels; cannot compute cls_num_list.")
        counts = np.bincount(self.targets, minlength=NUM_CLASSES_HAM)
        return counts.tolist()

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.open(row["filepath"]).convert("RGB")
        image = self.transform(image)

        if self.has_labels:
            return image, int(row["label"])

        image_id = row["image_id"] if "image_id" in row else str(idx)
        return image, image_id
