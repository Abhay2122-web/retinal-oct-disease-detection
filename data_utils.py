
"""
Data utilities for Retinal Disease Detection
Using Deep Learning on OCT Images.

Dataset: OCT2017
Classes: CNV, DME, DRUSEN, NORMAL
"""

import random
import numpy as np
import torch

from torch.utils.data import Dataset
from torchvision import transforms
from datasets import load_dataset

from config import DATASET_ID, IMAGE_SIZE


# ============================================================
# 1. LOAD OCT DATASET
# ============================================================

def load_oct_dataset():
    """
    Load OCT dataset from Hugging Face.

    Expected splits:
        train
        test
    """

    dataset = load_dataset(DATASET_ID)

    if "train" not in dataset or "test" not in dataset:
        raise ValueError(
            "Expected Hugging Face dataset splits named 'train' and 'test'."
        )

    return dataset


# ============================================================
# 2. IMAGE TRANSFORMATIONS
# ============================================================

def make_transforms(image_size=IMAGE_SIZE, training=False):
    """
    Create image preprocessing and augmentation transformations.

    Training transformations:
        - Grayscale conversion to 3 channels
        - Resize
        - Random horizontal flip
        - Random rotation
        - Mild brightness and contrast variation
        - Tensor conversion
        - ImageNet normalization

    Validation and testing:
        - Grayscale conversion
        - Resize
        - Tensor conversion
        - ImageNet normalization

    Augmentation is applied only during training.
    """

    operations = [

        # Convert grayscale OCT images into 3 channels
        transforms.Grayscale(num_output_channels=3),

        # Resize images
        transforms.Resize((image_size, image_size)),
    ]

    # --------------------------------------------------------
    # TRAINING AUGMENTATION
    # --------------------------------------------------------

    if training:

        operations.extend([

            # Random horizontal flip
            transforms.RandomHorizontalFlip(p=0.5),

            # Small rotation
            transforms.RandomRotation(degrees=7),

            # Mild brightness and contrast variation
            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10
            ),

        ])

    # --------------------------------------------------------
    # COMMON TRANSFORMATIONS
    # --------------------------------------------------------

    operations.extend([

        # Convert image into PyTorch tensor
        transforms.ToTensor(),

        # Normalize using ImageNet statistics
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),

    ])

    return transforms.Compose(operations)


# ============================================================
# 3. HUGGING FACE OCT DATASET CLASS
# ============================================================

class HuggingFaceOCTDataset(Dataset):
    """
    Custom PyTorch Dataset for Hugging Face OCT data.

    Supports:
        - Training dataset
        - Validation dataset
        - Testing dataset
        - Selected dataset indices
    """

    def __init__(
        self,
        hf_split,
        indices=None,
        image_size=IMAGE_SIZE,
        training=False
    ):

        self.split = hf_split

        if indices is None:
            self.indices = list(range(len(hf_split)))
        else:
            self.indices = list(indices)

        self.transform = make_transforms(
            image_size=image_size,
            training=training
        )

    def __len__(self):
        """
        Return the number of samples.
        """

        return len(self.indices)

    def __getitem__(self, index):
        """
        Return transformed image and its label.
        """

        actual_index = self.indices[index]

        row = self.split[actual_index]

        image = row["image"].convert("RGB")

        label = int(row["label"])

        image = self.transform(image)

        return image, label


# ============================================================
# 4. GET CLASS NAMES
# ============================================================

def get_class_names(hf_split):
    """
    Extract class names from Hugging Face dataset features.
    """

    names = hf_split.features["label"].names

    return [
        str(name).upper()
        for name in names
    ]


# ============================================================
# 5. SET RANDOM SEED
# ============================================================

def set_seed(seed=42):
    """
    Set random seeds for reproducibility.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)
