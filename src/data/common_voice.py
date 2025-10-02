"""
Common Voice dataset loader for WavShape experiments.
Author: H. Kaan Kale
Email: hkaankale1@gmail.com
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple

from src.data.utils import TexShapeDataset


def load_common_voice(
    data_loc: str,
    device: torch.device,
    st_model_name: str = "whisper-base",
) -> Tuple[TexShapeDataset, TexShapeDataset]:
    """
    Load the Common Voice dataset for training and validation.
    
    Args:
        data_loc: Path to the processed Common Voice data
        device: Device to load tensors on
        st_model_name: Model name (not used for Whisper features)
    
    Returns:
        Tuple of (train_dataset, validation_dataset)
    """
    data_path = Path(data_loc)
    
    # Load the processed data
    embeddings = np.load(data_path / "embeddings.npy")
    age_labels = np.load(data_path / "age_labels.npy")
    gender_labels = np.load(data_path / "gender_labels.npy")
    accent_labels = np.load(data_path / "accent_labels.npy")
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    age_labels = torch.tensor(age_labels, dtype=torch.long)
    gender_labels = torch.tensor(gender_labels, dtype=torch.long)
    accent_labels = torch.tensor(accent_labels, dtype=torch.long)
    
    # Filter out samples with unknown labels (-1) for age and gender
    # Note: accent labels are mostly unknown in Common Voice, so we don't filter on them
    valid_mask = (age_labels != -1) & (gender_labels != -1)
    
    embeddings = embeddings[valid_mask]
    age_labels = age_labels[valid_mask]
    gender_labels = gender_labels[valid_mask]
    accent_labels = accent_labels[valid_mask]
    
    print(f"Loaded {len(embeddings)} valid samples from Common Voice")
    print(f"Age labels: {torch.unique(age_labels)}")
    print(f"Gender labels: {torch.unique(gender_labels)}")
    print(f"Accent labels: {torch.unique(accent_labels)}")
    
    # Split into train and validation (80/20 split)
    n_samples = len(embeddings)
    n_train = int(0.8 * n_samples)
    
    # Random permutation for splitting
    indices = torch.randperm(n_samples)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    # Create train dataset
    train_embeddings = embeddings[train_indices]
    train_age_labels = age_labels[train_indices]
    train_gender_labels = gender_labels[train_indices]
    train_accent_labels = accent_labels[train_indices]
    
    # Create validation dataset
    val_embeddings = embeddings[val_indices]
    val_age_labels = age_labels[val_indices]
    val_gender_labels = gender_labels[val_indices]
    val_accent_labels = accent_labels[val_indices]
    
    # For WavShape, we need to define which labels are utility (task-relevant) 
    # and which are privacy (sensitive attributes)
    # Based on the paper: age is the task label, gender and accent are sensitive
    
    train_dataset = TexShapeDataset(
        embeddings=train_embeddings,
        label1=train_age_labels,  # Utility label (age)
        label2=train_gender_labels,  # Privacy label (gender)
    )
    
    val_dataset = TexShapeDataset(
        embeddings=val_embeddings,
        label1=val_age_labels,  # Utility label (age)
        label2=val_gender_labels,  # Privacy label (gender)
    )
    
    return train_dataset, val_dataset
