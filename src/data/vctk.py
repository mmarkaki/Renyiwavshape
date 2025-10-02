"""
VCTK dataset loader for WavShape experiments.
Author: H. Kaan Kale
Email: hkaankale1@gmail.com
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple

from src.data.utils import TexShapeDataset


def load_vctk(
    data_loc: str,
    device: torch.device,
    st_model_name: str = "whisper-base",
) -> Tuple[TexShapeDataset, TexShapeDataset]:
    """
    Load the VCTK dataset for training and validation.
    
    Args:
        data_loc: Path to the processed VCTK data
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
    speaker_labels = np.load(data_path / "speaker_labels.npy")
    
    # Convert speaker IDs to numeric indices
    unique_speakers = sorted(list(set(speaker_labels)))
    speaker_to_idx = {speaker: idx for idx, speaker in enumerate(unique_speakers)}
    speaker_indices = [speaker_to_idx[speaker] for speaker in speaker_labels]
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    age_labels = torch.tensor(age_labels, dtype=torch.long)
    gender_labels = torch.tensor(gender_labels, dtype=torch.long)
    accent_labels = torch.tensor(accent_labels, dtype=torch.long)
    speaker_labels = torch.tensor(speaker_indices, dtype=torch.long)
    
    print(f"Loaded {len(embeddings)} samples from VCTK")
    print(f"Age labels: {torch.unique(age_labels)}")
    print(f"Gender labels: {torch.unique(gender_labels)}")
    print(f"Accent labels: {torch.unique(accent_labels)}")
    print(f"Speaker labels: {len(torch.unique(speaker_labels))} unique speakers")
    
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
    train_speaker_labels = speaker_labels[train_indices]
    
    # Create validation dataset
    val_embeddings = embeddings[val_indices]
    val_age_labels = age_labels[val_indices]
    val_gender_labels = gender_labels[val_indices]
    val_accent_labels = accent_labels[val_indices]
    val_speaker_labels = speaker_labels[val_indices]
    
    # For WavShape, we need to define which labels are utility (task-relevant) 
    # and which are privacy (sensitive attributes)
    # Gender is the utility task, both age and accent are privacy tasks
    
    # Combine age and accent into a single privacy representation
    # We'll use a 2D representation: [age_normalized, accent_one_hot]
    # This allows the model to learn to remove both sensitive attributes
    
    # Normalize age to [0, 1] range
    age_min, age_max = train_age_labels.min().item(), train_age_labels.max().item()
    train_age_norm = (train_age_labels.float() - age_min) / (age_max - age_min)
    val_age_norm = (val_age_labels.float() - age_min) / (age_max - age_min)
    
    # Create one-hot encoding for accent
    num_accents = len(torch.unique(train_accent_labels))
    train_accent_onehot = torch.zeros(len(train_accent_labels), num_accents)
    train_accent_onehot.scatter_(1, train_accent_labels.unsqueeze(1), 1)
    
    val_accent_onehot = torch.zeros(len(val_accent_labels), num_accents)
    val_accent_onehot.scatter_(1, val_accent_labels.unsqueeze(1), 1)
    
    # Combine age and accent into privacy labels
    train_privacy_labels = torch.cat([train_age_norm.unsqueeze(1), train_accent_onehot], dim=1)
    val_privacy_labels = torch.cat([val_age_norm.unsqueeze(1), val_accent_onehot], dim=1)
    
    print(f"Privacy labels shape: {train_privacy_labels.shape}")
    print(f"Age range: {age_min}-{age_max}, normalized to [0,1]")
    print(f"Number of accents: {num_accents}")
    
    train_dataset = TexShapeDataset(
        embeddings=train_embeddings,
        label1=train_gender_labels,      # Utility label (gender - what we want to preserve)
        label2=train_privacy_labels,     # Privacy labels (age + accent - what we want to remove)
    )
    
    val_dataset = TexShapeDataset(
        embeddings=val_embeddings,
        label1=val_gender_labels,        # Utility label (gender - what we want to preserve)
        label2=val_privacy_labels,       # Privacy labels (age + accent - what we want to remove)
    )
    
    return train_dataset, val_dataset