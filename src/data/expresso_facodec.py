import torch
import numpy as np
from pathlib import Path
from typing import Tuple
import json

from src.data.utils import TexShapeDataset


def load_expresso_facodec(
    data_loc: str,
    device: torch.device,
    st_model_name: str = "facodec",  # Not used for FACodec features
) -> Tuple[TexShapeDataset, TexShapeDataset]:
    """
    Load the Expresso FACodec dataset for training and validation.
    
    Args:
        data_loc: Path to the processed Expresso FACodec data
        device: Device to load tensors on
        st_model_name: Model name (not used for FACodec features)
    
    Returns:
        Tuple of (train_dataset, validation_dataset)
    """
    data_path = Path(data_loc)
    
    # Load the processed data
    timbre_embeddings = np.load(data_path / "timbre_embeddings.npy")
    speaker_labels = np.load(data_path / "speaker_labels.npy")
    emotion_labels = np.load(data_path / "emotion_labels.npy")
    
    # Load metadata
    with open(data_path / "processing_info.json", 'r') as f:
        processing_info = json.load(f)
    
    # Convert to torch tensors
    timbre_embeddings = torch.tensor(timbre_embeddings, dtype=torch.float32)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    
    print(f"Loaded {len(timbre_embeddings)} samples from Expresso FACodec")
    print(f"Timbre embeddings shape: {timbre_embeddings.shape}")
    print(f"Speaker labels: {torch.unique(speaker_labels)}")
    print(f"Emotion labels: {torch.unique(emotion_labels)}")
    print(f"Number of speakers: {len(torch.unique(speaker_labels))}")
    print(f"Number of emotions: {len(torch.unique(emotion_labels))}")
    
    # Split into train and validation (80/20 split)
    n_samples = len(timbre_embeddings)
    n_train = int(0.8 * n_samples)
    
    # Random permutation for splitting
    indices = torch.randperm(n_samples)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    # Create train dataset
    train_embeddings = timbre_embeddings[train_indices]
    train_speaker_labels = speaker_labels[train_indices]
    train_emotion_labels = emotion_labels[train_indices]
    
    # Create validation dataset
    val_embeddings = timbre_embeddings[val_indices]
    val_speaker_labels = speaker_labels[val_indices]
    val_emotion_labels = emotion_labels[val_indices]
    
    # For WavShape, we need to define which labels are utility (task-relevant) 
    # and which are privacy (sensitive attributes)
    # Speaker is the utility task, emotion is the privacy task
    
    # Convert labels to the format expected by WavShape
    # Utility: Speaker identification (what we want to preserve)
    # Privacy: Emotion classification (what we want to remove)
    
    train_dataset = TexShapeDataset(
        embeddings=train_embeddings,
        label1=train_speaker_labels,      # Utility label (speaker - what we want to preserve)
        label2=train_emotion_labels,      # Privacy label (emotion - what we want to remove)
    )
    
    val_dataset = TexShapeDataset(
        embeddings=val_embeddings,
        label1=val_speaker_labels,        # Utility label (speaker - what we want to preserve)
        label2=val_emotion_labels,        # Privacy label (emotion - what we want to remove)
    )
    
    return train_dataset, val_dataset
