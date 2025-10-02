#!/usr/bin/env python3
"""
Process real Common Voice audio files and extract Whisper features.
This script downloads actual audio files and processes them with Whisper.
"""

import os
import pandas as pd
import numpy as np
import torch
import whisper
from pathlib import Path
from datasets import load_dataset
import logging
from typing import Tuple, List
import argparse
from tqdm import tqdm
import requests
import tarfile
import zipfile

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_common_voice_audio(split: str = "train", language: str = "en", 
                               max_samples: int = 10000) -> pd.DataFrame:
    """
    Download Common Voice dataset with actual audio files.
    
    Args:
        split: Dataset split ('train', 'validation', 'test')
        language: Language code (e.g., 'en' for English)
        max_samples: Maximum number of samples to process
    
    Returns:
        DataFrame containing the dataset
    """
    logger.info(f"Downloading Common Voice {split} split for language: {language}")
    
    try:
        # Load the dataset from Hugging Face
        dataset = load_dataset("mozilla-foundation/common_voice_11_0", language, split=split)
        
        # Convert to pandas DataFrame
        df = dataset.to_pandas()
        
        # Limit samples for faster processing
        if len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        
        logger.info(f"Downloaded {len(df)} samples from Common Voice {split} split")
        return df
        
    except Exception as e:
        logger.error(f"Error downloading Common Voice dataset: {e}")
        raise

def download_audio_file(audio_url: str, local_path: Path) -> bool:
    """
    Download a single audio file from URL.
    
    Args:
        audio_url: URL to the audio file
        local_path: Local path to save the file
    
    Returns:
        True if successful, False otherwise
    """
    try:
        response = requests.get(audio_url, timeout=30)
        response.raise_for_status()
        
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(local_path, 'wb') as f:
            f.write(response.content)
        
        return True
    except Exception as e:
        logger.warning(f"Failed to download {audio_url}: {e}")
        return False

def process_audio_with_whisper(audio_path: str, model: whisper.Whisper) -> np.ndarray:
    """
    Process audio file with Whisper to extract features.
    
    Args:
        audio_path: Path to the audio file
        model: Loaded Whisper model
    
    Returns:
        Whisper features as numpy array
    """
    try:
        # Load and process audio
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        
        # Extract features using Whisper encoder
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        
        # Get encoder features (before the transformer layers)
        with torch.no_grad():
            features = model.encoder(mel.unsqueeze(0))
            # Take the mean over the time dimension to get a fixed-size representation
            features = features.mean(dim=1).squeeze(0)
        
        return features.cpu().numpy()
        
    except Exception as e:
        logger.error(f"Error processing audio {audio_path}: {e}")
        return None

def prepare_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare age, gender, and accent labels from the Common Voice dataset.
    
    Args:
        df: DataFrame containing the Common Voice data
    
    Returns:
        Tuple of (age_labels, gender_labels, accent_labels) as numpy arrays
    """
    logger.info("Preparing labels from Common Voice dataset")
    
    # Create age labels (map age ranges to numeric values)
    age_mapping = {
        'teens': 0,
        'twenties': 1,
        'thirties': 2,
        'fourties': 3,
        'fifties': 4,
        'sixties': 5,
        'seventies': 6,
        'eighties': 7,
        'nineties': 8
    }
    
    # Create gender labels
    gender_mapping = {
        'male': 0,
        'female': 1,
        'other': 2
    }
    
    # Create accent labels (map to numeric values)
    accent_mapping = {
        'us': 0,
        'england': 1,
        'australia': 2,
        'canada': 3,
        'newzealand': 4,
        'wales': 5,
        'scotland': 6,
        'ireland': 7,
        'indian': 8,
        'southatlandtic': 9,
        'african': 10,
        'philippines': 11,
        'singapore': 12,
        'hongkong': 13,
        'malaysia': 14,
        'singlish': 15,
        'other': 16
    }
    
    # Process age labels
    age_labels = []
    for age in df['age']:
        if pd.isna(age) or age == '':
            age_labels.append(-1)  # Unknown age
        else:
            age_labels.append(age_mapping.get(age.lower(), -1))
    
    # Process gender labels
    gender_labels = []
    for gender in df['gender']:
        if pd.isna(gender) or gender == '':
            gender_labels.append(-1)  # Unknown gender
        else:
            gender_labels.append(gender_mapping.get(gender.lower(), -1))
    
    # Process accent labels
    accent_labels = []
    for accent in df['accent']:
        if pd.isna(accent) or accent == '':
            accent_labels.append(-1)  # Unknown accent
        else:
            accent_labels.append(accent_mapping.get(accent.lower(), -1))
    
    return np.array(age_labels), np.array(gender_labels), np.array(accent_labels)

def process_dataset_with_real_audio(df: pd.DataFrame, output_dir: Path, 
                                  model_name: str = "base", max_samples: int = 1000) -> None:
    """
    Process the Common Voice dataset with real audio files and save embeddings and labels.
    
    Args:
        df: DataFrame containing the Common Voice data
        output_dir: Directory to save processed data
        model_name: Whisper model name to use
        max_samples: Maximum number of samples to process
    """
    logger.info(f"Processing dataset with Whisper model: {model_name}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Whisper model
    model = whisper.load_model(model_name)
    
    # Prepare labels
    age_labels, gender_labels, accent_labels = prepare_labels(df)
    
    # Process audio files and extract features
    embeddings = []
    valid_indices = []
    audio_dir = output_dir / "audio_files"
    audio_dir.mkdir(exist_ok=True)
    
    # Limit samples for faster processing
    n_samples = min(max_samples, len(df))
    
    for idx in tqdm(range(n_samples), desc="Processing audio files"):
        row = df.iloc[idx]
        
        # Download audio file
        audio_filename = f"sample_{idx:06d}.mp3"
        audio_path = audio_dir / audio_filename
        
        # For Common Voice, we need to construct the URL
        # The audio files are typically available at a specific URL pattern
        # For now, let's use a placeholder approach
        audio_url = f"https://huggingface.co/datasets/mozilla-foundation/common_voice_11_0/resolve/main/en/clips/{row['path']}"
        
        # Try to download the audio file
        if download_audio_file(audio_url, audio_path):
            # Process with Whisper
            features = process_audio_with_whisper(str(audio_path), model)
            
            if features is not None:
                embeddings.append(features)
                valid_indices.append(idx)
            else:
                logger.warning(f"Failed to process audio for sample {idx}")
        else:
            logger.warning(f"Failed to download audio for sample {idx}")
    
    if not embeddings:
        logger.error("No valid audio files were processed!")
        return
    
    # Convert to numpy arrays
    embeddings = np.array(embeddings)
    age_labels = age_labels[valid_indices]
    gender_labels = gender_labels[valid_indices]
    accent_labels = accent_labels[valid_indices]
    
    # Save embeddings and labels
    np.save(output_dir / "embeddings.npy", embeddings)
    np.save(output_dir / "age_labels.npy", age_labels)
    np.save(output_dir / "gender_labels.npy", gender_labels)
    np.save(output_dir / "accent_labels.npy", accent_labels)
    
    logger.info(f"Saved processed data to {output_dir}")
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Age labels shape: {age_labels.shape}")
    logger.info(f"Gender labels shape: {gender_labels.shape}")
    logger.info(f"Accent labels shape: {accent_labels.shape}")

def main():
    parser = argparse.ArgumentParser(description="Process Common Voice dataset with real audio")
    parser.add_argument("--output_dir", type=str, default="./data/common_voice_real", 
                       help="Output directory for processed data")
    parser.add_argument("--split", type=str, default="train", 
                       choices=["train", "validation", "test"],
                       help="Dataset split to download")
    parser.add_argument("--language", type=str, default="en", 
                       help="Language code")
    parser.add_argument("--model_name", type=str, default="base",
                       choices=["tiny", "base", "small", "medium", "large"],
                       help="Whisper model name")
    parser.add_argument("--max_samples", type=int, default=1000,
                       help="Maximum number of samples to process")
    
    args = parser.parse_args()
    
    # Download dataset
    df = download_common_voice_audio(split=args.split, language=args.language, 
                                   max_samples=args.max_samples * 2)  # Download more to account for failures
    
    # Process dataset
    output_dir = Path(args.output_dir)
    process_dataset_with_real_audio(df, output_dir, args.model_name, args.max_samples)
    
    logger.info("Dataset processing completed!")

if __name__ == "__main__":
    main()
