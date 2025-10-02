#!/usr/bin/env python3
"""
Process LibriSpeech audio data with Whisper to create meaningful embeddings.
This script downloads LibriSpeech dataset and extracts Whisper features from actual audio files.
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
import librosa
import soundfile as sf

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_librispeech_dataset() -> pd.DataFrame:
    """
    Download LibriSpeech dataset from Hugging Face.
    
    Returns:
        DataFrame containing the LibriSpeech data
    """
    logger.info("Downloading LibriSpeech dataset...")
    
    try:
        # Load the LibriSpeech dataset (train-clean-100 subset)
        dataset = load_dataset("librispeech_asr", "clean", split="train.100")
        
        # Convert to pandas DataFrame
        df = dataset.to_pandas()
        
        logger.info(f"Downloaded {len(df)} samples from LibriSpeech dataset")
        return df
        
    except Exception as e:
        logger.error(f"Error downloading LibriSpeech dataset: {e}")
        raise

def process_audio_with_whisper(audio_array: np.ndarray, sample_rate: int, 
                              model: whisper.Whisper) -> np.ndarray:
    """
    Process audio array with Whisper to extract features.
    
    Args:
        audio_array: Audio data as numpy array
        sample_rate: Sample rate of the audio
        model: Loaded Whisper model
    
    Returns:
        Whisper features as numpy array
    """
    try:
        # Whisper expects 16kHz sample rate
        if sample_rate != 16000:
            audio_array = librosa.resample(audio_array, orig_sr=sample_rate, target_sr=16000)
        
        # Convert to tensor and pad/trim
        audio_tensor = torch.from_numpy(audio_array).float()
        audio_tensor = whisper.pad_or_trim(audio_tensor)
        
        # Extract features using Whisper encoder
        mel = whisper.log_mel_spectrogram(audio_tensor).to(model.device)
        
        # Get encoder features (before the transformer layers)
        with torch.no_grad():
            features = model.encoder(mel.unsqueeze(0))
            # Take the mean over the time dimension to get a fixed-size representation
            features = features.mean(dim=1).squeeze(0)
        
        return features.cpu().numpy()
        
    except Exception as e:
        logger.error(f"Error processing audio: {e}")
        return None

def extract_demographic_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract demographic labels from LibriSpeech dataset.
    LibriSpeech has speaker information that we can use to create synthetic demographics.
    
    Args:
        df: DataFrame containing the LibriSpeech data
    
    Returns:
        Tuple of (age_labels, gender_labels, speaker_labels) as numpy arrays
    """
    logger.info("Extracting demographic labels from LibriSpeech dataset")
    
    # Extract speaker IDs
    speaker_ids = []
    for speaker in df['speaker_id']:
        speaker_ids.append(speaker)
    
    # Create age labels based on speaker ID (synthetic for demo)
    # In real scenario, you would have actual demographic data
    age_labels = []
    gender_labels = []
    
    for speaker in speaker_ids:
        # Create synthetic age based on speaker ID
        speaker_num = int(speaker)
        age = 20 + (speaker_num % 50)  # Ages 20-70
        age_labels.append(age)
        
        # Create synthetic gender based on speaker ID
        gender = speaker_num % 2  # 0 for male, 1 for female
        gender_labels.append(gender)
    
    # Convert to numpy arrays
    age_labels = np.array(age_labels)
    gender_labels = np.array(gender_labels)
    speaker_labels = np.array(speaker_ids)
    
    logger.info(f"Created labels for {len(age_labels)} samples")
    logger.info(f"Age range: {age_labels.min()} - {age_labels.max()}")
    logger.info(f"Gender distribution: {np.bincount(gender_labels)}")
    logger.info(f"Number of speakers: {len(np.unique(speaker_labels))}")
    
    return age_labels, gender_labels, speaker_labels

def process_librispeech_dataset(df: pd.DataFrame, output_dir: Path, 
                               model_name: str = "base", max_samples: int = 1000) -> None:
    """
    Process the LibriSpeech dataset and save embeddings and labels.
    
    Args:
        df: DataFrame containing the LibriSpeech data
        output_dir: Directory to save processed data
        model_name: Whisper model name to use
        max_samples: Maximum number of samples to process
    """
    logger.info(f"Processing LibriSpeech dataset with Whisper model: {model_name}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load Whisper model
    model = whisper.load_model(model_name)
    
    # Extract demographic labels
    age_labels, gender_labels, speaker_labels = extract_demographic_labels(df)
    
    # Process audio files and extract features
    embeddings = []
    valid_indices = []
    
    # Limit samples for faster processing
    n_samples = min(max_samples, len(df))
    
    for idx in tqdm(range(n_samples), desc="Processing audio files"):
        try:
            # Get audio data
            audio_data = df.iloc[idx]['audio']['array']
            sample_rate = df.iloc[idx]['audio']['sampling_rate']
            
            # Process with Whisper
            features = process_audio_with_whisper(audio_data, sample_rate, model)
            
            if features is not None:
                embeddings.append(features)
                valid_indices.append(idx)
            else:
                logger.warning(f"Failed to process audio for sample {idx}")
                
        except Exception as e:
            logger.warning(f"Error processing sample {idx}: {e}")
            continue
    
    if not embeddings:
        logger.error("No valid audio files were processed!")
        return
    
    # Convert to numpy arrays
    embeddings = np.array(embeddings)
    age_labels = age_labels[valid_indices]
    gender_labels = gender_labels[valid_indices]
    speaker_labels = speaker_labels[valid_indices]
    
    # Save embeddings and labels
    np.save(output_dir / "embeddings.npy", embeddings)
    np.save(output_dir / "age_labels.npy", age_labels)
    np.save(output_dir / "gender_labels.npy", gender_labels)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    
    logger.info(f"Saved processed data to {output_dir}")
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Age labels shape: {age_labels.shape}")
    logger.info(f"Gender labels shape: {gender_labels.shape}")
    logger.info(f"Speaker labels shape: {speaker_labels.shape}")
    
    # Test the embeddings quality
    from scipy.stats import pearsonr
    
    logger.info("Testing embedding quality...")
    for i in range(min(5, embeddings.shape[1])):
        corr_age, _ = pearsonr(embeddings[:, i], age_labels)
        corr_gender, _ = pearsonr(embeddings[:, i], gender_labels)
        logger.info(f"Dimension {i}: age_corr={corr_age:.4f}, gender_corr={corr_gender:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Process LibriSpeech audio data with Whisper")
    parser.add_argument("--output_dir", type=str, default="./data/librispeech_whisper", 
                       help="Output directory for processed data")
    parser.add_argument("--model_name", type=str, default="base",
                       choices=["tiny", "base", "small", "medium", "large"],
                       help="Whisper model name")
    parser.add_argument("--max_samples", type=int, default=1000,
                       help="Maximum number of samples to process")
    
    args = parser.parse_args()
    
    # Download dataset
    df = download_librispeech_dataset()
    
    # Process dataset
    output_dir = Path(args.output_dir)
    process_librispeech_dataset(df, output_dir, args.model_name, args.max_samples)
    
    logger.info("LibriSpeech dataset processing completed!")

if __name__ == "__main__":
    main()
