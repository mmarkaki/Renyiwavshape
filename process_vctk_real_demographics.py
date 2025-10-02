#!/usr/bin/env python3
"""
Process VCTK with REAL demographic data from the dataset.
VCTK includes actual speaker age and gender information.
"""

import os
import pandas as pd
import numpy as np
import torch
import whisper
from pathlib import Path
import logging
from typing import Tuple, List, Dict
import argparse
from tqdm import tqdm
import librosa

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_vctk_demographics(vctk_root_dir: str) -> Dict[str, Tuple[int, int]]:
    """
    Load real demographic data from VCTK dataset.
    VCTK includes speaker.txt with actual age and gender information.
    """
    logger.info("Loading VCTK demographic data...")
    
    vctk_path = Path(vctk_root_dir)
    speaker_file = vctk_path / "speaker-info.txt"
    
    demographics = {}
    
    if speaker_file.exists():
        logger.info(f"Found speaker info file: {speaker_file}")
        
        with open(speaker_file, 'r') as f:
            lines = f.readlines()
            
        # Skip header line
        for line in lines[1:]:
            parts = line.strip().split()
            if len(parts) >= 4:
                speaker_id = parts[0]
                age = int(parts[1])
                gender = 0 if parts[2] == 'M' else 1  # M=0, F=1
                accent = parts[3]  # Extract accent information
                demographics[speaker_id] = (age, gender, accent)
        
        logger.info(f"Loaded demographics for {len(demographics)} speakers")
    else:
        logger.warning(f"Speaker info file not found: {speaker_file}")
        logger.info("VCTK should include speaker-info.txt with real demographic data")
        return {}
    
    return demographics

def find_vctk_audio_files(vctk_root_dir: str) -> List[Tuple[str, str, str]]:
    """Find VCTK audio files."""
    logger.info(f"Searching for VCTK audio files in {vctk_root_dir}")
    
    audio_files = []
    vctk_path = Path(vctk_root_dir)
    wav_dir = vctk_path / "wavs"
    
    if not wav_dir.exists():
        logger.error(f"WAV directory not found: {wav_dir}")
        return []
    
    # Look for FLAC files in speaker directories
    flac_files = []
    for speaker_dir in wav_dir.glob("p???"):
        if speaker_dir.is_dir():
            flac_files.extend(speaker_dir.glob("*.flac"))
    
    logger.info(f"Found {len(flac_files)} FLAC audio files")
    
    # Load text data
    text_file = vctk_path / "txt" / "filelist.txt"
    text_data = {}
    
    if text_file.exists():
        with open(text_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    filename = parts[0]
                    text = ' '.join(parts[1:])
                    text_data[filename] = text
    
    for flac_file in flac_files:
        speaker_id = flac_file.parent.name  # Get speaker ID from directory name
        text = text_data.get(flac_file.stem, "")  # Use filename without extension
        audio_files.append((str(flac_file), speaker_id, text))
    
    return audio_files

def process_audio_with_whisper(audio_path: str, model: whisper.Whisper) -> np.ndarray:
    """Process audio file with Whisper."""
    try:
        audio, sample_rate = librosa.load(audio_path, sr=16000)
        audio_tensor = torch.from_numpy(audio).float()
        audio_tensor = whisper.pad_or_trim(audio_tensor)
        
        mel = whisper.log_mel_spectrogram(audio_tensor).to(model.device)
        
        with torch.no_grad():
            features = model.encoder(mel.unsqueeze(0))
            features = features.mean(dim=1).squeeze(0)
        
        return features.cpu().numpy()
    except Exception as e:
        logger.error(f"Error processing audio {audio_path}: {e}")
        return None

def extract_real_demographic_labels(audio_files: List[Tuple[str, str, str]], 
                                  demographics: Dict[str, Tuple[int, int, str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract REAL demographic labels from VCTK data."""
    logger.info("Extracting REAL demographic labels from VCTK data...")
    
    age_labels = []
    gender_labels = []
    accent_labels = []
    speaker_labels = []
    texts = []
    
    # Create accent mapping
    accent_mapping = {}
    accent_idx = 0
    
    for file_path, speaker_id, text in audio_files:
        if speaker_id in demographics:
            age, gender, accent = demographics[speaker_id]
            
            # Map accent to numeric label
            if accent not in accent_mapping:
                accent_mapping[accent] = accent_idx
                accent_idx += 1
            
            age_labels.append(age)
            gender_labels.append(gender)
            accent_labels.append(accent_mapping[accent])
            speaker_labels.append(speaker_id)
            texts.append(text)
        else:
            logger.warning(f"No demographic data for speaker {speaker_id}")
    
    age_labels = np.array(age_labels)
    gender_labels = np.array(gender_labels)
    accent_labels = np.array(accent_labels)
    speaker_labels = np.array(speaker_labels)
    
    logger.info(f"Extracted REAL demographics for {len(age_labels)} samples")
    logger.info(f"Age range: {age_labels.min()} - {age_labels.max()}")
    logger.info(f"Gender distribution: {np.bincount(gender_labels)}")
    logger.info(f"Accent distribution: {np.bincount(accent_labels)}")
    logger.info(f"Number of speakers: {len(np.unique(speaker_labels))}")
    logger.info(f"Number of accents: {len(accent_mapping)}")
    logger.info(f"Accent mapping: {accent_mapping}")
    
    return age_labels, gender_labels, accent_labels, speaker_labels, texts

def process_vctk_dataset(audio_files: List[Tuple[str, str, str]], 
                        demographics: Dict[str, Tuple[int, int, str]],
                        output_dir: Path, 
                        model_name: str = "base", 
                        max_samples: int = 1000) -> None:
    """Process VCTK dataset with real demographics."""
    logger.info(f"Processing VCTK dataset with REAL demographics using Whisper {model_name}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    model = whisper.load_model(model_name)
    
    # Extract REAL demographic labels
    age_labels, gender_labels, accent_labels, speaker_labels, texts = extract_real_demographic_labels(audio_files, demographics)
    
    # Process audio files with balanced sampling across speakers
    embeddings = []
    valid_indices = []
    
    # Group files by speaker
    speaker_files = {}
    for idx, (file_path, speaker_id, text) in enumerate(audio_files):
        if speaker_id in demographics:
            if speaker_id not in speaker_files:
                speaker_files[speaker_id] = []
            speaker_files[speaker_id].append((idx, file_path, text))
    
    logger.info(f"Found {len(speaker_files)} speakers with valid demographics")
    
    # Sample files from each speaker to get balanced representation
    samples_per_speaker = max(1, max_samples // len(speaker_files))
    total_samples = 0
    
    for speaker_id, files in speaker_files.items():
        if total_samples >= max_samples:
            break
            
        # Sample files from this speaker
        n_speaker_samples = min(samples_per_speaker, len(files), max_samples - total_samples)
        selected_files = files[:n_speaker_samples]  # Take first n files
        
        logger.info(f"Processing {n_speaker_samples} files from speaker {speaker_id}")
        
        for idx, file_path, text in selected_files:
            if total_samples >= max_samples:
                break
                
            try:
                features = process_audio_with_whisper(file_path, model)
                
                if features is not None:
                    embeddings.append(features)
                    valid_indices.append(idx)
                    total_samples += 1
                else:
                    logger.warning(f"Failed to process audio for sample {idx}")
                
            except Exception as e:
                logger.warning(f"Error processing sample {idx}: {e}")
                continue
    
    if not embeddings:
        logger.error("No valid audio files were processed!")
        return
    
    # Filter labels to match valid indices
    age_labels = age_labels[valid_indices]
    gender_labels = gender_labels[valid_indices]
    accent_labels = accent_labels[valid_indices]
    speaker_labels = speaker_labels[valid_indices]
    texts = [texts[i] for i in valid_indices]
    
    # Save data
    np.save(output_dir / "embeddings.npy", np.array(embeddings))
    np.save(output_dir / "age_labels.npy", age_labels)
    np.save(output_dir / "gender_labels.npy", gender_labels)
    np.save(output_dir / "accent_labels.npy", accent_labels)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    
    with open(output_dir / "texts.txt", 'w') as f:
        for text in texts:
            f.write(text + '\n')
    
    logger.info(f"Saved processed data to {output_dir}")
    logger.info(f"Embeddings shape: {np.array(embeddings).shape}")
    logger.info(f"Age labels shape: {age_labels.shape}")
    logger.info(f"Gender labels shape: {gender_labels.shape}")
    logger.info(f"Accent labels shape: {accent_labels.shape}")
    logger.info(f"Speaker labels shape: {speaker_labels.shape}")
    
    # Test embedding quality
    from scipy.stats import pearsonr
    
    logger.info("Testing REAL embedding quality...")
    for i in range(min(5, len(embeddings[0]))):
        corr_age, _ = pearsonr([emb[i] for emb in embeddings], age_labels)
        corr_gender, _ = pearsonr([emb[i] for emb in embeddings], gender_labels)
        logger.info(f"Dimension {i}: age_corr={corr_age:.4f}, gender_corr={corr_gender:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Process VCTK with REAL demographic data")
    parser.add_argument("--vctk_dir", type=str, required=True,
                       help="Path to the extracted VCTK dataset directory")
    parser.add_argument("--output_dir", type=str, default="./data/vctk_real_demographics", 
                       help="Output directory for processed data")
    parser.add_argument("--model_name", type=str, default="base",
                       choices=["tiny", "base", "small", "medium", "large"],
                       help="Whisper model name")
    parser.add_argument("--max_samples", type=int, default=2000,
                       help="Maximum number of samples to process")
    
    args = parser.parse_args()
    
    # Load REAL demographic data
    demographics = load_vctk_demographics(args.vctk_dir)
    
    if not demographics:
        logger.error("Could not load VCTK demographic data!")
        logger.info("Make sure VCTK-Corpus/speaker-info.txt exists")
        return
    
    # Find audio files
    audio_files = find_vctk_audio_files(args.vctk_dir)
    
    if not audio_files:
        logger.error("No VCTK audio files found!")
        return
    
    # Process dataset
    output_dir = Path(args.output_dir)
    process_vctk_dataset(audio_files, demographics, output_dir, args.model_name, args.max_samples)
    
    logger.info("VCTK processing with REAL demographics completed!")

if __name__ == "__main__":
    main()



