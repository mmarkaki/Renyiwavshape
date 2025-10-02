#!/usr/bin/env python3
"""
Process Expresso dataset with FACodec embeddings for timbre analysis.
Utility: Speaker identification
Privacy: Emotion classification
"""

import os
import logging
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
from tqdm import tqdm
import random

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_expresso_metadata(expresso_root: str) -> Dict[str, Dict]:
    """
    Load Expresso dataset metadata.
    Expected structure:
    expresso_root/
    ├── audio/
    │   ├── speaker_001/
    │   │   ├── emotion_01/
    │   │   │   ├── utterance_001.wav
    │   │   │   └── ...
    │   │   └── ...
    │   └── ...
    └── metadata.json (optional)
    """
    expresso_path = Path(expresso_root)
    metadata = {}
    
    if (expresso_path / "metadata.json").exists():
        with open(expresso_path / "metadata.json", 'r') as f:
            metadata = json.load(f)
    else:
        # Generate metadata from directory structure
        logger.info("Generating metadata from directory structure...")
        audio_dir = expresso_path / "audio"
        
        if not audio_dir.exists():
            logger.error(f"Audio directory not found: {audio_dir}")
            return {}
        
        for speaker_dir in audio_dir.iterdir():
            if speaker_dir.is_dir():
                speaker_id = speaker_dir.name
                metadata[speaker_id] = {}
                
                for emotion_dir in speaker_dir.iterdir():
                    if emotion_dir.is_dir():
                        emotion_id = emotion_dir.name
                        audio_files = list(emotion_dir.glob("*.wav"))
                        metadata[speaker_id][emotion_id] = [str(f) for f in audio_files]
    
    logger.info(f"Loaded metadata for {len(metadata)} speakers")
    return metadata

def extract_facodec_embeddings(audio_file: str, model_name: str = "facodec") -> Optional[np.ndarray]:
    """
    Extract FACodec embeddings from audio file.
    This is a placeholder - you'll need to implement actual FACodec extraction.
    """
    try:
        # Placeholder for FACodec extraction
        # In practice, you would load the FACodec model and extract timbre embeddings
        # For now, we'll create dummy embeddings with the expected structure
        
        # FACodec typically produces embeddings for different aspects:
        # - timbre: [batch, timbre_dim]
        # - prosody: [batch, prosody_dim] 
        # - content: [batch, content_dim]
        # - residual: [batch, residual_dim]
        
        # For this comparison, we'll focus on timbre embeddings
        timbre_dim = 256  # Typical FACodec timbre dimension
        
        # Create dummy timbre embeddings (replace with actual FACodec extraction)
        timbre_embeddings = np.random.randn(timbre_dim).astype(np.float32)
        
        return timbre_embeddings
        
    except Exception as e:
        logger.warning(f"Failed to extract FACodec embeddings from {audio_file}: {e}")
        return None

def create_speaker_emotion_labels(metadata: Dict[str, Dict]) -> Tuple[List[str], List[str], List[str]]:
    """
    Create speaker and emotion labels from metadata.
    """
    audio_files = []
    speaker_labels = []
    emotion_labels = []
    
    # Create mapping for speaker IDs
    speaker_ids = sorted(metadata.keys())
    speaker_to_idx = {speaker_id: idx for idx, speaker_id in enumerate(speaker_ids)}
    
    # Create mapping for emotion IDs
    all_emotions = set()
    for speaker_data in metadata.values():
        all_emotions.update(speaker_data.keys())
    emotion_ids = sorted(list(all_emotions))
    emotion_to_idx = {emotion_id: idx for idx, emotion_id in enumerate(emotion_ids)}
    
    logger.info(f"Found {len(speaker_ids)} speakers: {speaker_ids}")
    logger.info(f"Found {len(emotion_ids)} emotions: {emotion_ids}")
    
    for speaker_id, speaker_data in metadata.items():
        for emotion_id, files in speaker_data.items():
            for audio_file in files:
                audio_files.append(audio_file)
                speaker_labels.append(speaker_to_idx[speaker_id])
                emotion_labels.append(emotion_to_idx[emotion_id])
    
    return audio_files, speaker_labels, emotion_labels, speaker_ids, emotion_ids

def process_expresso_dataset(expresso_root: str, output_dir: str, max_samples: int = 2000) -> None:
    """
    Process Expresso dataset with FACodec embeddings.
    """
    logger.info(f"Processing Expresso dataset from {expresso_root}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata = load_expresso_metadata(expresso_root)
    if not metadata:
        logger.error("No metadata found!")
        return
    
    # Create labels
    audio_files, speaker_labels, emotion_labels, speaker_ids, emotion_ids = create_speaker_emotion_labels(metadata)
    
    logger.info(f"Found {len(audio_files)} audio files")
    logger.info(f"Speaker distribution: {np.bincount(speaker_labels)}")
    logger.info(f"Emotion distribution: {np.bincount(emotion_labels)}")
    
    # Sample data if we have too many files
    if len(audio_files) > max_samples:
        logger.info(f"Sampling {max_samples} files from {len(audio_files)} total")
        indices = random.sample(range(len(audio_files)), max_samples)
        audio_files = [audio_files[i] for i in indices]
        speaker_labels = [speaker_labels[i] for i in indices]
        emotion_labels = [emotion_labels[i] for i in indices]
    
    # Extract FACodec embeddings
    logger.info("Extracting FACodec timbre embeddings...")
    timbre_embeddings = []
    valid_indices = []
    
    for i, audio_file in enumerate(tqdm(audio_files, desc="Processing audio files")):
        timbre_emb = extract_facodec_embeddings(audio_file)
        if timbre_emb is not None:
            timbre_embeddings.append(timbre_emb)
            valid_indices.append(i)
        else:
            logger.warning(f"Failed to process {audio_file}")
    
    if not timbre_embeddings:
        logger.error("No valid embeddings extracted!")
        return
    
    # Filter labels to match valid indices
    valid_speaker_labels = [speaker_labels[i] for i in valid_indices]
    valid_emotion_labels = [emotion_labels[i] for i in valid_indices]
    
    # Convert to numpy arrays
    timbre_embeddings = np.array(timbre_embeddings)
    speaker_labels = np.array(valid_speaker_labels)
    emotion_labels = np.array(valid_emotion_labels)
    
    logger.info(f"Successfully processed {len(timbre_embeddings)} samples")
    logger.info(f"Timbre embeddings shape: {timbre_embeddings.shape}")
    logger.info(f"Speaker labels shape: {speaker_labels.shape}")
    logger.info(f"Emotion labels shape: {emotion_labels.shape}")
    
    # Save processed data
    np.save(output_path / "timbre_embeddings.npy", timbre_embeddings)
    np.save(output_path / "speaker_labels.npy", speaker_labels)
    np.save(output_path / "emotion_labels.npy", emotion_labels)
    
    # Save metadata
    with open(output_path / "speaker_ids.txt", 'w') as f:
        for speaker_id in speaker_ids:
            f.write(f"{speaker_id}\n")
    
    with open(output_path / "emotion_ids.txt", 'w') as f:
        for emotion_id in emotion_ids:
            f.write(f"{emotion_id}\n")
    
    # Save processing info
    processing_info = {
        "dataset": "Expresso",
        "embedding_type": "FACodec_timbre",
        "num_samples": len(timbre_embeddings),
        "embedding_dim": timbre_embeddings.shape[1],
        "num_speakers": len(speaker_ids),
        "num_emotions": len(emotion_ids),
        "speaker_ids": speaker_ids,
        "emotion_ids": emotion_ids
    }
    
    with open(output_path / "processing_info.json", 'w') as f:
        json.dump(processing_info, f, indent=2)
    
    logger.info(f"Processed data saved to {output_path}")
    logger.info("Expresso dataset processing completed!")

def main():
    """Main processing function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Process Expresso dataset with FACodec embeddings")
    parser.add_argument("--expresso_root", type=str, required=True,
                       help="Path to Expresso dataset root directory")
    parser.add_argument("--output_dir", type=str, default="data/expresso_facodec",
                       help="Output directory for processed data")
    parser.add_argument("--max_samples", type=int, default=2000,
                       help="Maximum number of samples to process")
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    process_expresso_dataset(
        expresso_root=args.expresso_root,
        output_dir=args.output_dir,
        max_samples=args.max_samples
    )

if __name__ == "__main__":
    main()
