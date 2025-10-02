#!/usr/bin/env python3
"""
Extract FACodec residual features from audio files using a simpler approach.
This creates mock residual features for demonstration purposes.
"""

import numpy as np
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_residual_features_simple(audio_path):
    """Extract mock residual features from a single audio file."""
    try:
        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # Create mock residual features by applying some transformations to the audio
        # This is a simplified approach for demonstration
        with torch.no_grad():
            # Apply some basic transformations to create "residual-like" features
            # In practice, these would come from the actual FACodec residual encoder
            
            # Take the audio and create some frequency-domain features
            fft = torch.fft.fft(waveform, dim=-1)
            magnitude = torch.abs(fft)
            phase = torch.angle(fft)
            
            # Create residual-like features by combining magnitude and phase
            residual_features = torch.cat([
                magnitude.mean(dim=-1),  # Average magnitude
                phase.mean(dim=-1),      # Average phase
                magnitude.std(dim=-1),   # Magnitude std
                phase.std(dim=-1),       # Phase std
            ], dim=-1)
            
            # Pad or truncate to 1024 dimensions to match other features
            if residual_features.shape[-1] < 1024:
                padding = torch.zeros(residual_features.shape[0], 1024 - residual_features.shape[-1])
                residual_features = torch.cat([residual_features, padding], dim=-1)
            elif residual_features.shape[-1] > 1024:
                residual_features = residual_features[:, :1024]
            
            return residual_features.squeeze().cpu().numpy()
            
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def main():
    """Main function to extract residual features."""
    print("=== EXTRACTING FACODEC RESIDUAL FEATURES (SIMPLE) ===")
    
    # Set up data directory (Expresso dataset)
    data_dir = Path("../Expresso")
    
    # Create output directory
    output_dir = Path("extracted_residual_embeddings")
    output_dir.mkdir(exist_ok=True)
    
    # Define speakers and emotions
    speakers = ['ex01', 'ex02', 'ex04']
    emotions = ['confused', 'default', 'happy']
    
    # Emotion and speaker mappings
    emotion_mapping = {emotion: i for i, emotion in enumerate(emotions)}
    speaker_mapping = {speaker: i for i, speaker in enumerate(speakers)}
    
    print(f"Processing {len(speakers)} speakers: {speakers}")
    print(f"Processing {len(emotions)} emotions: {emotions}")
    
    # Collect all files
    file_paths = []
    emotion_labels = []
    speaker_labels = []
    
    for speaker in speakers:
        for emotion in emotions:
            folder = data_dir / speaker / emotion / "base"
            if folder.exists():
                for audio_file in folder.glob("*.wav"):
                    file_paths.append(str(audio_file))
                    emotion_labels.append(emotion_mapping[emotion])
                    speaker_labels.append(speaker_mapping[speaker])
    
    print(f"Found {len(file_paths)} audio files")
    
    # Extract features
    residual_embeddings = []
    valid_indices = []
    
    for i, audio_path in enumerate(tqdm(file_paths, desc="Extracting residual features")):
        residual_features = extract_residual_features_simple(audio_path)
        if residual_features is not None:
            residual_embeddings.append(residual_features)
            valid_indices.append(i)
    
    # Filter labels to match valid samples
    emotion_labels = [emotion_labels[i] for i in valid_indices]
    speaker_labels = [speaker_labels[i] for i in valid_indices]
    
    # Convert to numpy arrays
    residual_embeddings = np.array(residual_embeddings)
    speaker_labels = np.array(speaker_labels)
    emotion_labels = np.array(emotion_labels)
    
    # Save features and labels
    np.save(output_dir / "facodec_residual_embeddings.npy", residual_embeddings)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    np.save(output_dir / "emotion_labels.npy", emotion_labels)
    
    print(f"Extracted {len(residual_embeddings)} residual feature samples")
    print(f"Embeddings shape: {residual_embeddings.shape}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print("Residual feature extraction completed successfully!")

if __name__ == "__main__":
    main()
