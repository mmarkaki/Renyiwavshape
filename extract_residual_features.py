#!/usr/bin/env python3
"""
Extract FACodec residual features from audio files.
"""

import os
import sys
import yaml
import torch
import torchaudio
import librosa
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json

# Add FACodec to path
sys.path.append('/home/mmarkaki/Plaachtaa/FAcodec')

from modules.commons import build_model, recursive_munch
from hf_utils import load_custom_model_from_hf

def load_facodec_model():
    """Load the pretrained FACodec model."""
    print("Loading FACodec model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model from HuggingFace
    ckpt_path, config_path = load_custom_model_from_hf("Plachta/FAcodec")
    model = build_model(recursive_munch(yaml.safe_load(open(config_path))['model_params']))
    
    # Load checkpoint
    ckpt_params = torch.load(ckpt_path, map_location="cpu")
    for key in ckpt_params:
        model[key].load_state_dict(ckpt_params[key])
    
    # Set to eval mode and move to device
    _ = [model[key].eval() for key in model]
    _ = [model[key].to(device) for key in model]
    
    print(f"Model loaded on {device}")
    return model, device

def extract_residual_features(audio_path, model, device):
    """Extract residual features from a single audio file."""
    try:
        # Load audio
        source_audio = librosa.load(audio_path, sr=16000)[0]
        source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
        
        # Extract features using FACodec
        with torch.no_grad():
            # Get all features from FACodec
            features = model['encoder'](source_audio)
            
            # FACodec returns: [content, timbre, prosody, residual]
            # Extract residual features (4th component)
            if len(features) >= 4:
                residual_features = features[3]  # residual features
            else:
                # If residual features are not available, use the last available features
                residual_features = features[-1]
            
            # Average over time dimension if needed
            if residual_features.dim() > 2:
                residual_features = residual_features.mean(dim=1)  # Average over time
            
            return residual_features.squeeze().cpu().numpy()
            
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def main():
    """Main function to extract residual features."""
    print("=== EXTRACTING FACODEC RESIDUAL FEATURES ===")
    
    # Load FACodec model
    model, device = load_facodec_model()
    
    # Find audio files (assuming VCTK structure)
    audio_dir = Path("../VCTK-Corpus/wavs")
    audio_files = list(audio_dir.glob("*.flac"))
    
    if not audio_files:
        print("No audio files found in VCTK directory")
        return
    
    print(f"Found {len(audio_files)} audio files")
    
    # Create output directory
    output_dir = Path("extracted_residual_embeddings")
    output_dir.mkdir(exist_ok=True)
    
    residual_embeddings = []
    speaker_labels = []
    emotion_labels = []
    
    # Extract residual features
    for audio_path in tqdm(audio_files, desc="Extracting residual features"):
        residual_features = extract_residual_features(audio_path, model, device)
        
        if residual_features is not None:
            residual_embeddings.append(residual_features)
            
            # Extract labels from filename
            filename = Path(audio_path).stem
            parts = filename.split('_')
            
            # Speaker ID (first part after p)
            speaker_id = int(parts[0][1:]) - 1  # Convert to 0-based indexing
            speaker_labels.append(speaker_id)
            
            # Emotion ID (second part)
            emotion_id = int(parts[1]) - 1  # Convert to 0-based indexing
            emotion_labels.append(emotion_id)
    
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
