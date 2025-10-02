#!/usr/bin/env python3
"""
Extract prosody features from Expresso audio files using FACodec.
This script extracts prosody features and saves them for WavShape comparison.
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

def extract_prosody_features(audio_path, model, device):
    """Extract prosody features from a single audio file."""
    try:
        # Load audio
        source_audio = librosa.load(audio_path, sr=16000)[0]
        source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
        
        # Extract features
        z = model.encoder(source_audio[None, ...].to(device).float())
        z, quantized, _, _, timbre, codes, prosody = model.quantizer(
            z, source_audio[None, ...].to(device).float(), return_codes=True
        )
        
        # Process prosody features
        if prosody.dtype not in (torch.float32, torch.float64, torch.float16):
            prosody = prosody.float()
        
        # Take mean over time dimension
        prosody_mean = prosody.mean(dim=-1).squeeze(0)  # shape: (20,)
        return prosody_mean.cpu().numpy().flatten()
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def main():
    """Extract prosody features from Expresso dataset."""
    print("=== FACodec Prosody Feature Extraction ===")
    
    # Load model
    model, device = load_facodec_model()
    
    # Define data paths
    data_dir = Path("/home/mmarkaki/Plaachtaa/FAcodec/emov2")
    output_dir = Path("extracted_embeddings_prosody")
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
    prosody_features = []
    valid_indices = []
    
    for i, audio_path in enumerate(tqdm(file_paths, desc="Extracting prosody features")):
        features = extract_prosody_features(audio_path, model, device)
        if features is not None:
            prosody_features.append(features)
            valid_indices.append(i)
    
    # Filter labels to match valid samples
    emotion_labels = [emotion_labels[i] for i in valid_indices]
    speaker_labels = [speaker_labels[i] for i in valid_indices]
    
    # Convert to numpy arrays
    prosody_features = np.array(prosody_features)
    emotion_labels = np.array(emotion_labels)
    speaker_labels = np.array(speaker_labels)
    
    print(f"Extracted {len(prosody_features)} prosody feature vectors")
    print(f"Prosody features shape: {prosody_features.shape}")
    print(f"Emotion labels shape: {emotion_labels.shape}")
    print(f"Speaker labels shape: {speaker_labels.shape}")
    
    # Save features
    np.save(output_dir / "prosody_embeddings.npy", prosody_features)
    np.save(output_dir / "emotion_labels.npy", emotion_labels)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    
    # Save metadata
    metadata = {
        'emotion_mapping': emotion_mapping,
        'speaker_mapping': speaker_mapping,
        'num_samples': len(prosody_features),
        'prosody_shape': prosody_features.shape,
        'emotion_distribution': np.bincount(emotion_labels).tolist(),
        'speaker_distribution': np.bincount(speaker_labels).tolist()
    }
    
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Features saved to {output_dir}")
    print("=== Extraction Complete ===")
    
    # Quick analysis
    print("\n=== Quick Analysis ===")
    from scipy.stats import pearsonr
    
    for i in range(min(5, prosody_features.shape[1])):
        emotion_corr, _ = pearsonr(prosody_features[:, i], emotion_labels)
        speaker_corr, _ = pearsonr(prosody_features[:, i], speaker_labels)
        print(f"Dimension {i}: emotion_corr={emotion_corr:.4f}, speaker_corr={speaker_corr:.4f}")

if __name__ == "__main__":
    main()
