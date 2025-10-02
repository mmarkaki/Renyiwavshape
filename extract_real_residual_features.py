#!/usr/bin/env python3
"""
Extract real FACodec residual features using the correct approach.
Based on the existing script in Plaachtaa/FAcodec/representations_extract_residual_Sam_Bea_Jenie.py
"""

import yaml
import torch
import torchaudio
import librosa
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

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
        try:
            model[key].load_state_dict(ckpt_params[key], strict=True)
        except RuntimeError as e:
            print(f"Warning: Could not load {key} with strict=True, trying strict=False...")
            model[key].load_state_dict(ckpt_params[key], strict=False)
    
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
            # Get encoder output
            z = model['encoder'](source_audio[None, ...].to(device).float())
            
            # Get quantized features and residual
            z, quantized, _, _, timbre, codes, residual_feature = model['quantizer'](
                z, source_audio[None, ...].to(device).float(), return_codes=True
            )
            
            print(f"residual_feature shape: {residual_feature.shape}")
            print(f"residual_feature dtype: {residual_feature.dtype}")
            
            # Ensure residual_feature is float
            if residual_feature.dtype not in (torch.float32, torch.float64, torch.float16):
                residual_feature = residual_feature.float()
            
            # Take mean over time (last dimension)
            residual_mean = residual_feature.mean(dim=-1).squeeze(0)  # shape: (20,)
            print(f"residual_mean shape: {residual_mean.shape}")
            
            # Flatten to 1D
            flat = residual_mean.cpu().numpy().flatten()
            print(f"flat shape: {flat.shape}")
            
            return flat
            
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def main():
    """Main function to extract residual features."""
    print("=== EXTRACTING REAL FACODEC RESIDUAL FEATURES ===")
    
    # Load FACodec model
    model, device = load_facodec_model()
    
    # Set up data directory (Expresso dataset)
    data_dir = Path("../../Plaachtaa/FAcodec/emov2")
    
    # Create output directory
    output_dir = Path("extracted_residual_embeddings")
    output_dir.mkdir(exist_ok=True)
    
    # Define speakers and emotions for Expresso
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
        residual_features = extract_residual_features(audio_path, model, device)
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
    print("Real residual feature extraction completed successfully!")

if __name__ == "__main__":
    main()
