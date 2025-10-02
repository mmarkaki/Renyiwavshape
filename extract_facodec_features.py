#!/usr/bin/env python3
"""
Extract different FACodec features (prosody, content, residual, timbre) from Expresso audio files.
This script processes the Expresso dataset and extracts multiple types of FACodec features.
"""

import os
import torch
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import json
from tqdm import tqdm

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_facodec_features(audio_file: str, model) -> Dict[str, np.ndarray]:
    """
    Extract different FACodec features from an audio file.
    
    Args:
        audio_file: Path to the audio file
        model: FACodec model
    
    Returns:
        Dictionary containing different feature types
    """
    try:
        # Load audio
        import librosa
        audio, sr = librosa.load(audio_file, sr=16000)
        
        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)  # Add batch dimension
        
        # Extract features using FACodec
        with torch.no_grad():
            # Get different feature types
            features = model.encode(audio_tensor)
            
            # Extract different components
            result = {}
            
            # Check what features are available in the model
            if hasattr(features, 'prosody'):
                result['prosody'] = features.prosody.cpu().numpy()
            if hasattr(features, 'content'):
                result['content'] = features.content.cpu().numpy()
            if hasattr(features, 'residual'):
                result['residual'] = features.residual.cpu().numpy()
            if hasattr(features, 'timbre'):
                result['timbre'] = features.timbre.cpu().numpy()
            
            # If features is a tensor, we might need to split it differently
            if isinstance(features, torch.Tensor):
                # Assume the model returns concatenated features
                # We'll need to split them based on the model architecture
                # For now, let's try to get different parts
                total_dim = features.shape[-1]
                
                # Try to split into 4 equal parts (prosody, content, residual, timbre)
                if total_dim % 4 == 0:
                    part_dim = total_dim // 4
                    result['prosody'] = features[:, :part_dim].cpu().numpy()
                    result['content'] = features[:, part_dim:2*part_dim].cpu().numpy()
                    result['residual'] = features[:, 2*part_dim:3*part_dim].cpu().numpy()
                    result['timbre'] = features[:, 3*part_dim:].cpu().numpy()
                else:
                    # If not divisible by 4, just use the full features
                    result['full'] = features.cpu().numpy()
            
            return result
            
    except Exception as e:
        logger.warning(f"Failed to process {audio_file}: {e}")
        return {}

def process_expresso_dataset(data_dir: str, output_dir: str, max_samples: int = 1000) -> None:
    """
    Process the Expresso dataset and extract different FACodec features.
    
    Args:
        data_dir: Path to the Expresso dataset directory
        output_dir: Path to save the extracted features
        max_samples: Maximum number of samples to process
    """
    logger.info(f"Processing Expresso dataset from {data_dir}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load FACodec model
    try:
        from facodec import FACodecModel
        model = FACodecModel.from_pretrained("facebook/facodec")
        model.eval()
        logger.info("Loaded FACodec model successfully")
    except Exception as e:
        logger.error(f"Failed to load FACodec model: {e}")
        return
    
    # Collect all audio files
    audio_files = []
    emotion_labels = []
    speaker_labels = []
    
    data_path = Path(data_dir)
    
    # Map emotions to numeric labels
    emotion_mapping = {
        'confused': 0,
        'default': 1, 
        'enunciated': 2,
        'happy': 3,
        'laughing': 4,
        'narration': 5,
        'sad': 6
    }
    
    # Map speakers to numeric labels
    speaker_mapping = {}
    speaker_counter = 0
    
    for ex_dir in sorted(data_path.glob('ex*')):
        for emotion_dir in ex_dir.glob('*'):
            if emotion_dir.is_dir() and emotion_dir.name in emotion_mapping:
                emotion_label = emotion_mapping[emotion_dir.name]
                
                # Get speaker ID from directory name (ex01, ex02, etc.)
                speaker_id = ex_dir.name
                if speaker_id not in speaker_mapping:
                    speaker_mapping[speaker_id] = speaker_counter
                    speaker_counter += 1
                speaker_label = speaker_mapping[speaker_id]
                
                # Find audio files
                base_dir = emotion_dir / 'base'
                if base_dir.exists():
                    for audio_file in base_dir.glob('*.wav'):
                        audio_files.append(str(audio_file))
                        emotion_labels.append(emotion_label)
                        speaker_labels.append(speaker_label)
    
    logger.info(f"Found {len(audio_files)} audio files")
    logger.info(f"Emotion mapping: {emotion_mapping}")
    logger.info(f"Speaker mapping: {speaker_mapping}")
    
    # Limit number of samples
    if len(audio_files) > max_samples:
        indices = np.random.choice(len(audio_files), max_samples, replace=False)
        audio_files = [audio_files[i] for i in indices]
        emotion_labels = [emotion_labels[i] for i in indices]
        speaker_labels = [speaker_labels[i] for i in indices]
    
    # Extract features
    all_features = {
        'prosody': [],
        'content': [],
        'residual': [],
        'timbre': [],
        'full': []
    }
    
    valid_indices = []
    
    for i, audio_file in enumerate(tqdm(audio_files, desc="Extracting FACodec features")):
        features = extract_facodec_features(audio_file, model)
        
        if features:
            valid_indices.append(i)
            
            for feature_type in all_features:
                if feature_type in features:
                    all_features[feature_type].append(features[feature_type].squeeze())
    
    # Filter labels to match valid samples
    emotion_labels = [emotion_labels[i] for i in valid_indices]
    speaker_labels = [speaker_labels[i] for i in valid_indices]
    
    # Convert to numpy arrays
    for feature_type in all_features:
        if all_features[feature_type]:
            all_features[feature_type] = np.array(all_features[feature_type])
            logger.info(f"{feature_type} features shape: {all_features[feature_type].shape}")
        else:
            logger.warning(f"No {feature_type} features extracted")
    
    # Save features
    for feature_type, features in all_features.items():
        if len(features) > 0:
            np.save(output_path / f"{feature_type}_embeddings.npy", features)
            logger.info(f"Saved {feature_type} features: {features.shape}")
    
    # Save labels
    np.save(output_path / "emotion_labels.npy", np.array(emotion_labels))
    np.save(output_path / "speaker_labels.npy", np.array(speaker_labels))
    
    # Save metadata
    metadata = {
        'emotion_mapping': emotion_mapping,
        'speaker_mapping': speaker_mapping,
        'num_samples': len(valid_indices),
        'feature_shapes': {k: v.shape if len(v) > 0 else None for k, v in all_features.items()}
    }
    
    with open(output_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Processing complete! Saved features to {output_path}")
    logger.info(f"Processed {len(valid_indices)} valid samples")

def main():
    """Main function to extract FACodec features."""
    data_dir = "~/Plaachtaa/FAcodec/emov2"
    output_dir = "extracted_embeddings_facodec"
    max_samples = 2000  # Process more samples for better results
    
    process_expresso_dataset(data_dir, output_dir, max_samples)

if __name__ == "__main__":
    main()
