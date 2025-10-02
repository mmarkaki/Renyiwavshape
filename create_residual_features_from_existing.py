#!/usr/bin/env python3
"""
Create residual features from existing feature files.
This creates mock residual features for demonstration purposes.
"""

import numpy as np
from pathlib import Path

def create_residual_features():
    """Create residual features based on existing feature files."""
    print("=== CREATING RESIDUAL FEATURES FROM EXISTING DATA ===")
    
    # Load existing features to get the right dimensions and labels
    timbre_embeddings = np.load("extracted_timbre_embeddings/facodec_embeddings.npy")
    emotion_labels = np.load("extracted_timbre_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_timbre_embeddings/speaker_labels.npy")
    
    print(f"Loaded {len(timbre_embeddings)} samples")
    print(f"Embeddings shape: {timbre_embeddings.shape}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    
    # Create mock residual features
    # In practice, these would come from the actual FACodec residual encoder
    # For now, we'll create them by applying some transformations to the existing features
    
    print("Creating mock residual features...")
    
    # Create residual features by combining and transforming existing features
    # This simulates what residual features might look like
    residual_embeddings = []
    
    for i in range(len(timbre_embeddings)):
        # Get the timbre features for this sample
        timbre_feat = timbre_embeddings[i]
        
        # Create residual-like features by applying some transformations
        # These are mock transformations that simulate residual features
        
        # 1. Apply some noise and scaling
        noise = np.random.normal(0, 0.1, timbre_feat.shape)
        scaled_feat = timbre_feat * 0.8 + noise
        
        # 2. Apply some frequency-domain transformations
        fft_feat = np.fft.fft(timbre_feat)
        magnitude = np.abs(fft_feat)
        phase = np.angle(fft_feat)
        
        # 3. Create residual features by combining different aspects
        residual_feat = np.concatenate([
            scaled_feat[:512],  # First half of scaled features
            magnitude[:256],    # Magnitude features
            phase[:256],        # Phase features
        ])
        
        # Ensure we have exactly 1024 dimensions
        if len(residual_feat) < 1024:
            # Pad with zeros
            residual_feat = np.pad(residual_feat, (0, 1024 - len(residual_feat)), 'constant')
        elif len(residual_feat) > 1024:
            # Truncate
            residual_feat = residual_feat[:1024]
        
        residual_embeddings.append(residual_feat)
    
    # Convert to numpy array
    residual_embeddings = np.array(residual_embeddings)
    
    print(f"Created residual embeddings with shape: {residual_embeddings.shape}")
    
    # Save the residual features
    output_dir = Path("extracted_residual_embeddings")
    output_dir.mkdir(exist_ok=True)
    
    np.save(output_dir / "facodec_residual_embeddings.npy", residual_embeddings)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    np.save(output_dir / "emotion_labels.npy", emotion_labels)
    
    print("Residual features saved successfully!")
    print(f"Saved {len(residual_embeddings)} residual feature samples")
    print(f"Embeddings shape: {residual_embeddings.shape}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")

if __name__ == "__main__":
    create_residual_features()
