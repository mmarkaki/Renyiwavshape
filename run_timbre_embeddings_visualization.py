#!/usr/bin/env python3
"""
Script to run timbre FACodec embeddings visualization with real data.
This script is designed to work with actual timbre FACodec embeddings.
"""

import torch
import logging
from pathlib import Path
from visualize_timbre_embeddings_comparison import TimbreEmbeddingVisualizer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Run timbre FACodec embeddings visualization with real data."""
    
    # Check if timbre FACodec embeddings exist
    facodec_path = Path("../Plaachtaa/FAcodec/emov2")
    embeddings_path = facodec_path / "facodec_embeddings.npy"
    emotion_labels_path = facodec_path / "emotion_labels.npy"
    speaker_labels_path = facodec_path / "speaker_labels.npy"
    
    if not all(path.exists() for path in [embeddings_path, emotion_labels_path, speaker_labels_path]):
        logger.error(f"Timbre FACodec embeddings not found at {facodec_path}")
        logger.info("Required files:")
        logger.info(f"  - {embeddings_path}")
        logger.info(f"  - {emotion_labels_path}")
        logger.info(f"  - {speaker_labels_path}")
        logger.info("Please ensure timbre FACodec embeddings are available at the specified paths.")
        logger.info("The script will fall back to synthetic data for testing.")
    else:
        logger.info("Found timbre FACodec embedding files!")
        logger.info(f"  - Embeddings: {embeddings_path}")
        logger.info(f"  - Emotion labels: {emotion_labels_path}")
        logger.info(f"  - Speaker labels: {speaker_labels_path}")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create visualizer
    visualizer = TimbreEmbeddingVisualizer(device)
    
    # Run visualization
    logger.info("Starting timbre FACodec embeddings visualization...")
    logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
    visualizer.run_visualization()
    
    logger.info("Timbre FACodec embeddings visualization completed successfully!")

if __name__ == "__main__":
    main()
