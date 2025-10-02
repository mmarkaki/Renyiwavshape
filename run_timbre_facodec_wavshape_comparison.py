#!/usr/bin/env python3
"""
Script to run timbre FACodec + WavShape comparison with real timbre FACodec embeddings.
This script is designed to work with actual timbre FACodec embeddings where:
- Speaker = Utility (what we want to preserve)
- Emotion = Privacy (what we want to protect)
"""

import torch
import logging
from pathlib import Path
from compare_timbre_facodec_wavshape_mine_vs_renyi import TimbreFACodecWavShapeComparison, TimbreFACodecWavShapeConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Run timbre FACodec + WavShape comparison with real timbre FACodec embeddings."""
    
    # Check if timbre FACodec embeddings exist
    facodec_path = Path("extracted_embeddings")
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
        logger.info("Real timbre FACodec embeddings are required.")
    else:
        logger.info("Found timbre FACodec embedding files!")
        logger.info(f"  - Embeddings: {embeddings_path}")
        logger.info(f"  - Emotion labels: {emotion_labels_path}")
        logger.info(f"  - Speaker labels: {speaker_labels_path}")
    
    # Configuration for real timbre FACodec embeddings
    config = TimbreFACodecWavShapeConfig(
        dataset_loc="extracted_embeddings",
        batch_size=16,  # Smaller batch size for real data
        mine_epochs=500,    # MINE convergence requirement
        renyi_epochs=1500,  # Renyi MINE v2 convergence requirement
        encoder_hidden_size=512,  # Larger encoder for real FACodec embeddings
        encoder_output_size=256,  # Larger output dimension
        mine_hidden_size=128,     # Larger MINE network
        beta_values=[0.1, 0.5, 1.0, 2.0, 5.0],  # More beta values
        lambda_VR=0.1
    )
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create comparison object
    comparison = TimbreFACodecWavShapeComparison(config, device)
    
    # Run comparison
    logger.info("Starting timbre FACodec + WavShape comparison...")
    logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
    results = comparison.run_comparison()
    
    # Print summary
    comparison.print_summary()
    
    # Plot results
    comparison.plot_comparison("real_timbre_facodec_wavshape_comparison.png")
    
    # Save results
    comparison.save_results("real_timbre_facodec_wavshape_results.json")
    
    logger.info("Real timbre FACodec + WavShape comparison completed successfully!")

if __name__ == "__main__":
    main()
