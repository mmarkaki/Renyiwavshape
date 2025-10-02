#!/usr/bin/env python3
"""
Script to run FACodec + WavShape comparison with real FACodec embeddings.
This script is designed to work with actual FACodec embeddings from the Expresso dataset.
"""

import torch
import logging
from pathlib import Path
from compare_facodec_wavshape_mine_vs_renyi import FACodecWavShapeComparison, FACodecWavShapeConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Run FACodec + WavShape comparison with real FACodec embeddings."""
    
    # Check if FACodec embeddings exist
    facodec_path = Path("../Plaachtaa/FAcodec/emov2")
    if not facodec_path.exists():
        logger.error(f"FACodec embeddings not found at {facodec_path}")
        logger.info("Please ensure FACodec embeddings are available at the specified path.")
        logger.info("The script will fall back to synthetic data for testing.")
    
    # Configuration for real FACodec embeddings
    config = FACodecWavShapeConfig(
        dataset_loc="../Plaachtaa/FAcodec/emov2",
        batch_size=16,  # Smaller batch size for real data
        n_epochs=25,    # More epochs for real data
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
    comparison = FACodecWavShapeComparison(config, device)
    
    # Run comparison
    logger.info("Starting FACodec + WavShape comparison with real embeddings...")
    results = comparison.run_comparison()
    
    # Print summary
    comparison.print_summary()
    
    # Plot results
    comparison.plot_comparison("real_facodec_wavshape_comparison.png")
    
    # Save results
    comparison.save_results("real_facodec_wavshape_results.json")
    
    logger.info("Real FACodec + WavShape comparison completed successfully!")

if __name__ == "__main__":
    main()
