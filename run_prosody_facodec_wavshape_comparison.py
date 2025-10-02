#!/usr/bin/env python3
"""
Run the prosody FACodec WavShape comparison between MINE and Renyi MINE v2.
"""

from compare_prosody_facodec_wavshape_mine_vs_renyi import ProsodyFACodecWavShapeComparison, ProsodyFACodecWavShapeConfig

def main():
    """Run the prosody FACodec WavShape comparison."""
    print("=== PROSODY FACODEC WAVSHAPE COMPARISON ===")
    print("Task: Emotion (Utility) vs Speaker (Privacy)")
    print("Features: FACodec Prosody Embeddings")
    print("Methods: MINE vs Renyi MINE v2")
    print()
    
    # Configuration
    config = ProsodyFACodecWavShapeConfig(
        mine_epochs=500,
        renyi_epochs=1500,
        batch_size=32,
        learning_rate=1e-3,
        beta=1.0,
        output_dir="prosody_facodec_comparison_results"
    )
    
    # Run comparison
    comparison = ProsodyFACodecWavShapeComparison(config)
    comparison.run_comparison()

if __name__ == "__main__":
    main()
