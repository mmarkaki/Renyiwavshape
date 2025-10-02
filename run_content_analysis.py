#!/usr/bin/env python3
"""
Run WavShape analysis on content embeddings.
"""

import subprocess
import sys
from pathlib import Path


def main():
    """Run WavShape with content dataset configuration."""
    
    # Check if content embeddings exist
    content_dir = Path("extracted_content_embeddings")
    if not content_dir.exists():
        print("Error: Content embeddings not found. Please run the content extraction first.")
        return
    
    # Check for required files
    required_files = [
        "facodec_content_embeddings.npy",
        "emotion_labels.npy", 
        "speaker_labels.npy"
    ]
    
    for file in required_files:
        if not (content_dir / file).exists():
            print(f"Error: Required file {file} not found in {content_dir}")
            return
    
    print("Content embeddings found. Running WavShape analysis...")
    
    # Run wavshape with content dataset
    cmd = [
        sys.executable, "wavshape.py",
        "dataset=content",
        "dataset.dataset_loc=extracted_content_embeddings",
        "encoder=content"
    ]
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("Content analysis completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error running content analysis: {e}")
        return


if __name__ == "__main__":
    main() 