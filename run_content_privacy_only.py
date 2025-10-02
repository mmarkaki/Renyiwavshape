#!/usr/bin/env python3
"""
Script to run WavShape training on content embeddings with privacy-only setup.
This setup only minimizes mutual information with emotion labels (private)
without preserving any public information.
"""

import subprocess
import sys
import os

def run_content_privacy_only():
    """Run wavshape_content.py with privacy-only configuration."""
    
    # Use Hydra to run with privacy-only content configuration
    cmd = [
        sys.executable, "wavshape_content.py",
        "dataset=content_privacy_only",
        "dataset.dataset_loc=extracted_content_embeddings",
        "encoder=content"
    ]
    
    print("Running privacy-only content analysis...")
    print(f"Command: {' '.join(cmd)}")
    
    subprocess.run(cmd)

if __name__ == "__main__":
    run_content_privacy_only() 