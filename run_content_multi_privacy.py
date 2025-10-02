#!/usr/bin/env python3
"""
Script to run WavShape training on content embeddings with multi-privacy setup.
This setup minimizes mutual information with both emotion and speaker labels (private)
without preserving any public information.
"""

import subprocess
import sys
import os

def run_content_multi_privacy():
    """Run wavshape_content_multi_privacy.py with multi-privacy configuration."""
    
    # Use Hydra to run with multi-privacy content configuration
    cmd = [
        sys.executable, "wavshape_content_multi_privacy.py",
        "dataset=content_multi_privacy",
        "dataset.dataset_loc=extracted_content_embeddings",
        "encoder=content"
    ]
    
    print("Running multi-privacy content analysis...")
    print(f"Command: {' '.join(cmd)}")
    
    subprocess.run(cmd)

if __name__ == "__main__":
    run_content_multi_privacy() 