#!/usr/bin/env python3
"""
Script to run WavShape training on prosody embeddings.
This setup treats emotion as utility (public) and speaker as privacy (private).
"""

import subprocess
import sys
import os

def run_prosody_analysis():
    """Run wavshape.py with prosody configuration."""
    
    # Use Hydra to run with prosody configuration
    cmd = [
        sys.executable, "wavshape.py",
        "dataset=prosody",
        "dataset.dataset_loc=extracted_prosody_embeddings",
        "encoder=prosody"
    ]
    
    print("Running prosody analysis...")
    print(f"Command: {' '.join(cmd)}")
    
    subprocess.run(cmd)

if __name__ == "__main__":
    run_prosody_analysis() 