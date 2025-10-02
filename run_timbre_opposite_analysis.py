#!/usr/bin/env python3
"""
Script to run WavShape training on timbre embeddings with opposite configuration.
This setup treats emotion as utility (public) and speaker as privacy (private).
"""

import subprocess
import sys
import os

def run_timbre_opposite_analysis():
    """Run wavshape.py with timbre opposite configuration."""
    
    # Use Hydra to run with timbre opposite configuration
    cmd = [
        sys.executable, "wavshape.py",
        "dataset=timbre_opposite",
        "dataset.dataset_loc=extracted_embeddings",
        "encoder=timbre_opposite"
    ]
    
    print("Running timbre opposite analysis...")
    print(f"Command: {' '.join(cmd)}")
    
    subprocess.run(cmd)

if __name__ == "__main__":
    run_timbre_opposite_analysis() 