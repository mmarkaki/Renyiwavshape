#!/usr/bin/env python3
"""
Script to run wavshape with different datasets.
Usage: python run_with_dataset.py --dataset expresso
       python run_with_dataset.py --dataset mnli
"""

import argparse
import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

import hydra
from omegaconf import DictConfig

# Import the main function from wavshape
from wavshape import main


def run_with_dataset(dataset_name: str = "mnli") -> None:
    """Run wavshape with specified dataset configuration."""
    
    # Override the dataset configuration
    if dataset_name == "expresso":
        # Use Hydra to run with Expresso configuration
        import subprocess
        import sys
        
        cmd = [
            sys.executable, "wavshape.py",
            "dataset=expresso",
            "dataset.dataset_loc=../Plaachtaa/FAcodec/emov2"
        ]
        
        print(f"Running wavshape with {dataset_name} dataset...")
        print(f"Command: {' '.join(cmd)}")
        
        subprocess.run(cmd)
        
    elif dataset_name == "mnli":
        # Use Hydra to run with MNLI configuration
        import subprocess
        import sys
        
        cmd = [
            sys.executable, "wavshape.py",
            "dataset=mnli"
        ]
        
        print(f"Running wavshape with {dataset_name} dataset...")
        print(f"Command: {' '.join(cmd)}")
        
        subprocess.run(cmd)
    else:
        print(f"Unsupported dataset: {dataset_name}")
        print("Supported datasets: mnli, expresso")


if __name__ == "__main__":
    # Get dataset from command line arguments
    parser = argparse.ArgumentParser(description='Run wavshape with different datasets')
    parser.add_argument('--dataset', type=str, default='mnli', 
                       choices=['mnli', 'expresso'],
                       help='Dataset to use (mnli or expresso)')
    args = parser.parse_args()
    
    run_with_dataset(args.dataset)


if __name__ == "__main__":
    run_with_dataset() 