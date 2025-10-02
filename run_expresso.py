#!/usr/bin/env python3
"""
Script to run wavshape with Expresso dataset from FACodec embeddings.
"""

import os
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

import hydra
from omegaconf import DictConfig

# Import the main function from wavshape
from wavshape import main


@hydra.main(config_path="configs", config_name="config.yaml", version_base="1.2")
def run_expresso(config: DictConfig) -> None:
    """Run wavshape with Expresso dataset configuration."""
    
    # Override the dataset configuration to use Expresso
    config.dataset = {
        "dataset_name": "expresso",
        "dataset_loc": "../Plaachtaa/FAcodec/emov2"
    }
    
    # Run the main function
    main(config)


if __name__ == "__main__":
    run_expresso() 