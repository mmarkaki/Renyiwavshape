#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from src.models.utils import create_mi_calculator_model
from omegaconf import OmegaConf

def debug_mine_creation():
    print("=== Debugging MINE Model Creation ===")
    
    # Load the configuration directly
    simulation_config = OmegaConf.load('configs/simulation/utility_privacy.yaml')
    
    print(f"Config structure:")
    print(f"  mine.utility_stats_network_model_name: {simulation_config.mine.utility_stats_network_model_name}")
    print(f"  mine.utility_stats_network_model_params: {simulation_config.mine.utility_stats_network_model_params}")
    
    # Test model creation step by step
    print(f"\nCreating utility MINE model...")
    print(f"  Model name: {simulation_config.mine.utility_stats_network_model_name}")
    print(f"  Model params: {simulation_config.mine.utility_stats_network_model_params}")
    
    utility_model = create_mi_calculator_model(
        model_name=simulation_config.mine.utility_stats_network_model_name,
        model_params=simulation_config.mine.utility_stats_network_model_params
    )
    
    print(f"  Created model first layer: {utility_model.layers[0]}")
    print(f"  in_features: {utility_model.layers[0].in_features}")
    print(f"  out_features: {utility_model.layers[0].out_features}")
    
    # Test with some dummy data
    encoder_output = torch.randn(10, 128)  # 10 samples, 128 dims (encoder output)
    label = torch.randn(10, 1)  # 10 samples, 1 dim (label)
    
    print(f"\nTesting with dummy data:")
    print(f"  Encoder output shape: {encoder_output.shape}")
    print(f"  Label shape: {label.shape}")
    
    # Concatenate as the MINE model expects
    combined = torch.cat([encoder_output, label], dim=1)
    print(f"  Combined shape: {combined.shape}")
    print(f"  Expected input dim: {combined.shape[1]}")
    
    # Test forward pass
    try:
        output = utility_model(encoder_output, label)
        print(f"  Forward pass successful, output shape: {output.shape}")
    except Exception as e:
        print(f"  Forward pass failed: {e}")
    
    # Now test with the actual dimensions from the error
    print(f"\nTesting with error dimensions:")
    encoder_output_old = torch.randn(5000, 64)  # 5000 samples, 64 dims (old encoder output)
    label_old = torch.randn(5000, 1)  # 5000 samples, 1 dim (label)
    
    print(f"  Encoder output shape: {encoder_output_old.shape}")
    print(f"  Label shape: {label_old.shape}")
    
    combined_old = torch.cat([encoder_output_old, label_old], dim=1)
    print(f"  Combined shape: {combined_old.shape}")
    print(f"  This would be the 65 dimensions mentioned in the error")
    
    # Create a model with the old dimensions
    old_model = create_mi_calculator_model(
        model_name="MINE_Model",
        model_params={"in_dim": 65, "hidden_dims": [64, 32]}
    )
    
    print(f"  Old model in_features: {old_model.layers[0].in_features}")
    
    # Test if this matches the error
    try:
        output_old = old_model(encoder_output_old, label_old)
        print(f"  Old model forward pass successful")
    except Exception as e:
        print(f"  Old model forward pass failed: {e}")

if __name__ == "__main__":
    debug_mine_creation() 