#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from omegaconf import OmegaConf

def test_config():
    print("=== Configuration Test ===")
    
    # Check individual config files
    encoder_config = OmegaConf.load('configs/encoder/main.yaml')
    simulation_config = OmegaConf.load('configs/simulation/utility_privacy.yaml')
    
    print(f"Encoder out_dim: {encoder_config.encoder_model_params.out_dim}")
    print(f"Utility MINE in_dim: {simulation_config.mine.utility_stats_network_model_params.in_dim}")
    print(f"Privacy MINE in_dim: {simulation_config.mine.privacy_stats_network_model_params.in_dim}")
    
    # Test model creation
    from src.models.utils import create_mi_calculator_model
    
    utility_model = create_mi_calculator_model(
        model_name=simulation_config.mine.utility_stats_network_model_name,
        model_params=simulation_config.mine.utility_stats_network_model_params
    )
    
    print(f"Utility model first layer in_features: {utility_model.layers[0].in_features}")
    print(f"Expected: {simulation_config.mine.utility_stats_network_model_params.in_dim}")
    
    privacy_model = create_mi_calculator_model(
        model_name=simulation_config.mine.privacy_stats_network_model_name,
        model_params=simulation_config.mine.privacy_stats_network_model_params
    )
    
    print(f"Privacy model first layer in_features: {privacy_model.layers[0].in_features}")
    print(f"Expected: {simulation_config.mine.privacy_stats_network_model_params.in_dim}")
    
    # Check if there's a mismatch
    if utility_model.layers[0].in_features != simulation_config.mine.utility_stats_network_model_params.in_dim:
        print("❌ MISMATCH DETECTED!")
        print(f"Model has {utility_model.layers[0].in_features}, config specifies {simulation_config.mine.utility_stats_network_model_params.in_dim}")
    else:
        print("✅ Configuration matches model creation")

if __name__ == "__main__":
    test_config() 