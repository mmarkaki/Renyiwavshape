#!/usr/bin/env python3
"""
Debug script to check MI calculation and understand why values are negative.
"""

import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path
sys.path.append('.')

from mi_estimators_new import R_MINE_VAR_v2

def test_mi_calculation():
    """Test MI calculation with simple data."""
    print("Testing MI calculation...")
    
    # Create simple test data
    torch.manual_seed(42)
    n_samples = 100
    x_dim = 10
    y_dim = 5
    
    # Create correlated data (should have positive MI)
    x = torch.randn(n_samples, x_dim)
    y = x[:, :y_dim] + 0.1 * torch.randn(n_samples, y_dim)  # y is correlated with x
    
    print(f"X shape: {x.shape}")
    print(f"Y shape: {y.shape}")
    print(f"X mean: {x.mean():.4f}, std: {x.std():.4f}")
    print(f"Y mean: {y.mean():.4f}, std: {y.std():.4f}")
    
    # Create R_MINE_VAR_v2 model
    model = R_MINE_VAR_v2(
        x_dim=x_dim,
        y_dim=y_dim,
        hidden_size=64,
        hidden_size_ext=32,
        beta_values=[0.1, 0.5, 1.0, 2.0],
        var_flag=True
    )
    
    print(f"Model created with beta values: {model.beta}")
    
    # Test MI estimation
    with torch.no_grad():
        mi_estimate, loss = model.mi_est(x, y, lambda_VR=0.1)
        print(f"MI estimate: {mi_estimate.item():.6f}")
        print(f"Loss: {loss.item():.6f}")
    
    # Test with uncorrelated data (should have lower MI)
    y_uncorr = torch.randn(n_samples, y_dim)
    with torch.no_grad():
        mi_estimate_uncorr, loss_uncorr = model.mi_est(x, y_uncorr, lambda_VR=0.1)
        print(f"MI estimate (uncorrelated): {mi_estimate_uncorr.item():.6f}")
        print(f"Loss (uncorrelated): {loss_uncorr.item():.6f}")
    
    # Test with VCTK-like data
    print("\nTesting with VCTK-like data...")
    x_vctk = torch.randn(100, 512)  # Whisper embeddings
    y_vctk = torch.randint(0, 2, (100, 1)).float()  # Gender labels
    
    model_vctk = R_MINE_VAR_v2(
        x_dim=512,
        y_dim=1,
        hidden_size=128,
        hidden_size_ext=64,
        beta_values=[0.1, 0.5, 1.0, 2.0],
        var_flag=True
    )
    
    with torch.no_grad():
        mi_vctk, loss_vctk = model_vctk.mi_est(x_vctk, y_vctk, lambda_VR=0.1)
        print(f"MI estimate (VCTK-like): {mi_vctk.item():.6f}")
        print(f"Loss (VCTK-like): {loss_vctk.item():.6f}")

if __name__ == "__main__":
    test_mi_calculation()
