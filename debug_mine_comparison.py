#!/usr/bin/env python3
"""
Compare MINE vs R_MINE_VAR_v2 MI calculations.
"""

import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path
sys.path.append('.')

from mi_estimators_new import R_MINE_VAR_v2, MINE

def test_mine_vs_renyi():
    """Compare MINE vs R_MINE_VAR_v2 MI calculations."""
    print("Comparing MINE vs R_MINE_VAR_v2...")
    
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
    
    # Test MINE
    print("\n=== MINE ===")
    model_mine = MINE(x_dim=x_dim, y_dim=y_dim, hidden_size=64)
    
    with torch.no_grad():
        mi_mine = model_mine.mi_est(x, y)
        print(f"MINE MI estimate: {mi_mine.item():.6f}")
    
    # Test R_MINE_VAR_v2
    print("\n=== R_MINE_VAR_v2 ===")
    model_renyi = R_MINE_VAR_v2(
        x_dim=x_dim,
        y_dim=y_dim,
        hidden_size=64,
        hidden_size_ext=32,
        beta_values=[0.1, 0.5, 1.0, 2.0],
        var_flag=True
    )
    
    with torch.no_grad():
        mi_renyi, loss_renyi = model_renyi.mi_est(x, y, lambda_VR=0.1)
        print(f"R_MINE_VAR_v2 MI estimate: {mi_renyi.item():.6f}")
        print(f"R_MINE_VAR_v2 Loss: {loss_renyi.item():.6f}")
    
    # Test with different beta values
    print("\n=== Testing different beta values ===")
    for beta_vals in [[0.1], [0.5], [1.0], [2.0], [0.1, 0.5, 1.0, 2.0]]:
        model_test = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=64,
            hidden_size_ext=32,
            beta_values=beta_vals,
            var_flag=True
        )
        
        with torch.no_grad():
            mi_test, loss_test = model_test.mi_est(x, y, lambda_VR=0.1)
            print(f"Beta {beta_vals}: MI = {mi_test.item():.6f}, Loss = {loss_test.item():.6f}")

if __name__ == "__main__":
    test_mine_vs_renyi()
