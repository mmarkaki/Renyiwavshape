#!/usr/bin/env python3
"""
Test MI calculation with strongly correlated data.
"""

import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path
sys.path.append('.')

from mi_estimators_new import R_MINE_VAR_v2, MINE

def test_strong_correlation():
    """Test with strongly correlated data."""
    print("Testing with strongly correlated data...")
    
    torch.manual_seed(42)
    n_samples = 1000  # More samples
    x_dim = 10
    y_dim = 5
    
    # Create STRONGLY correlated data
    x = torch.randn(n_samples, x_dim)
    y = x[:, :y_dim] + 0.01 * torch.randn(n_samples, y_dim)  # Very small noise
    
    print(f"X shape: {x.shape}")
    print(f"Y shape: {y.shape}")
    print(f"Correlation between X[:,0] and Y[:,0]: {torch.corrcoef(torch.stack([x[:,0], y[:,0]]))[0,1]:.6f}")
    
    # Test MINE
    print("\n=== MINE ===")
    model_mine = MINE(x_dim=x_dim, y_dim=y_dim, hidden_size=128)
    
    # Train MINE for a few iterations
    optimizer = torch.optim.Adam(model_mine.parameters(), lr=0.001)
    for epoch in range(10):
        optimizer.zero_grad()
        mi = model_mine.mi_est(x, y)
        loss = -mi  # Maximize MI
        loss.backward()
        optimizer.step()
        if epoch % 2 == 0:
            print(f"Epoch {epoch}: MI = {mi.item():.6f}")
    
    with torch.no_grad():
        final_mi = model_mine.mi_est(x, y)
        print(f"Final MINE MI: {final_mi.item():.6f}")
    
    # Test R_MINE_VAR_v2
    print("\n=== R_MINE_VAR_v2 ===")
    model_renyi = R_MINE_VAR_v2(
        x_dim=x_dim,
        y_dim=y_dim,
        hidden_size=128,
        hidden_size_ext=64,
        beta_values=[1.0],  # Use single beta for simplicity
        var_flag=True
    )
    
    # Train R_MINE_VAR_v2 for a few iterations
    optimizer = torch.optim.Adam(model_renyi.parameters(), lr=0.001)
    for epoch in range(10):
        optimizer.zero_grad()
        mi, loss = model_renyi.mi_est(x, y, lambda_VR=0.1)
        loss = -mi  # Maximize MI
        loss.backward()
        optimizer.step()
        if epoch % 2 == 0:
            print(f"Epoch {epoch}: MI = {mi.item():.6f}, Loss = {loss.item():.6f}")
    
    with torch.no_grad():
        final_mi, final_loss = model_renyi.mi_est(x, y, lambda_VR=0.1)
        print(f"Final R_MINE_VAR_v2 MI: {final_mi.item():.6f}")

if __name__ == "__main__":
    test_strong_correlation()
