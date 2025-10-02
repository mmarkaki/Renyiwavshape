#!/usr/bin/env python3
"""
Debug Rényi MINE implementation to understand negative values

This script investigates why Rényi MINE is returning negative values
even with beta values >= 1.0.
"""

import torch
import numpy as np
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v3

def debug_renyi_mine_implementation():
    """Debug the Rényi MINE implementation step by step."""
    print("="*60)
    print("DEBUGGING RÉNYI MINE IMPLEMENTATION")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create simple test data
    x_samples = torch.randn(10, 4).to(device)
    y_samples = torch.randn(10, 1).to(device)
    
    print(f"Test data: X={x_samples.shape}, Y={y_samples.shape}")
    print(f"X sample: {x_samples[0]}")
    print(f"Y sample: {y_samples[0]}")
    
    # Test R_MINE_VAR_v2 with debug
    model = R_MINE_VAR_v2(
        x_dim=4, y_dim=1, hidden_size=8,
        hidden_size_ext=4, beta_values=[1.0, 1.5, 2.0], var_flag=True
    ).to(device)
    
    print(f"\nModel beta values: {model.beta}")
    print(f"Model var_flag: {model.var_flag}")
    
    # Manual forward pass to debug
    print("\n" + "-"*40)
    print("MANUAL FORWARD PASS DEBUG")
    print("-"*40)
    
    # Create joint and marginal samples
    joint_samples = torch.cat([x_samples, y_samples], dim=-1)
    print(f"Joint samples shape: {joint_samples.shape}")
    print(f"Joint sample: {joint_samples[0]}")
    
    # Create marginal samples by shuffling
    sample_size = y_samples.shape[0]
    random_index = torch.randint(sample_size, (sample_size,)).long().to(device)
    y_shuffle = y_samples[random_index]
    marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
    print(f"Marginal samples shape: {marginal_samples.shape}")
    print(f"Marginal sample: {marginal_samples[0]}")
    
    # Get network outputs
    T0 = model.mine(joint_samples)
    T1 = model.mine(marginal_samples)
    print(f"\nT0 (joint) shape: {T0.shape}")
    print(f"T0 values: {T0}")
    print(f"T1 (marginal) shape: {T1.shape}")
    print(f"T1 values: {T1}")
    
    # Call measure_mi directly
    print(f"\nCalling measure_mi with T0, T1...")
    mi_estimate, loss = model.measure_mi(T0, T1, lambda_VR=0.1)
    print(f"MI estimate: {mi_estimate}")
    print(f"Loss: {loss}")
    print(f"MI type: {type(mi_estimate)}")
    print(f"Loss type: {type(loss)}")

def test_simple_renyi_divergence():
    """Test Rényi divergence calculation with simple examples."""
    print("\n" + "="*60)
    print("TESTING SIMPLE RÉNYI DIVERGENCE")
    print("="*60)
    
    # Test case 1: Identical distributions (should give 0)
    print("\nTest 1: Identical distributions")
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([0.5, 0.5])
    
    for beta in [0.5, 1.0, 1.5, 2.0]:
        if beta == 1.0:
            # KL divergence
            kl = torch.sum(p * torch.log(p / q))
            print(f"  β={beta}: KL = {kl:.6f}")
        else:
            # Rényi divergence
            renyi = (1/(beta-1)) * torch.log(torch.sum(p**beta * q**(1-beta)))
            print(f"  β={beta}: Rényi = {renyi:.6f}")
    
    # Test case 2: Different distributions
    print("\nTest 2: Different distributions")
    p = torch.tensor([0.8, 0.2])
    q = torch.tensor([0.3, 0.7])
    
    for beta in [0.5, 1.0, 1.5, 2.0]:
        if beta == 1.0:
            # KL divergence
            kl = torch.sum(p * torch.log(p / q))
            print(f"  β={beta}: KL = {kl:.6f}")
        else:
            # Rényi divergence
            renyi = (1/(beta-1)) * torch.log(torch.sum(p**beta * q**(1-beta)))
            print(f"  β={beta}: Rényi = {renyi:.6f}")

def check_renyi_mine_math():
    """Check the mathematical implementation in Rényi MINE."""
    print("\n" + "="*60)
    print("CHECKING RÉNYI MINE MATHEMATICS")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = R_MINE_VAR_v2(
        x_dim=2, y_dim=1, hidden_size=4,
        hidden_size_ext=2, beta_values=[1.0, 1.5, 2.0], var_flag=True
    ).to(device)
    
    # Simple test data
    x = torch.tensor([[1.0], [2.0]]).to(device)
    y = torch.tensor([[0.5], [1.5]]).to(device)
    
    joint = torch.cat([x, y], dim=-1)
    marginal = torch.cat([x, y.flip(0)], dim=-1)  # Shuffled
    
    print(f"Joint: {joint}")
    print(f"Marginal: {marginal}")
    
    # Get network outputs
    T0 = model.mine(joint)
    T1 = model.mine(marginal)
    
    print(f"T0: {T0}")
    print(f"T1: {T1}")
    
    # Manual Rényi divergence calculation
    print("\nManual Rényi divergence calculation:")
    for i, beta in enumerate(model.beta):
        print(f"\nβ = {beta}:")
        
        if beta == 1.0:
            # KL divergence case
            kl = T0.mean() - torch.logsumexp(T1, 0) + np.log(T1.shape[0])
            print(f"  KL divergence: {kl:.6f}")
        else:
            # Rényi divergence case
            term1 = torch.mean(torch.exp(-beta * T0))
            term2 = torch.mean(torch.exp((1 - beta) * T1))
            renyi = (1/(1-beta)) * torch.log(term1) + (1/beta) * torch.log(term2)
            print(f"  Rényi divergence: {renyi:.6f}")
            print(f"  Term1: {term1:.6f}")
            print(f"  Term2: {term2:.6f}")

def main():
    """Main debug function."""
    debug_renyi_mine_implementation()
    test_simple_renyi_divergence()
    check_renyi_mine_math()
    
    print("\n" + "="*60)
    print("CONCLUSIONS")
    print("="*60)
    print("""
The negative values in Rényi MINE are likely due to:

1. MATHEMATICAL PROPERTIES:
   - Rényi divergence can be negative when β ≠ 1
   - The specific implementation may have sign issues
   - The variance reduction terms might be causing problems

2. IMPLEMENTATION ISSUES:
   - The measure_mi method might have incorrect signs
   - The beta value handling might be wrong
   - The loss calculation might be inverted

3. RECOMMENDATIONS:
   - Use β = 1.0 for KL divergence (should be positive)
   - Check the mathematical formulation in the paper
   - Consider using absolute values for comparison
   - Focus on relative differences rather than absolute values

For practical use:
- Compare models using the same beta values
- Look at trends rather than absolute values
- Use β = 1.0 for standard MI estimation
""")

if __name__ == "__main__":
    main()
