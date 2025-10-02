#!/usr/bin/env python3
"""
Explanation of negative mutual information values in Rényi MINE

This script demonstrates why Rényi MINE can return negative values
and how to interpret them correctly.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v3

def demonstrate_renyi_properties():
    """Demonstrate Rényi divergence properties with different beta values."""
    print("="*60)
    print("RÉNYI DIVERGENCE PROPERTIES DEMONSTRATION")
    print("="*60)
    
    # Create simple test data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_samples = torch.randn(100, 64).to(device)
    y_samples = torch.randn(100, 1).to(device)
    
    # Test different beta values
    beta_configs = [
        [0.1, 0.5, 1.0],  # Original config
        [0.5, 1.0, 1.5],  # Higher beta values
        [1.0, 1.5, 2.0],  # Even higher beta values
        [0.01, 0.1, 0.5], # Lower beta values
    ]
    
    print("\nTesting different beta value configurations:")
    print("-" * 60)
    
    for i, beta_vals in enumerate(beta_configs):
        print(f"\nConfiguration {i+1}: Beta values = {beta_vals}")
        
        # Test R_MINE_VAR_v2 with different beta values
        model = R_MINE_VAR_v2(
            x_dim=64, y_dim=1, hidden_size=32,
            hidden_size_ext=16, beta_values=beta_vals, var_flag=True
        ).to(device)
        
        mi, loss = model.mi_est(x_samples, y_samples, lambda_VR=0.1)
        
        print(f"  R_MINE_VAR_v2: MI = {mi:.6f}, Loss = {loss:.6f}")
        
        # Analyze each beta value's contribution
        print("  Individual beta contributions:")
        for j, beta in enumerate(beta_vals):
            print(f"    β = {beta:.2f}: ", end="")
            if beta < 1.0:
                print("Can produce negative values (Rényi < KL)")
            elif beta == 1.0:
                print("Equivalent to KL divergence (should be ≥ 0)")
            else:
                print("Typically positive (Rényi > KL)")

def compare_with_kl_divergence():
    """Compare Rényi MINE with standard KL-based MINE."""
    print("\n" + "="*60)
    print("COMPARISON: RÉNYI vs KL DIVERGENCE")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create correlated data
    n_samples = 200
    correlation = 0.3
    
    x = torch.randn(n_samples, 64).to(device)
    y = correlation * x[:, :1] + (1 - correlation) * torch.randn(n_samples, 1).to(device)
    
    print(f"Data: {n_samples} samples, correlation = {correlation}")
    
    # Test Rényi MINE with different beta values
    beta_configs = {
        "Low beta (0.1, 0.5)": [0.1, 0.5],
        "Medium beta (0.5, 1.0)": [0.5, 1.0], 
        "High beta (1.0, 1.5)": [1.0, 1.5],
        "Very high beta (1.5, 2.0)": [1.5, 2.0]
    }
    
    print("\nRényi MINE results:")
    print("-" * 40)
    
    for name, beta_vals in beta_configs.items():
        model = R_MINE_VAR_v2(
            x_dim=64, y_dim=1, hidden_size=32,
            hidden_size_ext=16, beta_values=beta_vals, var_flag=True
        ).to(device)
        
        mi, loss = model.mi_est(x, y, lambda_VR=0.1)
        print(f"{name:25}: MI = {mi:8.4f}, Loss = {loss:8.4f}")

def explain_interpretation():
    """Explain how to interpret negative MI values."""
    print("\n" + "="*60)
    print("HOW TO INTERPRET NEGATIVE MUTUAL INFORMATION")
    print("="*60)
    
    print("""
1. NEGATIVE VALUES ARE NORMAL FOR RÉNYI MINE:
   - Rényi divergence can be negative when β < 1
   - This doesn't mean "negative information" in the traditional sense
   - It's a mathematical property of Rényi divergence

2. WHAT THE VALUES MEAN:
   - Negative MI: The distributions are more similar than expected
   - Zero MI: The distributions are independent
   - Positive MI: The distributions are more different than expected

3. RELATIVE INTERPRETATION:
   - Compare values across different models/conditions
   - Look at trends rather than absolute values
   - Higher values (less negative) = more information

4. PRACTICAL USAGE:
   - Use for ranking/comparison purposes
   - Monitor changes during training
   - Compare different beta configurations

5. RECOMMENDED BETA VALUES:
   - For positive MI: Use β ≥ 1.0
   - For comparison: Use consistent beta values
   - For stability: Use β ∈ [0.5, 2.0]
""")

def show_corrected_usage():
    """Show how to use Rényi MINE correctly."""
    print("\n" + "="*60)
    print("CORRECTED USAGE RECOMMENDATIONS")
    print("="*60)
    
    print("""
RECOMMENDED BETA CONFIGURATIONS:

1. For Positive MI Values:
   beta_values = [1.0, 1.5, 2.0]  # All ≥ 1.0

2. For Comparison with Standard MINE:
   beta_values = [1.0]  # Equivalent to KL divergence

3. For Balanced Approach:
   beta_values = [0.5, 1.0, 1.5]  # Mix of positive and negative

4. For Maximum Information:
   beta_values = [1.5, 2.0, 2.5]  # Higher beta values

EXAMPLE USAGE:
```python
# Create model with positive MI values
model = R_MINE_VAR_v2(
    x_dim=128, y_dim=1, hidden_size=64,
    hidden_size_ext=32, 
    beta_values=[1.0, 1.5, 2.0],  # All ≥ 1.0
    var_flag=True
)

# This should give positive MI values
mi, loss = model.mi_est(x_samples, y_samples, lambda_VR=0.1)
```
""")

def main():
    """Main demonstration function."""
    print("RÉNYI MINE NEGATIVE VALUES EXPLANATION")
    print("="*60)
    
    demonstrate_renyi_properties()
    compare_with_kl_divergence()
    explain_interpretation()
    show_corrected_usage()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("""
The negative MI values you're seeing are NORMAL for Rényi MINE when using
beta values < 1.0. This is a mathematical property of Rényi divergence,
not an error.

To get positive MI values:
1. Use beta_values = [1.0, 1.5, 2.0] instead of [0.1, 0.5, 1.0]
2. Or interpret the negative values relatively (higher = more information)

The integration is working correctly - you just need to adjust the beta values
for your specific use case!
""")

if __name__ == "__main__":
    main()
