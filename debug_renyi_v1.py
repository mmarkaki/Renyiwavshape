"""
Debug script for Rényi MINE v1 variant
"""

import torch
import torch.nn as nn
from mi_estimators_new import R_MINE_VAR_v1

# Test data
x_dim, y_dim = 128, 3
batch_size = 64
x_samples = torch.randn(batch_size, x_dim)
y_samples = torch.randint(0, 3, (batch_size,))
y_samples = torch.nn.functional.one_hot(y_samples, num_classes=3).float()

print("Testing R_MINE_VAR_v1 directly:")
print("=" * 40)

# Create v1 MINE
mine_v1 = R_MINE_VAR_v1(
    x_dim=x_dim, y_dim=y_dim, hidden_size=256,
    hidden_size_ext=128, beta_values=[0.0, 0.5, 1.0], var_flag=False
)

print(f"var_flag: {mine_v1.var_flag}")
print(f"beta_values: {mine_v1.beta}")

# Test mi_est
try:
    mi_estimate, loss = mine_v1.mi_est(x_samples, y_samples, lambda_VR=0.1)
    print(f"mi_estimate type: {type(mi_estimate)}")
    print(f"mi_estimate value: {mi_estimate}")
    print(f"loss type: {type(loss)}")
    print(f"loss value: {loss}")
    
    if isinstance(mi_estimate, torch.Tensor):
        print(f"MI estimate (tensor): {mi_estimate.item()}")
    else:
        print(f"MI estimate (scalar): {float(mi_estimate)}")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

print("\nTesting with var_flag=True:")
mine_v1_var = R_MINE_VAR_v1(
    x_dim=x_dim, y_dim=y_dim, hidden_size=256,
    hidden_size_ext=128, beta_values=[0.0, 0.5, 1.0], var_flag=True
)

try:
    mi_estimate, loss = mine_v1_var.mi_est(x_samples, y_samples, lambda_VR=0.1)
    print(f"mi_estimate type: {type(mi_estimate)}")
    print(f"mi_estimate value: {mi_estimate}")
    print(f"loss type: {type(loss)}")
    print(f"loss value: {loss}")
    
    if isinstance(mi_estimate, torch.Tensor):
        print(f"MI estimate (tensor): {mi_estimate.item()}")
    else:
        print(f"MI estimate (scalar): {float(mi_estimate)}")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
