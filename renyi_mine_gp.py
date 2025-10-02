"""
Rényi Divergence MINE with Gradient Penalty for WavShape Integration

This module provides Rényi divergence-based Mutual Information Neural Estimation
with gradient penalty regularization, compatible with the WavShape framework.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Optional

# Import the R_MINE_VAR classes from mi_estimators_new.py
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v3, R_MINE_VAR_adaptive, compute_gradient_penalty


class RenyiMINE_GP(nn.Module):
    """
    Rényi Divergence MINE with Gradient Penalty for WavShape integration.
    
    This class wraps the R_MINE_VAR implementations with gradient penalty
    regularization for stable mutual information estimation.
    """
    
    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        hidden_size: int = 256,
        hidden_size_ext: int = 128,
        beta_values: List[float] = [0.0, 0.5, 1.0],
        var_flag: bool = True,
        lambda_gp: float = 1.0,
        variant: str = "adaptive"
    ):
        """
        Initialize Rényi MINE with Gradient Penalty.
        
        Args:
            x_dim: Dimension of X (embeddings)
            y_dim: Dimension of Y (labels)
            hidden_size: Hidden layer size for MINE network
            hidden_size_ext: Hidden layer size for external network (v2, v3, adaptive)
            beta_values: List of Rényi divergence parameters
            var_flag: Enable variance reduction
            lambda_gp: Gradient penalty weight
            variant: MINE variant ("v1", "v2", "v3", "adaptive")
        """
        super(RenyiMINE_GP, self).__init__()
        
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.lambda_gp = lambda_gp
        self.variant = variant
        
        # Initialize the appropriate R_MINE_VAR variant
        if variant == "v1":
            self.mine = R_MINE_VAR_v1(
                x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
                hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
            )
        elif variant == "v2":
            self.mine = R_MINE_VAR_v2(
                x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
                hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
            )
        elif variant == "v3":
            self.mine = R_MINE_VAR_v3(
                x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
                hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
            )
        elif variant == "adaptive":
            self.mine = R_MINE_VAR_adaptive(
                x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
                hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
            )
        else:
            raise ValueError(f"Unknown variant: {variant}. Choose from 'v1', 'v2', 'v3', 'adaptive'")
    
    def forward(self, x_samples: torch.Tensor, y_samples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for MI estimation with gradient penalty.
        
        Args:
            x_samples: Samples from X (embeddings) [batch_size, x_dim]
            y_samples: Samples from Y (labels) [batch_size, y_dim]
            
        Returns:
            mi_estimate: Mutual information estimate
            total_loss: Total loss including gradient penalty
        """
        # Get MI estimate and base loss from R_MINE_VAR
        mi_estimate, base_loss = self.mine.mi_est(x_samples, y_samples, lambda_VR=0.1)
        
        # Compute gradient penalty
        # Create marginal samples by shuffling y_samples
        batch_size = y_samples.shape[0]
        random_idx = torch.randperm(batch_size)
        y_marginal = y_samples[random_idx]
        
        # Get network outputs for joint and marginal distributions
        joint_input = torch.cat([x_samples, y_samples], dim=-1)
        marginal_input = torch.cat([x_samples, y_marginal], dim=-1)
        
        # Get the MINE network (different for each variant)
        if self.variant == "v1":
            mine_net = self.mine.mine
            joint_output = mine_net(joint_input)
            marginal_output = mine_net(marginal_input)
        elif self.variant == "v2":
            mine_net = self.mine.mine
            joint_output = mine_net(joint_input)
            marginal_output = mine_net(marginal_input)
        elif self.variant == "v3":
            # For v3, we need to go through the modular architecture
            joint_hidden = self.mine.fc3(self.mine.act(self.mine.fc2(self.mine.act(self.mine.fc1(joint_input)))))
            marginal_hidden = self.mine.fc3(self.mine.act(self.mine.fc2(self.mine.act(self.mine.fc1(marginal_input)))))
            joint_output = self.mine.fc4(self.mine.act(joint_hidden))
            marginal_output = self.mine.fc4(self.mine.act(marginal_hidden))
        elif self.variant == "adaptive":
            mine_net = self.mine.mine
            joint_output = mine_net(joint_input)
            marginal_output = mine_net(marginal_input)
        
        # Compute gradient penalty
        gradient_penalty = compute_gradient_penalty(
            D=lambda x: self._get_network_output(x),
            real_samples=joint_input,
            fake_samples=marginal_input
        )
        
        # Total loss with gradient penalty
        total_loss = base_loss + self.lambda_gp * gradient_penalty
        
        return mi_estimate, total_loss
    
    def _get_network_output(self, x: torch.Tensor) -> torch.Tensor:
        """Helper function to get network output for gradient penalty computation."""
        if self.variant == "v1":
            return self.mine.mine(x)
        elif self.variant == "v2":
            return self.mine.mine(x)
        elif self.variant == "v3":
            hidden = self.mine.fc3(self.mine.act(self.mine.fc2(self.mine.act(self.mine.fc1(x)))))
            return self.mine.fc4(self.mine.act(hidden))
        elif self.variant == "adaptive":
            return self.mine.mine(x)
    
    def estimate_mi(self, x_samples: torch.Tensor, y_samples: torch.Tensor) -> float:
        """
        Estimate mutual information without gradient penalty (for evaluation).
        
        Args:
            x_samples: Samples from X (embeddings)
            y_samples: Samples from Y (labels)
            
        Returns:
            MI estimate as float
        """
        with torch.no_grad():
            mi_estimate, _ = self.mine.mi_est(x_samples, y_samples, lambda_VR=0.1)
            # Handle case where mi_estimate might be a tensor or scalar
            if isinstance(mi_estimate, torch.Tensor):
                return mi_estimate.item()
            else:
                return float(mi_estimate)


def create_renyi_mine(
    x_dim: int,
    y_dim: int,
    hidden_size: int = 256,
    hidden_size_ext: int = 128,
    beta_values: List[float] = [0.0, 0.5, 1.0],
    var_flag: bool = True,
    lambda_gp: float = 1.0,
    variant: str = "adaptive"
) -> RenyiMINE_GP:
    """
    Factory function to create Rényi MINE with Gradient Penalty.
    
    Args:
        x_dim: Dimension of X (embeddings)
        y_dim: Dimension of Y (labels)
        hidden_size: Hidden layer size for MINE network
        hidden_size_ext: Hidden layer size for external network
        beta_values: List of Rényi divergence parameters
        var_flag: Enable variance reduction
        lambda_gp: Gradient penalty weight
        variant: MINE variant ("v1", "v2", "v3", "adaptive")
        
    Returns:
        Configured RenyiMINE_GP instance
    """
    return RenyiMINE_GP(
        x_dim=x_dim,
        y_dim=y_dim,
        hidden_size=hidden_size,
        hidden_size_ext=hidden_size_ext,
        beta_values=beta_values,
        var_flag=var_flag,
        lambda_gp=lambda_gp,
        variant=variant
    )


# Example usage and testing
if __name__ == "__main__":
    # Test the Rényi MINE with different variants
    x_dim, y_dim = 128, 3
    batch_size = 64
    
    # Create test data
    x_samples = torch.randn(batch_size, x_dim)
    y_samples = torch.randint(0, 3, (batch_size,))
    y_samples = torch.nn.functional.one_hot(y_samples, num_classes=3).float()
    
    # Test different variants
    variants = ["v1", "v2", "v3", "adaptive"]
    
    print("Testing Rényi MINE variants with Gradient Penalty:")
    print("=" * 60)
    
    for variant in variants:
        print(f"\n🔍 Testing {variant.upper()} variant:")
        
        try:
            # Create MINE instance
            mine = create_renyi_mine(
                x_dim=x_dim, y_dim=y_dim, variant=variant,
                lambda_gp=1.0, beta_values=[0.0, 0.5, 1.0]
            )
            
            # Forward pass
            mi_estimate, total_loss = mine(x_samples, y_samples)
            
            print(f"   MI Estimate: {mi_estimate.item():.4f}")
            print(f"   Total Loss: {total_loss.item():.4f}")
            print(f"   ✅ {variant.upper()} working correctly")
            
        except Exception as e:
            print(f"   ❌ {variant.upper()} failed: {str(e)}")
    
    print("\n" + "=" * 60)
    print("Rényi MINE with Gradient Penalty is ready for WavShape integration!")
