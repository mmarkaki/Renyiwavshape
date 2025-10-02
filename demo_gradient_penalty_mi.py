#!/usr/bin/env python3
"""
Demonstration of Gradient Penalty Mutual Information Estimators
for Regularized MI Estimation in WavShape Framework

This script shows how to use the gradient penalty-based MI estimators
to bound excessive variations of derivatives in the discriminator network.
"""

import torch
import torch.nn as nn
import numpy as np
from mi_estimators_gp import MINE_GP, InfoNCE_GP, NWJ_GP, CLUB_GP, compute_gradient_penalty


class GradientPenaltyMIEstimator(nn.Module):
    """
    Wrapper class that integrates gradient penalty MI estimators
    into the WavShape framework.
    """
    def __init__(self, x_dim, y_dim, hidden_size, estimator_type="mine_gp", lambda_gp=10.0):
        super(GradientPenaltyMIEstimator, self).__init__()
        
        self.estimator_type = estimator_type
        self.lambda_gp = lambda_gp
        
        # Initialize the appropriate MI estimator
        if estimator_type == "mine_gp":
            self.mi_estimator = MINE_GP(x_dim, y_dim, hidden_size, lambda_gp)
        elif estimator_type == "infonce_gp":
            self.mi_estimator = InfoNCE_GP(x_dim, y_dim, hidden_size, lambda_gp)
        elif estimator_type == "nwj_gp":
            self.mi_estimator = NWJ_GP(x_dim, y_dim, hidden_size, lambda_gp)
        elif estimator_type == "club_gp":
            self.mi_estimator = CLUB_GP(x_dim, y_dim, hidden_size, lambda_gp)
        else:
            raise ValueError(f"Unknown estimator type: {estimator_type}")
    
    def forward(self, x_samples, y_samples):
        """
        Forward pass that returns the MI estimate and loss with gradient penalty.
        
        Args:
            x_samples: Samples from X (e.g., transformed embeddings)
            y_samples: Samples from Y (e.g., labels)
        
        Returns:
            mi_estimate: Mutual information estimate
            loss: Total loss including gradient penalty
        """
        return self.mi_estimator.mi_est(x_samples, y_samples)
    
    def get_mi_estimate(self, x_samples, y_samples):
        """Get only the MI estimate without computing gradients."""
        with torch.no_grad():
            mi_estimate, _ = self.mi_estimator.mi_est(x_samples, y_samples)
        return mi_estimate


def demonstrate_gradient_penalty_effect():
    """
    Demonstrate the effect of gradient penalty on MI estimation stability.
    """
    print("=" * 60)
    print("GRADIENT PENALTY MI ESTIMATION DEMONSTRATION")
    print("=" * 60)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Parameters
    batch_size = 128
    x_dim = 20  # Embedding dimension
    y_dim = 3   # Label dimension (e.g., 3 emotions)
    hidden_size = 64
    n_iterations = 100
    
    # Generate synthetic data with known MI
    # Create correlated data to have some mutual information
    x_samples = torch.randn(batch_size, x_dim)
    # Create y_samples that depend on x_samples
    y_samples = torch.sum(x_samples[:, :y_dim], dim=1, keepdim=True) + 0.1 * torch.randn(batch_size, y_dim)
    
    print(f"Data shape: X={x_samples.shape}, Y={y_samples.shape}")
    print(f"Hidden size: {hidden_size}")
    print(f"Iterations: {n_iterations}")
    print()
    
    # Test different gradient penalty weights
    lambda_gp_values = [0.0, 1.0, 5.0, 10.0, 20.0]
    estimator_types = ["mine_gp", "infonce_gp", "nwj_gp"]
    
    results = {}
    
    for estimator_type in estimator_types:
        print(f"Testing {estimator_type.upper()}...")
        results[estimator_type] = {}
        
        for lambda_gp in lambda_gp_values:
            print(f"  Lambda GP: {lambda_gp}")
            
            # Initialize estimator
            estimator = GradientPenaltyMIEstimator(
                x_dim, y_dim, hidden_size, 
                estimator_type=estimator_type, 
                lambda_gp=lambda_gp
            )
            
            # Track MI estimates over iterations
            mi_estimates = []
            losses = []
            
            for i in range(n_iterations):
                # Add some noise to simulate training dynamics
                x_noisy = x_samples + 0.01 * torch.randn_like(x_samples)
                y_noisy = y_samples + 0.01 * torch.randn_like(y_samples)
                
                # Get MI estimate and loss
                mi_estimate, loss = estimator(x_noisy, y_noisy)
                
                mi_estimates.append(mi_estimate.item())
                losses.append(loss.item())
            
            # Calculate statistics
            mi_mean = np.mean(mi_estimates)
            mi_std = np.std(mi_estimates)
            loss_mean = np.mean(losses)
            
            results[estimator_type][lambda_gp] = {
                'mi_mean': mi_mean,
                'mi_std': mi_std,
                'loss_mean': loss_mean,
                'mi_estimates': mi_estimates,
                'losses': losses
            }
            
            print(f"    MI: {mi_mean:.4f} ± {mi_std:.4f}")
            print(f"    Loss: {loss_mean:.4f}")
            print()
    
    # Analyze results
    print("=" * 60)
    print("ANALYSIS: Effect of Gradient Penalty on MI Estimation Stability")
    print("=" * 60)
    
    for estimator_type in estimator_types:
        print(f"\n{estimator_type.upper()}:")
        print("Lambda GP | MI Mean | MI Std  | Stability")
        print("-" * 40)
        
        for lambda_gp in lambda_gp_values:
            result = results[estimator_type][lambda_gp]
            mi_std = result['mi_std']
            stability = "High" if mi_std < 0.1 else "Medium" if mi_std < 0.2 else "Low"
            
            print(f"{lambda_gp:8.1f} | {result['mi_mean']:7.4f} | {mi_std:6.4f} | {stability}")


def compare_with_original_mine():
    """
    Compare gradient penalty MINE with original MINE implementation.
    """
    print("\n" + "=" * 60)
    print("COMPARISON: Original MINE vs MINE with Gradient Penalty")
    print("=" * 60)
    
    # Import original MINE for comparison
    try:
        from mi_estimators import MINE as OriginalMINE
    except ImportError:
        print("Original MINE not available for comparison.")
        return
    
    # Set random seed
    torch.manual_seed(42)
    
    # Parameters
    batch_size = 64
    x_dim = 10
    y_dim = 5
    hidden_size = 64
    n_iterations = 50
    
    # Generate data
    x_samples = torch.randn(batch_size, x_dim)
    y_samples = torch.randn(batch_size, y_dim)
    
    # Test original MINE
    print("Testing Original MINE...")
    original_mine = OriginalMINE(x_dim, y_dim, hidden_size)
    original_mi_estimates = []
    
    for i in range(n_iterations):
        x_noisy = x_samples + 0.01 * torch.randn_like(x_samples)
        y_noisy = y_samples + 0.01 * torch.randn_like(y_samples)
        
        mi_estimate, _ = original_mine.mi_est(x_noisy, y_noisy, lambda_VR=0.0)
        original_mi_estimates.append(mi_estimate.item())
    
    # Test MINE with gradient penalty
    print("Testing MINE with Gradient Penalty...")
    mine_gp = MINE_GP(x_dim, y_dim, hidden_size, lambda_gp=10.0)
    gp_mi_estimates = []
    
    for i in range(n_iterations):
        x_noisy = x_samples + 0.01 * torch.randn_like(x_samples)
        y_noisy = y_samples + 0.01 * torch.randn_like(y_samples)
        
        mi_estimate, _ = mine_gp.mi_est(x_noisy, y_noisy, lambda_VR=0.0)
        gp_mi_estimates.append(mi_estimate.item())
    
    # Compare results
    print("\nResults:")
    print("Estimator        | MI Mean | MI Std  | Stability")
    print("-" * 50)
    
    orig_mean = np.mean(original_mi_estimates)
    orig_std = np.std(original_mi_estimates)
    orig_stability = "High" if orig_std < 0.1 else "Medium" if orig_std < 0.2 else "Low"
    
    gp_mean = np.mean(gp_mi_estimates)
    gp_std = np.std(gp_mi_estimates)
    gp_stability = "High" if gp_std < 0.1 else "Medium" if gp_std < 0.2 else "Low"
    
    print(f"Original MINE    | {orig_mean:7.4f} | {orig_std:6.4f} | {orig_stability}")
    print(f"MINE + GP        | {gp_mean:7.4f} | {gp_std:6.4f} | {gp_stability}")
    
    print(f"\nImprovement in stability: {((orig_std - gp_std) / orig_std * 100):.1f}%")


def integration_example():
    """
    Show how to integrate gradient penalty MI estimators into WavShape training.
    """
    print("\n" + "=" * 60)
    print("INTEGRATION EXAMPLE: WavShape with Gradient Penalty MI")
    print("=" * 60)
    
    # This is a simplified example of how you would modify the WavShape training
    print("""
    To integrate gradient penalty MI estimators into WavShape:
    
    1. Replace the MINE estimator in src/mine.py:
    
       from mi_estimators_gp import MINE_GP
       
       class Mine(nn.Module):
           def __init__(self, stats_network, loss="mine", lambda_gp=10.0):
               super().__init__()
               self.stats_network = stats_network
               self.lambda_gp = lambda_gp
           
           def forward(self, x, z, z_marg=None):
               if z_marg is None:
                   z_marg = z[torch.randperm(x.shape[0])]
               
               # Standard MINE computation
               stats_network_output = self.stats_network(x, z)
               stats_network_score = stats_network_output.mean()
               t_marg = self.stats_network(x, z_marg)
               
               # Add gradient penalty
               joint_samples = torch.cat([x, z], dim=-1)
               marginal_samples = torch.cat([x, z_marg], dim=-1)
               gradient_penalty = compute_gradient_penalty(
                   self.stats_network, joint_samples, marginal_samples
               )
               
               # Combine MINE loss with gradient penalty
               mine_loss = -stats_network_score + torch.logsumexp(t_marg, 0) - math.log(t_marg.shape[0])
               total_loss = mine_loss + self.lambda_gp * gradient_penalty
               
               return total_loss
    
    2. Update the configuration to include lambda_gp parameter:
    
       # In config files
       mine_params:
         lambda_gp: 10.0  # Gradient penalty weight
    
    3. The gradient penalty will automatically bound excessive variations
       of derivatives in the discriminator network, leading to more
       stable MI estimation and better encoder training.
    """)


if __name__ == "__main__":
    # Run demonstrations
    demonstrate_gradient_penalty_effect()
    compare_with_original_mine()
    integration_example()
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)
    print("""
    Key Benefits of Gradient Penalty MI Estimation:
    
    1. STABILITY: Bounds excessive variations of derivatives
    2. REGULARIZATION: Prevents discriminator from becoming too sharp
    3. CONVERGENCE: Leads to more stable training dynamics
    4. GENERALIZATION: Better performance on unseen data
    
    The gradient penalty term: λ_gp * ((||∇D(αx + (1-α)x̃)||₂ - 1)²)
    
    Where:
    - D is the discriminator network (MI estimator)
    - α is a random interpolation coefficient
    - x are real samples (joint distribution)
    - x̃ are fake samples (marginal distribution)
    - λ_gp is the gradient penalty weight
    """)
