# Gradient Penalty Mutual Information Estimation

## Overview

This document describes the implementation of **Gradient Penalty Mutual Information Estimation** for regularized MI estimation in the WavShape framework. The gradient penalty technique bounds excessive variations of derivatives in the discriminator network that approximates mutual information.

## Key Files Created

1. **`mi_estimators_gp.py`** - Contains gradient penalty-based MI estimators
2. **`demo_gradient_penalty_mi.py`** - Demonstration and testing script
3. **`GRADIENT_PENALTY_MI_ESTIMATION.md`** - This documentation

## Mathematical Foundation

### Gradient Penalty Term

The gradient penalty is computed as:

```
GP = λ_gp * ((||∇D(αx + (1-α)x̃)||₂ - 1)²)
```

Where:
- `D` is the discriminator network (MI estimator)
- `α` is a random interpolation coefficient between 0 and 1
- `x` are real samples (joint distribution)
- `x̃` are fake samples (marginal distribution)
- `λ_gp` is the gradient penalty weight
- `||·||₂` is the L2 norm

### Implementation

```python
def compute_gradient_penalty(D, real_samples, fake_samples):
    # Create random interpolation
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    
    # Get discriminator output
    d_interpolates = D(interpolates)
    
    # Compute gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # Compute penalty
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    
    return gradient_penalty
```

## Available MI Estimators with Gradient Penalty

### 1. MINE_GP (MINE with Gradient Penalty)
- **Purpose**: Neural estimation of mutual information with gradient regularization
- **Key Feature**: Bounds discriminator gradients to prevent excessive variations
- **Usage**: `MINE_GP(x_dim, y_dim, hidden_size, lambda_gp=10.0)`

### 2. InfoNCE_GP (InfoNCE with Gradient Penalty)
- **Purpose**: Information Noise Contrastive Estimation with gradient regularization
- **Key Feature**: Contrastive learning approach with stable gradients
- **Usage**: `InfoNCE_GP(x_dim, y_dim, hidden_size, lambda_gp=10.0)`

### 3. NWJ_GP (NWJ with Gradient Penalty)
- **Purpose**: Nguyen-Wainwright-Jordan estimator with gradient regularization
- **Key Feature**: f-divergence based estimation with gradient bounds
- **Usage**: `NWJ_GP(x_dim, y_dim, hidden_size, lambda_gp=10.0)`

### 4. CLUB_GP (CLUB with Gradient Penalty)
- **Purpose**: Contrastive Learning Upper Bound with gradient regularization
- **Key Feature**: Upper bound estimation with stable training
- **Usage**: `CLUB_GP(x_dim, y_dim, hidden_size, lambda_gp=10.0)`

## Integration with WavShape

### Step 1: Modify the MINE Implementation

Replace the standard MINE in `src/mine.py`:

```python
from mi_estimators_gp import compute_gradient_penalty

class Mine(nn.Module):
    def __init__(self, stats_network, loss="mine", lambda_gp=10.0):
        super().__init__()
        self.stats_network = stats_network
        self.lambda_gp = lambda_gp
        # ... other initialization
    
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
```

### Step 2: Update Configuration

Add gradient penalty parameter to your config files:

```yaml
# In config files
mine_params:
  lambda_gp: 10.0  # Gradient penalty weight
  # ... other parameters
```

### Step 3: Training Benefits

The gradient penalty provides several benefits:

1. **Stability**: Bounds excessive variations of derivatives
2. **Regularization**: Prevents discriminator from becoming too sharp
3. **Convergence**: Leads to more stable training dynamics
4. **Generalization**: Better performance on unseen data

## Experimental Results

Based on the demonstration results:

### Stability Analysis
- **MINE_GP**: Shows consistent stability across different λ_gp values
- **InfoNCE_GP**: Extremely stable with very low variance
- **NWJ_GP**: Good stability with reasonable MI estimates

### Gradient Penalty Effect
- **λ_gp = 0.0**: No gradient penalty (baseline)
- **λ_gp = 1.0-5.0**: Moderate regularization
- **λ_gp = 10.0**: Strong regularization (recommended)
- **λ_gp = 20.0**: Very strong regularization

## Usage Example

```python
from mi_estimators_gp import MINE_GP

# Initialize estimator
mi_estimator = MINE_GP(x_dim=128, y_dim=3, hidden_size=64, lambda_gp=10.0)

# Estimate MI
x_samples = torch.randn(64, 128)  # Embeddings
y_samples = torch.randn(64, 3)    # Labels

mi_estimate, loss = mi_estimator.mi_est(x_samples, y_samples)
print(f"MI Estimate: {mi_estimate.item():.4f}")
print(f"Loss with GP: {loss.item():.4f}")
```

## Key Benefits

1. **Regularized Training**: Prevents discriminator from becoming too sharp
2. **Stable Gradients**: Bounds excessive variations of derivatives
3. **Better Convergence**: More stable training dynamics
4. **Improved Generalization**: Better performance on unseen data
5. **Flexible Integration**: Easy to integrate into existing WavShape framework

## Recommendations

1. **Start with λ_gp = 10.0** as a good default value
2. **Monitor training stability** and adjust λ_gp if needed
3. **Use MINE_GP or InfoNCE_GP** for most applications
4. **Compare with baseline** to verify improvements
5. **Tune λ_gp** based on your specific dataset and requirements

## Future Work

1. **Adaptive λ_gp**: Dynamic adjustment based on training progress
2. **Multiple Penalties**: Combine with other regularization techniques
3. **Architecture Search**: Optimize network architecture for gradient penalty
4. **Theoretical Analysis**: Deeper understanding of gradient penalty effects

This implementation provides a robust foundation for regularized mutual information estimation in the WavShape framework, leading to more stable and reliable utility-privacy trade-offs.
