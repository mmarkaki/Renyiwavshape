import numpy as np
import math

import torch 
import torch.nn as nn

# Gradient penalty function for regularized MI estimation
def compute_gradient_penalty(D, real_samples, fake_samples):
    """
    Compute gradient penalty for regularized mutual information estimation.
    This bounds excessive variations of derivatives in the discriminator network.
    
    Args:
        D: Discriminator network (MI estimator)
        real_samples: Real samples (joint distribution)
        fake_samples: Fake samples (marginal distribution)
    
    Returns:
        gradient_penalty: Penalty term to be added to the loss
    """
    # Create random interpolation between real and fake samples
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    if len(real_samples.shape) > 2:
        # For higher dimensional data, expand alpha to match dimensions
        for _ in range(len(real_samples.shape) - 2):
            alpha = alpha.unsqueeze(-1)
    
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    
    # Get discriminator output for interpolated samples
    d_interpolates = D(interpolates)
    
    # Create fake gradients (ones)
    fake = torch.ones(d_interpolates.size(), requires_grad=False).to(real_samples.device)
    
    # Compute gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # Flatten gradients and compute penalty
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    
    return gradient_penalty


class MINE_GP(nn.Module):  # MINE with Gradient Penalty regularization
    """
    MINE (Mutual Information Neural Estimation) with Gradient Penalty regularization.
    This version bounds excessive variations of derivatives using gradient penalty.
    """
    def __init__(self, x_dim, y_dim, hidden_size, lambda_gp=10.0):
        super(MINE_GP, self).__init__()
        self.F_func = nn.Sequential(nn.Linear(x_dim + y_dim, hidden_size),
                                   nn.ReLU(),
                                   nn.Linear(hidden_size, hidden_size),
                                   nn.ReLU(),
                                   nn.Linear(hidden_size, 1))
        self.lambda_gp = lambda_gp  # Gradient penalty weight
    
    def forward(self, x_samples, y_samples):
        """
        Forward pass for MINE with gradient penalty.
        
        Args:
            x_samples: Samples from X
            y_samples: Samples from Y (joint distribution)
        
        Returns:
            loss: MINE loss with gradient penalty
            mi_estimate: Mutual information estimate
        """
        # Shuffle y_samples to create marginal distribution
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]
        
        # Joint samples (real)
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        # Marginal samples (fake)
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # MINE loss computation
        T_joint = self.F_func(joint_samples)
        T_marginal = self.F_func(marginal_samples)
        
        # Standard MINE loss
        mi_estimate = T_joint.mean() - torch.logsumexp(T_marginal, 0) + math.log(sample_size)
        mine_loss = -mi_estimate
        
        # Add gradient penalty
        gradient_penalty = compute_gradient_penalty(self.F_func, joint_samples, marginal_samples)
        
        # Total loss with gradient penalty
        total_loss = mine_loss + self.lambda_gp * gradient_penalty
        
        return total_loss, mi_estimate
    
    def mi_est(self, x_samples, y_samples, lambda_VR=0.0):
        """
        Estimate mutual information with gradient penalty.
        
        Args:
            x_samples: Samples from X
            y_samples: Samples from Y
            lambda_VR: Variance reduction parameter (not used in this version)
        
        Returns:
            mi_estimate: Mutual information estimate
            loss: Total loss including gradient penalty
        """
        loss, mi_estimate = self.forward(x_samples, y_samples)
        return mi_estimate, loss


class InfoNCE_GP(nn.Module):  # InfoNCE with Gradient Penalty regularization
    """
    InfoNCE (Information Noise Contrastive Estimation) with Gradient Penalty regularization.
    """
    def __init__(self, x_dim, y_dim, hidden_size, lambda_gp=10.0):
        super(InfoNCE_GP, self).__init__()
        self.F_func = nn.Sequential(nn.Linear(x_dim + y_dim, hidden_size),
                                   nn.ReLU(),
                                   nn.Linear(hidden_size, 1),
                                   nn.Softplus())
        self.lambda_gp = lambda_gp
    
    def forward(self, x_samples, y_samples):
        """
        Forward pass for InfoNCE with gradient penalty.
        """
        sample_size = y_samples.shape[0]
        
        # Create positive and negative pairs
        x_tile = x_samples.unsqueeze(0).repeat((sample_size, 1, 1))
        y_tile = y_samples.unsqueeze(1).repeat((1, sample_size, 1))
        
        # Positive pairs (joint distribution)
        T0 = self.F_func(torch.cat([x_samples, y_samples], dim=-1))
        
        # Negative pairs (marginal distribution)
        T1 = self.F_func(torch.cat([x_tile, y_tile], dim=-1))
        
        # InfoNCE loss
        term1 = T0.mean()
        term2 = (T1.logsumexp(dim=1).mean() - np.log(sample_size))
        mi_estimate = term1 - term2
        infonce_loss = -mi_estimate
        
        # Create samples for gradient penalty
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        # Create marginal samples by shuffling y
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # Add gradient penalty
        gradient_penalty = compute_gradient_penalty(self.F_func, joint_samples, marginal_samples)
        
        # Total loss with gradient penalty
        total_loss = infonce_loss + self.lambda_gp * gradient_penalty
        
        return total_loss, mi_estimate
    
    def mi_est(self, x_samples, y_samples, lambda_VR=0.0):
        """
        Estimate mutual information with gradient penalty.
        """
        loss, mi_estimate = self.forward(x_samples, y_samples)
        return mi_estimate, loss


class NWJ_GP(nn.Module):  # NWJ with Gradient Penalty regularization
    """
    NWJ (Nguyen-Wainwright-Jordan) estimator with Gradient Penalty regularization.
    """
    def __init__(self, x_dim, y_dim, hidden_size, lambda_gp=10.0):
        super(NWJ_GP, self).__init__()
        self.F_func = nn.Sequential(nn.Linear(x_dim + y_dim, hidden_size),
                                   nn.ReLU(),
                                   nn.Linear(hidden_size, 1))
        self.lambda_gp = lambda_gp
    
    def forward(self, x_samples, y_samples):
        """
        Forward pass for NWJ with gradient penalty.
        """
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]
        
        # Joint samples (real)
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        # Marginal samples (fake)
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # NWJ loss computation
        T_joint = self.F_func(joint_samples)
        T_marginal = self.F_func(marginal_samples)
        
        # NWJ loss
        mi_estimate = T_joint.mean() - torch.exp(T_marginal - 1).mean()
        nwj_loss = -mi_estimate
        
        # Add gradient penalty
        gradient_penalty = compute_gradient_penalty(self.F_func, joint_samples, marginal_samples)
        
        # Total loss with gradient penalty
        total_loss = nwj_loss + self.lambda_gp * gradient_penalty
        
        return total_loss, mi_estimate
    
    def mi_est(self, x_samples, y_samples, lambda_VR=0.0):
        """
        Estimate mutual information with gradient penalty.
        """
        loss, mi_estimate = self.forward(x_samples, y_samples)
        return mi_estimate, loss


class CLUB_GP(nn.Module):  # CLUB with Gradient Penalty regularization
    """
    CLUB (Contrastive Learning Upper Bound) with Gradient Penalty regularization.
    """
    def __init__(self, x_dim, y_dim, hidden_size, lambda_gp=10.0, var_flag=False):
        super(CLUB_GP, self).__init__()
        # p_mu outputs mean of q(Y|X)
        self.p_mu = nn.Sequential(nn.Linear(x_dim, hidden_size//2),
                                       nn.ReLU(),
                                       nn.Linear(hidden_size//2, y_dim))
        # p_logvar outputs log of variance of q(Y|X)
        self.p_logvar = nn.Sequential(nn.Linear(x_dim, hidden_size//2),
                                       nn.ReLU(),
                                       nn.Linear(hidden_size//2, y_dim),
                                       nn.Tanh())
        self.var_flag = var_flag
        self.lambda_gp = lambda_gp

    def get_mu_logvar(self, x_samples):
        mu = self.p_mu(x_samples)
        logvar = self.p_logvar(x_samples)
        return mu, logvar
    
    def forward(self, x_samples, y_samples):
        """
        Forward pass for CLUB with gradient penalty.
        """
        mu, logvar = self.get_mu_logvar(x_samples)
        
        # log of conditional probability of positive sample pairs
        positive = - (mu - y_samples)**2 /2./logvar.exp()
        positive = positive.sum(dim = -1)
        
        prediction_1 = mu.unsqueeze(1)          # shape [nsample,1,dim]
        y_samples_1 = y_samples.unsqueeze(0)    # shape [1,nsample,dim]

        # log of conditional probability of negative sample pairs
        negative = - ((y_samples_1 - prediction_1)**2).mean(dim=1)/2./logvar.exp() 
        negative = negative.sum(dim = -1)

        bound = (positive - negative).mean()
        club_loss = -bound
        
        # Create samples for gradient penalty
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        # Create marginal samples by shuffling y
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # Add gradient penalty (using a simple discriminator for CLUB)
        discriminator = nn.Sequential(
            nn.Linear(x_samples.shape[1] + y_samples.shape[1], hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        ).to(x_samples.device)
        
        gradient_penalty = compute_gradient_penalty(discriminator, joint_samples, marginal_samples)
        
        # Total loss with gradient penalty
        total_loss = club_loss + self.lambda_gp * gradient_penalty
        
        return total_loss, bound
    
    def mi_est(self, x_samples, y_samples, lambda_VR=0.0):
        """
        Estimate mutual information with gradient penalty.
        """
        loss, mi_estimate = self.forward(x_samples, y_samples)
        return mi_estimate, loss


# Example usage and testing function
def test_gradient_penalty_mi_estimators():
    """
    Test function to demonstrate the usage of gradient penalty MI estimators.
    """
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Create sample data
    batch_size = 64
    x_dim = 10
    y_dim = 5
    hidden_size = 64
    lambda_gp = 10.0
    
    # Generate random samples
    x_samples = torch.randn(batch_size, x_dim)
    y_samples = torch.randn(batch_size, y_dim)
    
    # Test MINE with gradient penalty
    print("Testing MINE with Gradient Penalty...")
    mine_gp = MINE_GP(x_dim, y_dim, hidden_size, lambda_gp)
    mi_estimate, loss = mine_gp.mi_est(x_samples, y_samples)
    print(f"MINE-GP MI Estimate: {mi_estimate.item():.4f}, Loss: {loss.item():.4f}")
    
    # Test InfoNCE with gradient penalty
    print("\nTesting InfoNCE with Gradient Penalty...")
    infonce_gp = InfoNCE_GP(x_dim, y_dim, hidden_size, lambda_gp)
    mi_estimate, loss = infonce_gp.mi_est(x_samples, y_samples)
    print(f"InfoNCE-GP MI Estimate: {mi_estimate.item():.4f}, Loss: {loss.item():.4f}")
    
    # Test NWJ with gradient penalty
    print("\nTesting NWJ with Gradient Penalty...")
    nwj_gp = NWJ_GP(x_dim, y_dim, hidden_size, lambda_gp)
    mi_estimate, loss = nwj_gp.mi_est(x_samples, y_samples)
    print(f"NWJ-GP MI Estimate: {mi_estimate.item():.4f}, Loss: {loss.item():.4f}")
    
    # Test CLUB with gradient penalty
    print("\nTesting CLUB with Gradient Penalty...")
    club_gp = CLUB_GP(x_dim, y_dim, hidden_size, lambda_gp)
    mi_estimate, loss = club_gp.mi_est(x_samples, y_samples)
    print(f"CLUB-GP MI Estimate: {mi_estimate.item():.4f}, Loss: {loss.item():.4f}")


if __name__ == "__main__":
    test_gradient_penalty_mi_estimators()
