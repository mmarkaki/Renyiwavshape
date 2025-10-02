#!/usr/bin/env python3
"""
Test scaled prosody features to match VCTK variance.
This should fix the MI estimation issues.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleMINE(nn.Module):
    """Simple MINE implementation for testing."""
    def __init__(self, x_dim, y_dim, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + y_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.running_mean = 0.0
        self.alpha = 0.01

    def forward(self, x_samples, y_samples):
        h = torch.relu(self.fc1(torch.cat([x_samples, y_samples], dim=-1)))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)

    def mi_est(self, x_samples, y_samples):
        T_joint = self.forward(x_samples, y_samples)
        
        sample_size = y_samples.shape[0]
        random_index = torch.randperm(sample_size).long()
        y_shuffle = y_samples[random_index]
        T_marginal = self.forward(x_samples, y_shuffle)

        # Clamp for numerical stability
        T_joint = torch.clamp(T_joint, min=-50, max=50)
        T_marginal = torch.clamp(T_marginal, min=-50, max=50)
        
        mi_estimate = T_joint.mean() - torch.log(torch.exp(T_marginal).mean() + 1e-8)

        # EMA bias correction
        with torch.no_grad():
            current_mean = torch.exp(T_marginal).mean()
            if self.running_mean == 0:
                self.running_mean = current_mean
            else:
                self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * current_mean
        
        second_term_biased = torch.log(self.running_mean + 1e-8)
        mi_estimate_biased = T_joint.mean() - second_term_biased
        mi_estimate_biased = torch.clamp(mi_estimate_biased, min=-10, max=10)

        return mi_estimate_biased, mi_estimate

def load_and_scale_data():
    """Load and scale prosody data to match VCTK characteristics."""
    logger.info("Loading and scaling data...")
    
    # Load VCTK data for reference
    vctk_dir = Path("/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main/data/vctk_real_demographics")
    vctk_embeddings = np.load(vctk_dir / "embeddings.npy")
    vctk_gender_labels = np.load(vctk_dir / "gender_labels.npy")
    
    # Load prosody data
    prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    prosody_emotion_labels = np.load("extracted_prosody_embeddings/emotion_labels.npy")
    prosody_speaker_labels = np.load("extracted_prosody_embeddings/speaker_labels.npy")
    
    # Calculate scaling factors
    vctk_std = np.std(vctk_embeddings)
    prosody_std = np.std(prosody_embeddings)
    scale_factor = vctk_std / prosody_std
    
    logger.info(f"VCTK std: {vctk_std:.4f}")
    logger.info(f"Prosody std: {prosody_std:.4f}")
    logger.info(f"Scale factor: {scale_factor:.4f}")
    
    # Scale prosody features
    scaled_prosody_embeddings = prosody_embeddings * scale_factor
    
    logger.info(f"Scaled prosody std: {np.std(scaled_prosody_embeddings):.4f}")
    
    return (vctk_embeddings, vctk_gender_labels), (scaled_prosody_embeddings, prosody_emotion_labels, prosody_speaker_labels)

def test_mi_convergence(embeddings, labels, name, device, epochs=50):
    """Test MI convergence with detailed monitoring."""
    logger.info(f"Testing MI convergence for {name}...")
    
    # Convert to torch tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    labels_tensor = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
    
    # Create MINE model
    mine = SimpleMINE(embeddings.shape[1], 1).to(device)
    optimizer = torch.optim.Adam(mine.parameters(), lr=1e-3)
    
    # Training loop
    mi_history = []
    loss_history = []
    gradient_norms = []
    
    for epoch in range(epochs):
        mine.train()
        optimizer.zero_grad()
        
        mi_est, mi_raw = mine.mi_est(embeddings_tensor, labels_tensor)
        loss = -mi_est
        
        loss.backward()
        
        # Monitor gradient norms
        total_norm = 0
        for p in mine.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        gradient_norms.append(total_norm)
        
        optimizer.step()
        
        mi_history.append(mi_est.item())
        loss_history.append(loss.item())
        
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}: MI = {mi_est.item():.4f}, Loss = {loss.item():.4f}, GradNorm = {total_norm:.4f}")
    
    return {
        'mi_history': mi_history,
        'loss_history': loss_history,
        'gradient_norms': gradient_norms,
        'final_mi': mi_history[-1],
        'converged': abs(mi_history[-1] - mi_history[-10]) < 0.01 if len(mi_history) >= 10 else False
    }

def plot_comparison(vctk_results, original_prosody_results, scaled_prosody_results):
    """Plot comparison of original vs scaled prosody."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # MI convergence
    axes[0, 0].plot(vctk_results['mi_history'], label='VCTK', color='blue', linewidth=2)
    axes[0, 0].plot(original_prosody_results['mi_history'], label='Original Prosody', color='red', linewidth=2)
    axes[0, 0].plot(scaled_prosody_results['mi_history'], label='Scaled Prosody', color='green', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MI Value')
    axes[0, 0].set_title('MI Convergence Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss convergence
    axes[0, 1].plot(vctk_results['loss_history'], label='VCTK', color='blue', linewidth=2)
    axes[0, 1].plot(original_prosody_results['loss_history'], label='Original Prosody', color='red', linewidth=2)
    axes[0, 1].plot(scaled_prosody_results['loss_history'], label='Scaled Prosody', color='green', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Loss Convergence Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Gradient norms
    axes[0, 2].plot(vctk_results['gradient_norms'], label='VCTK', color='blue', linewidth=2)
    axes[0, 2].plot(original_prosody_results['gradient_norms'], label='Original Prosody', color='red', linewidth=2)
    axes[0, 2].plot(scaled_prosody_results['gradient_norms'], label='Scaled Prosody', color='green', linewidth=2)
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Gradient Norm')
    axes[0, 2].set_title('Gradient Norms Comparison')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Final MI comparison
    methods = ['VCTK', 'Original\nProsody', 'Scaled\nProsody']
    final_mis = [vctk_results['final_mi'], original_prosody_results['final_mi'], scaled_prosody_results['final_mi']]
    colors = ['blue' if mi > 0 else 'red' for mi in final_mis]
    
    bars = axes[1, 0].bar(methods, final_mis, color=colors, alpha=0.7)
    axes[1, 0].set_ylabel('Final MI Value')
    axes[1, 0].set_title('Final MI Comparison')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, final_mis):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Convergence status
    conv_status = ['Converged' if vctk_results['converged'] else 'Not Converged',
                   'Converged' if original_prosody_results['converged'] else 'Not Converged',
                   'Converged' if scaled_prosody_results['converged'] else 'Not Converged']
    conv_colors = ['green' if status == 'Converged' else 'red' for status in conv_status]
    
    axes[1, 1].bar(methods, [1 if s == 'Converged' else 0 for s in conv_status], 
                   color=conv_colors, alpha=0.7)
    axes[1, 1].set_ylabel('Converged (1) / Not Converged (0)')
    axes[1, 1].set_title('Convergence Status')
    axes[1, 1].set_ylim(0, 1.2)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add status labels
    for i, status in enumerate(conv_status):
        axes[1, 1].text(i, 0.5, status, ha='center', va='center', fontweight='bold')
    
    # Success rate
    success_rates = [1 if mi > 0 else 0 for mi in final_mis]
    success_colors = ['green' if rate == 1 else 'red' for rate in success_rates]
    
    axes[1, 2].bar(methods, success_rates, color=success_colors, alpha=0.7)
    axes[1, 2].set_ylabel('Success (1) / Failure (0)')
    axes[1, 2].set_title('MI Estimation Success')
    axes[1, 2].set_ylim(0, 1.2)
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add success labels
    for i, rate in enumerate(success_rates):
        status = 'Success' if rate == 1 else 'Failure'
        axes[1, 2].text(i, 0.5, status, ha='center', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('scaled_prosody_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to test scaled prosody features."""
    print("=== SCALED PROSODY FEATURES TEST ===")
    print("Testing if scaling prosody features fixes MI estimation")
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load and scale data
    (vctk_embeddings, vctk_labels), (scaled_prosody_embeddings, prosody_emotion_labels, prosody_speaker_labels) = load_and_scale_data()
    
    # Load original prosody for comparison
    original_prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    
    # Test MI convergence
    print("\n=== VCTK MI CONVERGENCE TEST ===")
    vctk_results = test_mi_convergence(vctk_embeddings, vctk_labels, "VCTK", device)
    
    print("\n=== ORIGINAL PROSODY MI CONVERGENCE TEST ===")
    original_prosody_results = test_mi_convergence(original_prosody_embeddings, prosody_emotion_labels, "Original Prosody", device)
    
    print("\n=== SCALED PROSODY MI CONVERGENCE TEST ===")
    scaled_prosody_results = test_mi_convergence(scaled_prosody_embeddings, prosody_emotion_labels, "Scaled Prosody", device)
    
    # Summary
    print("\n=== SCALING TEST SUMMARY ===")
    print(f"VCTK Final MI: {vctk_results['final_mi']:.4f} ({'✓' if vctk_results['final_mi'] > 0 else '✗'})")
    print(f"Original Prosody Final MI: {original_prosody_results['final_mi']:.4f} ({'✓' if original_prosody_results['final_mi'] > 0 else '✗'})")
    print(f"Scaled Prosody Final MI: {scaled_prosody_results['final_mi']:.4f} ({'✓' if scaled_prosody_results['final_mi'] > 0 else '✗'})")
    
    # Plot comparison
    plot_comparison(vctk_results, original_prosody_results, scaled_prosody_results)
    
    print("\n=== CONCLUSION ===")
    if scaled_prosody_results['final_mi'] > 0:
        print("✓ SUCCESS: Scaling prosody features fixes MI estimation!")
        print("The issue was indeed the low variance of prosody features.")
        print("We can now proceed with WavShape training using scaled prosody features.")
    else:
        print("✗ Scaling alone didn't fix the issue.")
        print("We may need to try other FACodec features or different approaches.")

if __name__ == "__main__":
    main()
