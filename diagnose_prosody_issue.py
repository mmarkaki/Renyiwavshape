#!/usr/bin/env python3
"""
Diagnose why FACodec prosody features cause MI estimation to fail.
Compare prosody features with VCTK features to identify the specific issue.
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

def load_data():
    """Load both VCTK and prosody data for comparison."""
    logger.info("Loading data for comparison...")
    
    # Load VCTK data
    vctk_dir = Path("/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main/data/vctk_real_demographics")
    vctk_embeddings = np.load(vctk_dir / "embeddings.npy")
    vctk_gender_labels = np.load(vctk_dir / "gender_labels.npy")
    
    # Load prosody data
    prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    prosody_emotion_labels = np.load("extracted_prosody_embeddings/emotion_labels.npy")
    prosody_speaker_labels = np.load("extracted_prosody_embeddings/speaker_labels.npy")
    
    logger.info(f"VCTK: {len(vctk_embeddings)} samples, {vctk_embeddings.shape[1]} dims")
    logger.info(f"Prosody: {len(prosody_embeddings)} samples, {prosody_embeddings.shape[1]} dims")
    
    return (vctk_embeddings, vctk_gender_labels), (prosody_embeddings, prosody_emotion_labels, prosody_speaker_labels)

def analyze_data_characteristics(embeddings, labels, name):
    """Analyze data characteristics that might affect MI estimation."""
    logger.info(f"Analyzing {name} data characteristics...")
    
    # Basic statistics
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Embeddings mean: {np.mean(embeddings):.4f}")
    logger.info(f"Embeddings std: {np.std(embeddings):.4f}")
    logger.info(f"Embeddings min: {np.min(embeddings):.4f}")
    logger.info(f"Embeddings max: {np.max(embeddings):.4f}")
    
    # Check for NaN or inf values
    nan_count = np.isnan(embeddings).sum()
    inf_count = np.isinf(embeddings).sum()
    logger.info(f"NaN values: {nan_count}")
    logger.info(f"Inf values: {inf_count}")
    
    # Check for constant dimensions
    constant_dims = 0
    for i in range(embeddings.shape[1]):
        if np.std(embeddings[:, i]) < 1e-8:
            constant_dims += 1
    logger.info(f"Constant dimensions: {constant_dims}")
    
    # Check correlations with labels
    correlations = []
    for i in range(min(20, embeddings.shape[1])):
        corr, _ = pearsonr(embeddings[:, i], labels)
        correlations.append(abs(corr))
    
    logger.info(f"Average correlation with labels: {np.mean(correlations):.4f}")
    logger.info(f"Max correlation with labels: {np.max(correlations):.4f}")
    logger.info(f"Min correlation with labels: {np.min(correlations):.4f}")
    
    # Check label distribution
    unique_labels, counts = np.unique(labels, return_counts=True)
    logger.info(f"Label distribution: {dict(zip(unique_labels, counts))}")
    
    return {
        'mean': np.mean(embeddings),
        'std': np.std(embeddings),
        'nan_count': nan_count,
        'inf_count': inf_count,
        'constant_dims': constant_dims,
        'avg_correlation': np.mean(correlations),
        'max_correlation': np.max(correlations),
        'min_correlation': np.min(correlations)
    }

def test_mi_convergence(embeddings, labels, name, device, epochs=50):
    """Test MI convergence with detailed monitoring."""
    logger.info(f"Testing MI convergence for {name}...")
    
    # Convert to torch tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    labels_tensor = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
    
    # Create MINE model
    mine = SimpleMINE(embeddings.shape[1], 1).to(device)
    optimizer = torch.optim.Adam(mine.parameters(), lr=1e-3)
    
    # Training loop with detailed monitoring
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

def plot_diagnostics(vctk_results, prosody_results):
    """Plot diagnostic comparisons."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # MI convergence
    axes[0, 0].plot(vctk_results['mi_history'], label='VCTK', color='blue')
    axes[0, 0].plot(prosody_results['mi_history'], label='Prosody', color='red')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MI Value')
    axes[0, 0].set_title('MI Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss convergence
    axes[0, 1].plot(vctk_results['loss_history'], label='VCTK', color='blue')
    axes[0, 1].plot(prosody_results['loss_history'], label='Prosody', color='red')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Loss Convergence')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Gradient norms
    axes[0, 2].plot(vctk_results['gradient_norms'], label='VCTK', color='blue')
    axes[0, 2].plot(prosody_results['gradient_norms'], label='Prosody', color='red')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Gradient Norm')
    axes[0, 2].set_title('Gradient Norms')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Data characteristics comparison
    characteristics = ['mean', 'std', 'avg_correlation', 'max_correlation']
    vctk_vals = [vctk_results['characteristics'][c] for c in characteristics]
    prosody_vals = [prosody_results['characteristics'][c] for c in characteristics]
    
    x = np.arange(len(characteristics))
    width = 0.35
    
    axes[1, 0].bar(x - width/2, vctk_vals, width, label='VCTK', alpha=0.7)
    axes[1, 0].bar(x + width/2, prosody_vals, width, label='Prosody', alpha=0.7)
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].set_title('Data Characteristics')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(characteristics, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Final MI comparison
    methods = ['VCTK', 'Prosody']
    final_mis = [vctk_results['final_mi'], prosody_results['final_mi']]
    colors = ['blue' if mi > 0 else 'red' for mi in final_mis]
    
    bars = axes[1, 1].bar(methods, final_mis, color=colors, alpha=0.7)
    axes[1, 1].set_ylabel('Final MI Value')
    axes[1, 1].set_title('Final MI Comparison')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, final_mis):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Convergence status
    conv_status = ['Converged' if vctk_results['converged'] else 'Not Converged',
                   'Converged' if prosody_results['converged'] else 'Not Converged']
    conv_colors = ['green' if status == 'Converged' else 'red' for status in conv_status]
    
    axes[1, 2].bar(methods, [1 if s == 'Converged' else 0 for s in conv_status], 
                   color=conv_colors, alpha=0.7)
    axes[1, 2].set_ylabel('Converged (1) / Not Converged (0)')
    axes[1, 2].set_title('Convergence Status')
    axes[1, 2].set_ylim(0, 1.2)
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add status labels
    for i, status in enumerate(conv_status):
        axes[1, 2].text(i, 0.5, status, ha='center', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('prosody_diagnosis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main diagnostic function."""
    print("=== PROSODY ISSUE DIAGNOSIS ===")
    print("Comparing VCTK (working) vs Prosody (failing) features")
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    (vctk_embeddings, vctk_labels), (prosody_embeddings, prosody_emotion_labels, prosody_speaker_labels) = load_data()
    
    # Analyze data characteristics
    print("\n=== VCTK DATA ANALYSIS ===")
    vctk_characteristics = analyze_data_characteristics(vctk_embeddings, vctk_labels, "VCTK")
    
    print("\n=== PROSODY DATA ANALYSIS ===")
    prosody_characteristics = analyze_data_characteristics(prosody_embeddings, prosody_emotion_labels, "Prosody")
    
    # Test MI convergence
    print("\n=== VCTK MI CONVERGENCE TEST ===")
    vctk_results = test_mi_convergence(vctk_embeddings, vctk_labels, "VCTK", device)
    vctk_results['characteristics'] = vctk_characteristics
    
    print("\n=== PROSODY MI CONVERGENCE TEST ===")
    prosody_results = test_mi_convergence(prosody_embeddings, prosody_emotion_labels, "Prosody", device)
    prosody_results['characteristics'] = prosody_characteristics
    
    # Summary
    print("\n=== DIAGNOSTIC SUMMARY ===")
    print(f"VCTK Final MI: {vctk_results['final_mi']:.4f} ({'✓' if vctk_results['final_mi'] > 0 else '✗'})")
    print(f"Prosody Final MI: {prosody_results['final_mi']:.4f} ({'✓' if prosody_results['final_mi'] > 0 else '✗'})")
    print(f"VCTK Converged: {'✓' if vctk_results['converged'] else '✗'}")
    print(f"Prosody Converged: {'✓' if prosody_results['converged'] else '✗'}")
    
    # Identify potential issues
    print("\n=== POTENTIAL ISSUES ===")
    
    if prosody_characteristics['nan_count'] > 0:
        print(f"✗ Prosody has {prosody_characteristics['nan_count']} NaN values")
    
    if prosody_characteristics['inf_count'] > 0:
        print(f"✗ Prosody has {prosody_characteristics['inf_count']} Inf values")
    
    if prosody_characteristics['constant_dims'] > 0:
        print(f"✗ Prosody has {prosody_characteristics['constant_dims']} constant dimensions")
    
    if prosody_characteristics['avg_correlation'] < vctk_characteristics['avg_correlation']:
        print(f"✗ Prosody has lower average correlation ({prosody_characteristics['avg_correlation']:.4f}) than VCTK ({vctk_characteristics['avg_correlation']:.4f})")
    
    if prosody_characteristics['std'] < vctk_characteristics['std']:
        print(f"✗ Prosody has lower variance ({prosody_characteristics['std']:.4f}) than VCTK ({vctk_characteristics['std']:.4f})")
    
    # Plot diagnostics
    plot_diagnostics(vctk_results, prosody_results)
    
    print("\n=== CONCLUSION ===")
    if prosody_results['final_mi'] > 0:
        print("✓ Prosody MI estimation is working! The issue might be elsewhere.")
    else:
        print("✗ Prosody MI estimation is failing. Check the diagnostic plots for clues.")

if __name__ == "__main__":
    main()
