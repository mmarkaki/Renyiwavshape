#!/usr/bin/env python3
"""
Correct comparison of MINE vs Renyi MINE v3 using actual mutual information estimation.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr
import argparse

# Import the MI estimators
from mi_estimators_new import R_MINE_VAR_v2
from src.mine import MutualInformationEstimator, Mine


def load_trained_models_and_data():
    """Load both trained models and the VCTK data."""
    print("Loading trained models and data...")
    
    # Load VCTK data
    data_dir = Path("data/vctk_real_demographics")
    embeddings = np.load(data_dir / "embeddings.npy")
    age_labels = np.load(data_dir / "age_labels.npy")
    gender_labels = np.load(data_dir / "gender_labels.npy")
    accent_labels = np.load(data_dir / "accent_labels.npy")
    speaker_labels = np.load(data_dir / "speaker_labels.npy")
    
    print(f"Loaded {len(embeddings)} samples")
    print(f"Age range: {age_labels.min()} - {age_labels.max()}")
    print(f"Gender distribution: {np.bincount(gender_labels)}")
    print(f"Accent distribution: {np.unique(accent_labels)}")
    print(f"Number of speakers: {len(np.unique(speaker_labels))}")
    
    # Load MINE model
    mine_encoder_path = Path("exps/training/2025-09-22_16-56-10/encoder.pt")
    mine_encoder_state = torch.load(mine_encoder_path)
    
    # Load Renyi MINE v3 model
    renyi_encoder_path = Path("exps/training/wavshape-main/encoder.pt")
    renyi_encoder_state = torch.load(renyi_encoder_path)
    
    # Initialize encoder models
    from src.models.models_to_train import DenseEncoder
    mine_encoder = DenseEncoder(in_dim=512, hidden_dims=[256, 128], out_dim=64)
    renyi_encoder = DenseEncoder(in_dim=512, hidden_dims=[256, 128], out_dim=64)
    
    mine_encoder.load_state_dict(mine_encoder_state)
    renyi_encoder.load_state_dict(renyi_encoder_state)
    
    mine_encoder.eval()
    renyi_encoder.eval()
    
    # Generate compressed embeddings
    with torch.no_grad():
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
        mine_embeddings = mine_encoder(embeddings_tensor).numpy()
        renyi_embeddings = renyi_encoder(embeddings_tensor).numpy()
    
    print(f"MINE embeddings shape: {mine_embeddings.shape}")
    print(f"Renyi MINE v3 embeddings shape: {renyi_embeddings.shape}")
    
    return (embeddings, mine_embeddings, renyi_embeddings, 
            age_labels, gender_labels, accent_labels, speaker_labels)


def estimate_mi_with_mine(embeddings, labels, device='cpu'):
    """Estimate MI using the original MINE approach."""
    # Convert to tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    
    if len(labels_tensor.shape) == 1:
        labels_tensor = labels_tensor.unsqueeze(1)
    
    # Create stats network
    from src.models.models_to_train import MINE_Model
    stats_network = MINE_Model(
        in_dim=embeddings.shape[1] + labels_tensor.shape[1],
        hidden_dims=[64, 32]
    ).to(device)
    
    # Create MINE model
    mine_model = Mine(stats_network=stats_network).to(device)
    
    # Train MINE model
    mine_optimizer = torch.optim.Adam(mine_model.parameters(), lr=1e-3)
    
    for epoch in range(100):  # Quick training
        mine_optimizer.zero_grad()
        
        # Calculate MI
        mi_est = mine_model(embeddings_tensor, labels_tensor)
        
        # Maximize MI (minimize negative MI)
        loss = -mi_est
        loss.backward()
        mine_optimizer.step()
    
    # Final MI estimation
    with torch.no_grad():
        final_mi = mine_model(embeddings_tensor, labels_tensor)
    
    return final_mi.item()


def estimate_mi_with_renyi(embeddings, labels, device='cpu'):
    """Estimate MI using Renyi MINE v3 approach."""
    # Convert to tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    
    if len(labels_tensor.shape) == 1:
        labels_tensor = labels_tensor.unsqueeze(1)
    
    # Create Renyi MINE v3 model
    renyi_model = R_MINE_VAR_v2(
        x_dim=embeddings.shape[1],
        y_dim=labels_tensor.shape[1],
        hidden_size=128,
        hidden_size_ext=64,
        beta_values=[0.5, 1.0, 2.0],
        var_flag=True
    ).to(device)
    
    # Train Renyi MINE model
    renyi_optimizer = torch.optim.Adam(renyi_model.parameters(), lr=1e-3)
    
    for epoch in range(100):  # Quick training
        renyi_optimizer.zero_grad()
        
        # Calculate MI
        mi_est, loss = renyi_model.mi_est(embeddings_tensor, labels_tensor, lambda_VR=0.1)
        
        # Maximize MI (minimize negative MI)
        loss = -mi_est
        loss.backward()
        renyi_optimizer.step()
    
    # Final MI estimation
    with torch.no_grad():
        final_mi, _ = renyi_model.mi_est(embeddings_tensor, labels_tensor, lambda_VR=0.1)
    
    return final_mi.item()


def compare_mi_estimation(embeddings, mine_embeddings, renyi_embeddings, 
                         gender_labels, age_labels, accent_labels, output_dir: Path):
    """Compare MI estimation between original, MINE, and Renyi MINE v3 embeddings."""
    print("Estimating mutual information for all approaches...")
    
    # Prepare privacy labels (age + accent)
    # Normalize age to [0, 1] range
    age_min, age_max = age_labels.min(), age_labels.max()
    age_norm = (age_labels - age_min) / (age_max - age_min)
    
    # Create one-hot encoding for accent
    num_accents = len(np.unique(accent_labels))
    accent_onehot = np.zeros((len(accent_labels), num_accents))
    accent_onehot[np.arange(len(accent_labels)), accent_labels] = 1
    
    # Combine age and accent into privacy labels
    privacy_labels = np.column_stack([age_norm, accent_onehot])
    
    # Estimate MI for utility (gender)
    print("Estimating utility MI (gender)...")
    orig_utility_mi = estimate_mi_with_mine(embeddings, gender_labels)
    mine_utility_mi = estimate_mi_with_mine(mine_embeddings, gender_labels)
    renyi_utility_mi = estimate_mi_with_renyi(renyi_embeddings, gender_labels)
    
    # Estimate MI for privacy (age + accent)
    print("Estimating privacy MI (age + accent)...")
    orig_privacy_mi = estimate_mi_with_mine(embeddings, privacy_labels)
    mine_privacy_mi = estimate_mi_with_mine(mine_embeddings, privacy_labels)
    renyi_privacy_mi = estimate_mi_with_renyi(renyi_embeddings, privacy_labels)
    
    # Print results
    print("\n" + "="*80)
    print("MUTUAL INFORMATION COMPARISON (CORRECTED)")
    print("="*80)
    print(f"Utility MI (Gender Classification):")
    print(f"  Original Whisper: {orig_utility_mi:.4f}")
    print(f"  MINE:            {mine_utility_mi:.4f}")
    print(f"  Renyi MINE v3:   {renyi_utility_mi:.4f}")
    print()
    print(f"Privacy MI (Age + Accent Classification):")
    print(f"  Original Whisper: {orig_privacy_mi:.4f}")
    print(f"  MINE:            {mine_privacy_mi:.4f}")
    print(f"  Renyi MINE v3:   {renyi_privacy_mi:.4f}")
    print()
    print(f"Privacy-Utility Trade-off (Privacy MI / Utility MI):")
    print(f"  MINE:            {mine_privacy_mi/mine_utility_mi:.4f}")
    print(f"  Renyi MINE v3:   {renyi_privacy_mi/renyi_utility_mi:.4f}")
    print("="*80)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Utility MI comparison
    methods = ['Original', 'MINE', 'Renyi MINE v3']
    utility_mis = [orig_utility_mi, mine_utility_mi, renyi_utility_mi]
    colors = ['blue', 'red', 'green']
    
    bars1 = axes[0, 0].bar(methods, utility_mis, color=colors, alpha=0.7)
    axes[0, 0].set_ylabel('Utility MI: I(T(x); L(x))')
    axes[0, 0].set_title('Utility MI: Gender Classification', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, utility_mis):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Privacy MI comparison
    privacy_mis = [orig_privacy_mi, mine_privacy_mi, renyi_privacy_mi]
    
    bars2 = axes[0, 1].bar(methods, privacy_mis, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Privacy MI: I(T(x); S(x))')
    axes[0, 1].set_title('Privacy MI: Age & Accent Classification', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, privacy_mis):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Privacy-Utility Trade-off
    tradeoffs = [mine_privacy_mi/mine_utility_mi, renyi_privacy_mi/renyi_utility_mi]
    tradeoff_methods = ['MINE', 'Renyi MINE v3']
    tradeoff_colors = ['red', 'green']
    
    bars3 = axes[1, 0].bar(tradeoff_methods, tradeoffs, color=tradeoff_colors, alpha=0.7)
    axes[1, 0].set_ylabel('Privacy-Utility Trade-off')
    axes[1, 0].set_title('Privacy-Utility Trade-off (Lower is Better)', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars3, tradeoffs):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # MI Scale Comparison
    x = np.arange(len(methods))
    width = 0.35
    
    bars4 = axes[1, 1].bar(x - width/2, utility_mis, width, label='Utility MI', color='green', alpha=0.7)
    bars5 = axes[1, 1].bar(x + width/2, privacy_mis, width, label='Privacy MI', color='red', alpha=0.7)
    
    axes[1, 1].set_ylabel('MI Value')
    axes[1, 1].set_title('MI Scale Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(methods)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars4, bars5]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01, 
                           f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "corrected_mi_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "corrected_mi_comparison.pdf", bbox_inches='tight')
    plt.show()
    
    print(f"Corrected MI comparison plot saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Correct MI comparison between MINE and Renyi MINE v3")
    parser.add_argument("--output_dir", type=str, default="comparison_results",
                       help="Output directory for plots")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load data and models
    (embeddings, mine_embeddings, renyi_embeddings, 
     age_labels, gender_labels, accent_labels, speaker_labels) = load_trained_models_and_data()
    
    # Compare MI estimation
    compare_mi_estimation(embeddings, mine_embeddings, renyi_embeddings,
                         gender_labels, age_labels, accent_labels, output_dir)


if __name__ == "__main__":
    main()
