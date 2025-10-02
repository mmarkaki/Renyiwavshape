#!/usr/bin/env python3
"""
Generate figures 2, 3, and 4 from the WavShape paper using real VCTK data.
This script loads the trained model and generates the privacy-utility trade-off figures.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from pathlib import Path
import argparse
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_trained_model_and_data(experiment_dir: Path):
    """Load the trained model and data from the experiment directory."""
    print(f"Loading trained model from {experiment_dir}")
    
    # Load the trained encoder
    encoder_path = experiment_dir / "encoder.pt"
    if not encoder_path.exists():
        raise FileNotFoundError(f"Encoder model not found at {encoder_path}")
    
    # Load encoder state dict
    encoder_state = torch.load(encoder_path, map_location='cpu')
    
    # Create encoder model (same architecture as training)
    from src.models.models_to_train import DenseEncoder
    encoder = DenseEncoder(
        in_dim=512,
        hidden_dims=[256, 128],
        out_dim=64
    )
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    
    # Load the real VCTK data
    data_dir = Path("data/vctk_real_demographics")
    embeddings = np.load(data_dir / "embeddings.npy")
    age_labels = np.load(data_dir / "age_labels.npy")
    gender_labels = np.load(data_dir / "gender_labels.npy")
    accent_labels = np.load(data_dir / "accent_labels.npy")
    speaker_labels = np.load(data_dir / "speaker_labels.npy")
    
    print(f"Loaded {len(embeddings)} samples")
    print(f"Age range: {age_labels.min()} - {age_labels.max()}")
    print(f"Gender distribution: {np.bincount(gender_labels)}")
    print(f"Accent distribution: {np.bincount(accent_labels)}")
    print(f"Number of speakers: {len(np.unique(speaker_labels))}")
    
    return encoder, embeddings, age_labels, gender_labels, accent_labels, speaker_labels

def generate_embeddings(encoder, embeddings):
    """Generate compressed embeddings using the trained encoder."""
    print("Generating compressed embeddings...")
    
    with torch.no_grad():
        # Convert to tensor and process in batches
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
        batch_size = 1000
        
        compressed_embeddings = []
        for i in range(0, len(embeddings_tensor), batch_size):
            batch = embeddings_tensor[i:i+batch_size]
            compressed_batch = encoder(batch)
            compressed_embeddings.append(compressed_batch.numpy())
        
        compressed_embeddings = np.vstack(compressed_embeddings)
    
    print(f"Compressed embeddings shape: {compressed_embeddings.shape}")
    return compressed_embeddings

def generate_figure_2(original_embeddings, compressed_embeddings, age_labels, gender_labels, accent_labels, output_dir: Path):
    """Generate Figure 2: t-SNE visualization of original and compressed embeddings colored by gender, age, and accent."""
    print("Generating Figure 2: t-SNE visualization...")
    
    # Sample a subset for t-SNE (it's computationally expensive)
    n_samples = min(1000, len(compressed_embeddings))
    indices = np.random.choice(len(compressed_embeddings), n_samples, replace=False)
    
    sample_original = original_embeddings[indices]
    sample_compressed = compressed_embeddings[indices]
    sample_genders = gender_labels[indices]
    sample_ages = age_labels[indices]
    sample_accents = accent_labels[indices]
    
    # Compute t-SNE for both original and compressed embeddings
    print("Computing t-SNE for original embeddings...")
    tsne_original = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results_original = tsne_original.fit_transform(sample_original)
    
    print("Computing t-SNE for compressed embeddings...")
    tsne_compressed = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results_compressed = tsne_compressed.fit_transform(sample_compressed)
    
    # Create the figure with 3x2 subplots (gender, age, accent)
    fig, axes = plt.subplots(3, 2, figsize=(20, 24))
    
    # Original embeddings - Gender visualization (utility task)
    colors = ['red', 'blue']
    gender_names = ['Male', 'Female']
    for gender in [0, 1]:
        mask = sample_genders == gender
        axes[0, 0].scatter(tsne_results_original[mask, 0], tsne_results_original[mask, 1], 
                          c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    
    axes[0, 0].set_title('Original Whisper: Colored by Gender (Utility)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('t-SNE 1')
    axes[0, 0].set_ylabel('t-SNE 2')
    axes[0, 0].legend()
    
    # Original embeddings - Age visualization (privacy task)
    scatter1 = axes[0, 1].scatter(tsne_results_original[:, 0], tsne_results_original[:, 1], 
                                 c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    axes[0, 1].set_title('Original Whisper: Colored by Age (Privacy)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('t-SNE 1')
    axes[0, 1].set_ylabel('t-SNE 2')
    cbar1 = plt.colorbar(scatter1, ax=axes[0, 1])
    cbar1.set_label('Age', rotation=270, labelpad=20)
    
    # Original embeddings - Accent visualization (privacy task)
    scatter2 = axes[1, 0].scatter(tsne_results_original[:, 0], tsne_results_original[:, 1], 
                                 c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    axes[1, 0].set_title('Original Whisper: Colored by Accent (Privacy)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('t-SNE 1')
    axes[1, 0].set_ylabel('t-SNE 2')
    cbar2 = plt.colorbar(scatter2, ax=axes[1, 0])
    cbar2.set_label('Accent', rotation=270, labelpad=20)
    
    # Compressed embeddings - Gender visualization (utility task)
    for gender in [0, 1]:
        mask = sample_genders == gender
        axes[1, 1].scatter(tsne_results_compressed[mask, 0], tsne_results_compressed[mask, 1], 
                          c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    
    axes[1, 1].set_title('WavShape Compressed: Colored by Gender (Utility)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('t-SNE 1')
    axes[1, 1].set_ylabel('t-SNE 2')
    axes[1, 1].legend()
    
    # Compressed embeddings - Age visualization (privacy task)
    scatter3 = axes[2, 0].scatter(tsne_results_compressed[:, 0], tsne_results_compressed[:, 1], 
                                 c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    axes[2, 0].set_title('WavShape Compressed: Colored by Age (Privacy)', fontsize=14, fontweight='bold')
    axes[2, 0].set_xlabel('t-SNE 1')
    axes[2, 0].set_ylabel('t-SNE 2')
    cbar3 = plt.colorbar(scatter3, ax=axes[2, 0])
    cbar3.set_label('Age', rotation=270, labelpad=20)
    
    # Compressed embeddings - Accent visualization (privacy task)
    scatter4 = axes[2, 1].scatter(tsne_results_compressed[:, 0], tsne_results_compressed[:, 1], 
                                 c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    axes[2, 1].set_title('WavShape Compressed: Colored by Accent (Privacy)', fontsize=14, fontweight='bold')
    axes[2, 1].set_xlabel('t-SNE 1')
    axes[2, 1].set_ylabel('t-SNE 2')
    cbar4 = plt.colorbar(scatter4, ax=axes[2, 1])
    cbar4.set_label('Accent', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / "figure_2_tsne_real_data.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "figure_2_tsne_real_data.pdf", bbox_inches='tight')
    plt.show()
    
    print(f"Figure 2 saved to {output_dir}")

def generate_figure_3(original_embeddings, compressed_embeddings, gender_labels, age_labels, accent_labels, output_dir: Path):
    """Generate Figure 3: ROC curves for gender classification and privacy metrics for age and accent."""
    print("Generating Figure 3: ROC curves for gender and privacy metrics...")
    
    from sklearn.metrics import roc_curve, auc, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from scipy.stats import pearsonr
    
    # Create the figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    
    # Gender classification ROC curves (utility task)
    X_train, X_test, y_gender_train, y_gender_test = train_test_split(
        original_embeddings, gender_labels, test_size=0.3, random_state=42
    )
    
    # Original embeddings - Gender
    gender_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    gender_clf_orig.fit(X_train, y_gender_train)
    gender_proba_orig = gender_clf_orig.predict_proba(X_test)[:, 1]
    fpr_orig, tpr_orig, _ = roc_curve(y_gender_test, gender_proba_orig)
    auc_orig = auc(fpr_orig, tpr_orig)
    
    # Compressed embeddings - Gender
    X_train, X_test, y_gender_train, y_gender_test = train_test_split(
        compressed_embeddings, gender_labels, test_size=0.3, random_state=42
    )
    
    gender_clf_comp = LogisticRegression(random_state=42, max_iter=1000)
    gender_clf_comp.fit(X_train, y_gender_train)
    gender_proba_comp = gender_clf_comp.predict_proba(X_test)[:, 1]
    fpr_comp, tpr_comp, _ = roc_curve(y_gender_test, gender_proba_comp)
    auc_comp = auc(fpr_comp, tpr_comp)
    
    # Plot gender ROC curves
    axes[0, 0].plot(fpr_orig, tpr_orig, 'b-', linewidth=2, label=f'Original Whisper (AUC = {auc_orig:.3f})')
    axes[0, 0].plot(fpr_comp, tpr_comp, 'r-', linewidth=2, label=f'WavShape Compressed (AUC = {auc_comp:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('Gender Classification ROC Curves (Utility)', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Age prediction correlation (privacy task)
    X_train, X_test, y_age_train, y_age_test = train_test_split(
        original_embeddings, age_labels, test_size=0.3, random_state=42
    )
    
    # Original embeddings - Age
    age_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    age_clf_orig.fit(X_train, y_age_train)
    age_pred_orig = age_clf_orig.predict(X_test)
    corr_orig_age, _ = pearsonr(y_age_test, age_pred_orig)
    
    # Compressed embeddings - Age
    X_train, X_test, y_age_train, y_age_test = train_test_split(
        compressed_embeddings, age_labels, test_size=0.3, random_state=42
    )
    
    age_clf_comp = LogisticRegression(random_state=42, max_iter=1000)
    age_clf_comp.fit(X_train, y_age_train)
    age_pred_comp = age_clf_comp.predict(X_test)
    corr_comp_age, _ = pearsonr(y_age_test, age_pred_comp)
    
    # Accent classification AUC (privacy task)
    X_train, X_test, y_accent_train, y_accent_test = train_test_split(
        original_embeddings, accent_labels, test_size=0.3, random_state=42
    )
    
    # Original embeddings - Accent
    accent_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    accent_clf_orig.fit(X_train, y_accent_train)
    accent_proba_orig = accent_clf_orig.predict_proba(X_test)
    auc_orig_accent = roc_auc_score(y_accent_test, accent_proba_orig, multi_class='ovr', average='macro')
    
    # Compressed embeddings - Accent
    X_train, X_test, y_accent_train, y_accent_test = train_test_split(
        compressed_embeddings, accent_labels, test_size=0.3, random_state=42
    )
    
    accent_clf_comp = LogisticRegression(random_state=42, max_iter=1000)
    accent_clf_comp.fit(X_train, y_accent_train)
    accent_proba_comp = accent_clf_comp.predict_proba(X_test)
    auc_comp_accent = roc_auc_score(y_accent_test, accent_proba_comp, multi_class='ovr', average='macro')
    
    # Plot age correlation comparison
    categories = ['Original Whisper', 'WavShape Compressed']
    corr_values = [abs(corr_orig_age), abs(corr_comp_age)]
    colors = ['blue', 'red']
    
    bars1 = axes[0, 1].bar(categories, corr_values, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Age Correlation (|r|)')
    axes[0, 1].set_title('Age Prediction Correlation (Privacy)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, corr_values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Add random baseline
    axes[0, 1].axhline(y=0.0, color='green', linestyle='--', alpha=0.7, label='No correlation (0.0)')
    axes[0, 1].legend()
    
    # Plot accent AUC comparison
    auc_values = [auc_orig_accent, auc_comp_accent]
    bars2 = axes[1, 0].bar(categories, auc_values, color=colors, alpha=0.7)
    axes[1, 0].set_ylabel('AUC Score')
    axes[1, 0].set_title('Accent Classification AUC (Privacy)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, auc_values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Add random baseline
    axes[1, 0].axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Random (0.5)')
    axes[1, 0].legend()
    
    # Combined privacy metrics
    privacy_metrics = ['Age Correlation', 'Accent AUC']
    orig_values = [abs(corr_orig_age), auc_orig_accent]
    comp_values = [abs(corr_comp_age), auc_comp_accent]
    
    x = np.arange(len(privacy_metrics))
    width = 0.35
    
    bars3 = axes[1, 1].bar(x - width/2, orig_values, width, label='Original Whisper', color='blue', alpha=0.7)
    bars4 = axes[1, 1].bar(x + width/2, comp_values, width, label='WavShape Compressed', color='red', alpha=0.7)
    
    axes[1, 1].set_ylabel('Privacy Leakage Score')
    axes[1, 1].set_title('Combined Privacy Metrics', fontsize=14, fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(privacy_metrics)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "figure_3_roc_curves_real_data.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "figure_3_roc_curves_real_data.pdf", bbox_inches='tight')
    plt.show()
    
    print(f"Figure 3 saved to {output_dir}")
    print(f"Gender Classification - Original: {auc_orig:.3f}, Compressed: {auc_comp:.3f}")
    print(f"Age Prediction - Original: {corr_orig_age:.3f}, Compressed: {corr_comp_age:.3f}")
    print(f"Accent Classification - Original: {auc_orig_accent:.3f}, Compressed: {auc_comp_accent:.3f}")

def generate_figure_4(experiment_dir: Path, output_dir: Path):
    """Generate Figure 4: Utility and Privacy MI over training epochs."""
    print("Generating Figure 4: MI values over training epochs...")
    
    # Parse the training log to extract MI values
    log_file = experiment_dir / "train.log"
    
    if not log_file.exists():
        print(f"Warning: Training log not found at {log_file}")
        return
    
    # Extract MI values from log
    epochs = []
    utility_mi = []
    privacy_mi = []
    
    with open(log_file, 'r') as f:
        for line in f:
            if "Utility MI I(T(x); L(x)):" in line:
                # Extract epoch and utility MI
                parts = line.split()
                # Find the epoch number (look for "Epoch: X")
                epoch = None
                for i, part in enumerate(parts):
                    if part == "Epoch:" and i + 1 < len(parts):
                        epoch = int(parts[i + 1].replace(':', ''))
                        break
                if epoch is not None:
                    # Find the MI value (look for the number after the colon)
                    mi_value = float(parts[-1])
                    epochs.append(epoch)
                    utility_mi.append(mi_value)
            elif "Privacy MI I(T(x); S(x)):" in line:
                # Extract privacy MI
                parts = line.split()
                mi_value = float(parts[-1])
                privacy_mi.append(mi_value)
    
    # Ensure we have matching lengths
    min_len = min(len(epochs), len(utility_mi), len(privacy_mi))
    epochs = epochs[:min_len]
    utility_mi = utility_mi[:min_len]
    privacy_mi = privacy_mi[:min_len]
    
    # Create the figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot utility MI over epochs
    ax1.plot(epochs, utility_mi, 'b-', linewidth=2, marker='o', markersize=4, label='Utility MI (Gender)')
    ax1.set_xlabel('Training Epoch')
    ax1.set_ylabel('Mutual Information')
    ax1.set_title('Utility MI: I(T(x); L(x)) - Gender Classification', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Add final value annotation
    final_utility = utility_mi[-1]
    ax1.annotate(f'Final: {final_utility:.3f}', 
                xy=(epochs[-1], final_utility), 
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Plot privacy MI over epochs
    ax2.plot(epochs, privacy_mi, 'r-', linewidth=2, marker='s', markersize=4, label='Privacy MI (Accent)')
    ax2.set_xlabel('Training Epoch')
    ax2.set_ylabel('Mutual Information')
    ax2.set_title('Privacy MI: I(T(x); S(x)) - Accent Classification', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add final value annotation
    final_privacy = privacy_mi[-1]
    ax2.annotate(f'Final: {final_privacy:.3f}', 
                xy=(epochs[-1], final_privacy), 
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    plt.savefig(output_dir / "figure_4_mi_epochs_real_data.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "figure_4_mi_epochs_real_data.pdf", bbox_inches='tight')
    plt.show()
    
    print(f"Figure 4 saved to {output_dir}")
    print(f"Utility MI progression: {utility_mi[0]:.3f} → {utility_mi[-1]:.3f}")
    print(f"Privacy MI progression: {privacy_mi[0]:.3f} → {privacy_mi[-1]:.3f}")
    print(f"Privacy-Utility Trade-off: {privacy_mi[-1]/utility_mi[-1]:.3f}")

def main():
    parser = argparse.ArgumentParser(description="Generate figures with real VCTK data")
    parser.add_argument("--experiment_dir", type=str, 
                       default="exps/training/2025-09-22_14-47-33",
                       help="Path to the experiment directory")
    parser.add_argument("--output_dir", type=str, default="figures_real_data",
                       help="Output directory for figures")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load trained model and data
    experiment_dir = Path(args.experiment_dir)
    encoder, embeddings, age_labels, gender_labels, accent_labels, speaker_labels = load_trained_model_and_data(experiment_dir)
    
    # Generate compressed embeddings
    compressed_embeddings = generate_embeddings(encoder, embeddings)
    
    # Generate all figures
    print("\n" + "="*60)
    print("GENERATING FIGURES WITH REAL VCTK DATA")
    print("="*60)
    
    generate_figure_2(embeddings, compressed_embeddings, age_labels, gender_labels, accent_labels, output_dir)
    generate_figure_3(embeddings, compressed_embeddings, gender_labels, age_labels, accent_labels, output_dir)
    generate_figure_4(experiment_dir, output_dir)
    
    print("\n" + "="*60)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print(f"Figures saved to: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
