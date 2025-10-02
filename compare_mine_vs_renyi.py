"""
Compare results between MINE and Renyi MINE v3 approaches.
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr
from sklearn.manifold import TSNE

def load_trained_model_and_data(experiment_dir: Path, model_type: str):
    """Load the trained model and data from the experiment directory."""
    print(f"Loading {model_type} model from {experiment_dir}")
    
    # Load the trained encoder
    encoder_path = experiment_dir / "encoder.pt"
    encoder_state = torch.load(encoder_path)
    
    # Initialize encoder model
    from src.models.models_to_train import DenseEncoder
    encoder = DenseEncoder(
        in_dim=512,  # Whisper embedding dimension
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
    with torch.no_grad():
        compressed_embeddings = encoder(torch.tensor(embeddings, dtype=torch.float32))
    return compressed_embeddings.numpy()

def compare_tsne_visualizations(original_embeddings, mine_embeddings, renyi_embeddings, 
                               gender_labels, age_labels, accent_labels, output_dir: Path):
    """Compare t-SNE visualizations between MINE and Renyi MINE v3."""
    print("Generating t-SNE comparison visualizations...")
    
    # Sample a subset for t-SNE (it's computationally expensive)
    n_samples = min(1000, len(original_embeddings))
    indices = np.random.choice(len(original_embeddings), n_samples, replace=False)
    
    sample_original = original_embeddings[indices]
    sample_mine = mine_embeddings[indices]
    sample_renyi = renyi_embeddings[indices]
    sample_genders = gender_labels[indices]
    sample_ages = age_labels[indices]
    sample_accents = accent_labels[indices]
    
    # Compute t-SNE for all three embedding types
    print("Computing t-SNE for original embeddings...")
    tsne_original = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results_original = tsne_original.fit_transform(sample_original)
    
    print("Computing t-SNE for MINE embeddings...")
    tsne_mine = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results_mine = tsne_mine.fit_transform(sample_mine)
    
    print("Computing t-SNE for Renyi MINE v3 embeddings...")
    tsne_renyi = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results_renyi = tsne_renyi.fit_transform(sample_renyi)
    
    # Create the figure with 3x3 subplots (3 methods x 3 attributes)
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    
    # Original embeddings
    # Gender visualization
    colors = ['red', 'blue']
    gender_names = ['Male', 'Female']
    for gender in [0, 1]:
        mask = sample_genders == gender
        axes[0, 0].scatter(tsne_results_original[mask, 0], tsne_results_original[mask, 1], 
                          c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    axes[0, 0].set_title('Original Whisper: Gender', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('t-SNE 1')
    axes[0, 0].set_ylabel('t-SNE 2')
    axes[0, 0].legend()
    
    # Age visualization
    scatter1 = axes[0, 1].scatter(tsne_results_original[:, 0], tsne_results_original[:, 1], 
                                 c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    axes[0, 1].set_title('Original Whisper: Age', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('t-SNE 1')
    axes[0, 1].set_ylabel('t-SNE 2')
    cbar1 = plt.colorbar(scatter1, ax=axes[0, 1])
    cbar1.set_label('Age', rotation=270, labelpad=20)
    
    # Accent visualization
    scatter2 = axes[0, 2].scatter(tsne_results_original[:, 0], tsne_results_original[:, 1], 
                                 c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    axes[0, 2].set_title('Original Whisper: Accent', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('t-SNE 1')
    axes[0, 2].set_ylabel('t-SNE 2')
    cbar2 = plt.colorbar(scatter2, ax=axes[0, 2])
    cbar2.set_label('Accent', rotation=270, labelpad=20)
    
    # MINE embeddings
    # Gender visualization
    for gender in [0, 1]:
        mask = sample_genders == gender
        axes[1, 0].scatter(tsne_results_mine[mask, 0], tsne_results_mine[mask, 1], 
                          c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    axes[1, 0].set_title('MINE: Gender', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('t-SNE 1')
    axes[1, 0].set_ylabel('t-SNE 2')
    axes[1, 0].legend()
    
    # Age visualization
    scatter3 = axes[1, 1].scatter(tsne_results_mine[:, 0], tsne_results_mine[:, 1], 
                                 c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    axes[1, 1].set_title('MINE: Age', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('t-SNE 1')
    axes[1, 1].set_ylabel('t-SNE 2')
    cbar3 = plt.colorbar(scatter3, ax=axes[1, 1])
    cbar3.set_label('Age', rotation=270, labelpad=20)
    
    # Accent visualization
    scatter4 = axes[1, 2].scatter(tsne_results_mine[:, 0], tsne_results_mine[:, 1], 
                                 c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    axes[1, 2].set_title('MINE: Accent', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('t-SNE 1')
    axes[1, 2].set_ylabel('t-SNE 2')
    cbar4 = plt.colorbar(scatter4, ax=axes[1, 2])
    cbar4.set_label('Accent', rotation=270, labelpad=20)
    
    # Renyi MINE v3 embeddings
    # Gender visualization
    for gender in [0, 1]:
        mask = sample_genders == gender
        axes[2, 0].scatter(tsne_results_renyi[mask, 0], tsne_results_renyi[mask, 1], 
                          c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    axes[2, 0].set_title('Renyi MINE v3: Gender', fontsize=14, fontweight='bold')
    axes[2, 0].set_xlabel('t-SNE 1')
    axes[2, 0].set_ylabel('t-SNE 2')
    axes[2, 0].legend()
    
    # Age visualization
    scatter5 = axes[2, 1].scatter(tsne_results_renyi[:, 0], tsne_results_renyi[:, 1], 
                                 c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    axes[2, 1].set_title('Renyi MINE v3: Age', fontsize=14, fontweight='bold')
    axes[2, 1].set_xlabel('t-SNE 1')
    axes[2, 1].set_ylabel('t-SNE 2')
    cbar5 = plt.colorbar(scatter5, ax=axes[2, 1])
    cbar5.set_label('Age', rotation=270, labelpad=20)
    
    # Accent visualization
    scatter6 = axes[2, 2].scatter(tsne_results_renyi[:, 0], tsne_results_renyi[:, 1], 
                                 c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    axes[2, 2].set_title('Renyi MINE v3: Accent', fontsize=14, fontweight='bold')
    axes[2, 2].set_xlabel('t-SNE 1')
    axes[2, 2].set_ylabel('t-SNE 2')
    cbar6 = plt.colorbar(scatter6, ax=axes[2, 2])
    cbar6.set_label('Accent', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / "tsne_comparison_mine_vs_renyi.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "tsne_comparison_mine_vs_renyi.pdf", bbox_inches='tight')
    plt.show()
    
    print("t-SNE comparison visualization saved!")

def compare_classification_performance(original_embeddings, mine_embeddings, renyi_embeddings, 
                                     gender_labels, age_labels, accent_labels, output_dir: Path):
    """Compare classification performance between MINE and Renyi MINE v3."""
    print("Comparing classification performance...")
    
    # Create the figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Gender classification (utility task)
    X_train, X_test, y_gender_train, y_gender_test = train_test_split(
        original_embeddings, gender_labels, test_size=0.3, random_state=42
    )
    
    # Original embeddings - Gender
    gender_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    gender_clf_orig.fit(X_train, y_gender_train)
    gender_proba_orig = gender_clf_orig.predict_proba(X_test)[:, 1]
    fpr_orig, tpr_orig, _ = roc_curve(y_gender_test, gender_proba_orig)
    auc_orig = auc(fpr_orig, tpr_orig)
    
    # MINE embeddings - Gender
    X_train, X_test, y_gender_train, y_gender_test = train_test_split(
        mine_embeddings, gender_labels, test_size=0.3, random_state=42
    )
    gender_clf_mine = LogisticRegression(random_state=42, max_iter=1000)
    gender_clf_mine.fit(X_train, y_gender_train)
    gender_proba_mine = gender_clf_mine.predict_proba(X_test)[:, 1]
    fpr_mine, tpr_mine, _ = roc_curve(y_gender_test, gender_proba_mine)
    auc_mine = auc(fpr_mine, tpr_mine)
    
    # Renyi MINE embeddings - Gender
    X_train, X_test, y_gender_train, y_gender_test = train_test_split(
        renyi_embeddings, gender_labels, test_size=0.3, random_state=42
    )
    gender_clf_renyi = LogisticRegression(random_state=42, max_iter=1000)
    gender_clf_renyi.fit(X_train, y_gender_train)
    gender_proba_renyi = gender_clf_renyi.predict_proba(X_test)[:, 1]
    fpr_renyi, tpr_renyi, _ = roc_curve(y_gender_test, gender_proba_renyi)
    auc_renyi = auc(fpr_renyi, tpr_renyi)
    
    # Plot gender ROC curves
    axes[0, 0].plot(fpr_orig, tpr_orig, 'b-', linewidth=2, label=f'Original Whisper (AUC = {auc_orig:.3f})')
    axes[0, 0].plot(fpr_mine, tpr_mine, 'r-', linewidth=2, label=f'MINE (AUC = {auc_mine:.3f})')
    axes[0, 0].plot(fpr_renyi, tpr_renyi, 'g-', linewidth=2, label=f'Renyi MINE v3 (AUC = {auc_renyi:.3f})')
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
    
    # MINE embeddings - Age
    X_train, X_test, y_age_train, y_age_test = train_test_split(
        mine_embeddings, age_labels, test_size=0.3, random_state=42
    )
    age_clf_mine = LogisticRegression(random_state=42, max_iter=1000)
    age_clf_mine.fit(X_train, y_age_train)
    age_pred_mine = age_clf_mine.predict(X_test)
    corr_mine_age, _ = pearsonr(y_age_test, age_pred_mine)
    
    # Renyi MINE embeddings - Age
    X_train, X_test, y_age_train, y_age_test = train_test_split(
        renyi_embeddings, age_labels, test_size=0.3, random_state=42
    )
    age_clf_renyi = LogisticRegression(random_state=42, max_iter=1000)
    age_clf_renyi.fit(X_train, y_age_train)
    age_pred_renyi = age_clf_renyi.predict(X_test)
    corr_renyi_age, _ = pearsonr(y_age_test, age_pred_renyi)
    
    # Plot age correlation comparison
    categories = ['Original Whisper', 'MINE', 'Renyi MINE v3']
    corr_values = [abs(corr_orig_age), abs(corr_mine_age), abs(corr_renyi_age)]
    colors = ['blue', 'red', 'green']
    
    bars1 = axes[0, 1].bar(categories, corr_values, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Age Correlation (|r|)')
    axes[0, 1].set_title('Age Prediction Correlation (Privacy)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, corr_values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Accent classification AUC (privacy task)
    X_train, X_test, y_accent_train, y_accent_test = train_test_split(
        original_embeddings, accent_labels, test_size=0.3, random_state=42
    )
    
    # Original embeddings - Accent
    accent_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    accent_clf_orig.fit(X_train, y_accent_train)
    accent_proba_orig = accent_clf_orig.predict_proba(X_test)
    auc_orig_accent = roc_auc_score(y_accent_test, accent_proba_orig, multi_class='ovr', average='macro')
    
    # MINE embeddings - Accent
    X_train, X_test, y_accent_train, y_accent_test = train_test_split(
        mine_embeddings, accent_labels, test_size=0.3, random_state=42
    )
    accent_clf_mine = LogisticRegression(random_state=42, max_iter=1000)
    accent_clf_mine.fit(X_train, y_accent_train)
    accent_proba_mine = accent_clf_mine.predict_proba(X_test)
    auc_mine_accent = roc_auc_score(y_accent_test, accent_proba_mine, multi_class='ovr', average='macro')
    
    # Renyi MINE embeddings - Accent
    X_train, X_test, y_accent_train, y_accent_test = train_test_split(
        renyi_embeddings, accent_labels, test_size=0.3, random_state=42
    )
    accent_clf_renyi = LogisticRegression(random_state=42, max_iter=1000)
    accent_clf_renyi.fit(X_train, y_accent_train)
    accent_proba_renyi = accent_clf_renyi.predict_proba(X_test)
    auc_renyi_accent = roc_auc_score(y_accent_test, accent_proba_renyi, multi_class='ovr', average='macro')
    
    # Plot accent AUC comparison
    auc_values = [auc_orig_accent, auc_mine_accent, auc_renyi_accent]
    bars2 = axes[0, 2].bar(categories, auc_values, color=colors, alpha=0.7)
    axes[0, 2].set_ylabel('AUC Score')
    axes[0, 2].set_title('Accent Classification AUC (Privacy)', fontsize=14, fontweight='bold')
    axes[0, 2].set_ylim(0, 1)
    axes[0, 2].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, auc_values):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Combined utility metrics
    utility_metrics = ['Gender AUC', 'Age Correlation', 'Accent AUC']
    orig_values = [auc_orig, abs(corr_orig_age), auc_orig_accent]
    mine_values = [auc_mine, abs(corr_mine_age), auc_mine_accent]
    renyi_values = [auc_renyi, abs(corr_renyi_age), auc_renyi_accent]
    
    x = np.arange(len(utility_metrics))
    width = 0.25
    
    bars3 = axes[1, 0].bar(x - width, orig_values, width, label='Original Whisper', color='blue', alpha=0.7)
    bars4 = axes[1, 0].bar(x, mine_values, width, label='MINE', color='red', alpha=0.7)
    bars5 = axes[1, 0].bar(x + width, renyi_values, width, label='Renyi MINE v3', color='green', alpha=0.7)
    
    axes[1, 0].set_ylabel('Performance Score')
    axes[1, 0].set_title('Combined Performance Metrics', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(utility_metrics)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Privacy-Utility Trade-off
    privacy_scores = [abs(corr_orig_age) + auc_orig_accent, 
                     abs(corr_mine_age) + auc_mine_accent, 
                     abs(corr_renyi_age) + auc_renyi_accent]
    utility_scores = [auc_orig, auc_mine, auc_renyi]
    
    axes[1, 1].scatter(privacy_scores, utility_scores, c=colors, s=100, alpha=0.7)
    for i, method in enumerate(categories):
        axes[1, 1].annotate(method, (privacy_scores[i], utility_scores[i]), 
                           xytext=(5, 5), textcoords='offset points')
    
    axes[1, 1].set_xlabel('Privacy Leakage (Age + Accent)')
    axes[1, 1].set_ylabel('Utility Performance (Gender AUC)')
    axes[1, 1].set_title('Privacy-Utility Trade-off', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Summary table
    axes[1, 2].axis('off')
    table_data = [
        ['Method', 'Gender AUC', 'Age |r|', 'Accent AUC', 'Privacy Score'],
        ['Original', f'{auc_orig:.3f}', f'{abs(corr_orig_age):.3f}', f'{auc_orig_accent:.3f}', f'{privacy_scores[0]:.3f}'],
        ['MINE', f'{auc_mine:.3f}', f'{abs(corr_mine_age):.3f}', f'{auc_mine_accent:.3f}', f'{privacy_scores[1]:.3f}'],
        ['Renyi MINE v3', f'{auc_renyi:.3f}', f'{abs(corr_renyi_age):.3f}', f'{auc_renyi_accent:.3f}', f'{privacy_scores[2]:.3f}']
    ]
    
    table = axes[1, 2].table(cellText=table_data[1:], colLabels=table_data[0], 
                            cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    axes[1, 2].set_title('Performance Summary', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "mine_vs_renyi_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "mine_vs_renyi_comparison.pdf", bbox_inches='tight')
    plt.show()
    
    # Print summary
    print("\n" + "="*80)
    print("MINE vs RENYI MINE v3 COMPARISON RESULTS")
    print("="*80)
    print(f"Gender Classification (Utility):")
    print(f"  Original Whisper: {auc_orig:.3f}")
    print(f"  MINE:            {auc_mine:.3f}")
    print(f"  Renyi MINE v3:   {auc_renyi:.3f}")
    print(f"\nAge Prediction (Privacy):")
    print(f"  Original Whisper: {abs(corr_orig_age):.3f}")
    print(f"  MINE:            {abs(corr_mine_age):.3f}")
    print(f"  Renyi MINE v3:   {abs(corr_renyi_age):.3f}")
    print(f"\nAccent Classification (Privacy):")
    print(f"  Original Whisper: {auc_orig_accent:.3f}")
    print(f"  MINE:            {auc_mine_accent:.3f}")
    print(f"  Renyi MINE v3:   {auc_renyi_accent:.3f}")
    print(f"\nPrivacy-Utility Trade-off:")
    print(f"  MINE:            {privacy_scores[1]/utility_scores[1]:.3f}")
    print(f"  Renyi MINE v3:   {privacy_scores[2]/utility_scores[2]:.3f}")
    print("="*80)

def main():
    parser = argparse.ArgumentParser(description="Compare MINE vs Renyi MINE v3 results")
    parser.add_argument("--mine_experiment_dir", type=str, 
                       default="exps/training/2025-09-22_16-56-10",
                       help="Path to the MINE experiment directory")
    parser.add_argument("--renyi_experiment_dir", type=str, 
                       default="exps/training/2025-09-22_17-25-50",
                       help="Path to the Renyi MINE v3 experiment directory")
    parser.add_argument("--output_dir", type=str, default="comparison_results",
                       help="Output directory for comparison figures")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load both models and data
    mine_encoder, embeddings, age_labels, gender_labels, accent_labels, speaker_labels = load_trained_model_and_data(
        Path(args.mine_experiment_dir), "MINE"
    )
    
    renyi_encoder, _, _, _, _, _ = load_trained_model_and_data(
        Path(args.renyi_experiment_dir), "Renyi MINE v3"
    )
    
    # Generate compressed embeddings
    print("Generating compressed embeddings...")
    mine_embeddings = generate_embeddings(mine_encoder, embeddings)
    renyi_embeddings = generate_embeddings(renyi_encoder, embeddings)
    
    print(f"MINE embeddings shape: {mine_embeddings.shape}")
    print(f"Renyi MINE v3 embeddings shape: {renyi_embeddings.shape}")
    
    # Compare t-SNE visualizations
    compare_tsne_visualizations(
        embeddings, mine_embeddings, renyi_embeddings,
        gender_labels, age_labels, accent_labels, output_dir
    )
    
    # Compare performance
    compare_classification_performance(
        embeddings, mine_embeddings, renyi_embeddings,
        gender_labels, age_labels, accent_labels, output_dir
    )
    
    print(f"\nComparison results saved to: {output_dir}")

if __name__ == "__main__":
    main()
