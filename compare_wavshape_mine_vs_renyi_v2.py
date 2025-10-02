#!/usr/bin/env python3
"""
Comprehensive comparison between MINE and Renyi MINE v2 WavShape implementations.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import logging
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_vctk_data():
    """Load VCTK data with original Whisper embeddings and labels."""
    logger.info("Loading VCTK data...")
    
    data_dir = Path("data/vctk_real_demographics")
    embeddings = np.load(data_dir / "embeddings.npy")
    age_labels = np.load(data_dir / "age_labels.npy")
    gender_labels = np.load(data_dir / "gender_labels.npy")
    accent_labels = np.load(data_dir / "accent_labels.npy")
    
    logger.info(f"Loaded {len(embeddings)} samples")
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Age range: {age_labels.min()}-{age_labels.max()}")
    logger.info(f"Gender distribution: {np.bincount(gender_labels)}")
    logger.info(f"Accent distribution: {np.unique(accent_labels)}")
    
    return embeddings, age_labels, gender_labels, accent_labels

def load_trained_encoders():
    """Load both trained encoders."""
    logger.info("Loading trained encoders...")
    
    # Load MINE WavShape encoder
    mine_encoder_path = Path("exps/training/2025-09-29_15-21-07/encoder.pt")
    mine_encoder_state = torch.load(mine_encoder_path, map_location='cpu')
    
    # Load Renyi MINE v2 WavShape encoder
    renyi_encoder_path = Path("exps/training/renyi_v2/encoder.pt")
    renyi_encoder_state = torch.load(renyi_encoder_path, map_location='cpu')
    
    # Create encoder models (assuming DenseEncoder architecture)
    from src.models.utils import create_encoder_model
    
    mine_encoder = create_encoder_model(
        model_name="DenseEncoder",
        model_params={
            'in_dim': 512,
            'hidden_dims': [256, 128],
            'out_dim': 64
        }
    )
    mine_encoder.load_state_dict(mine_encoder_state)
    mine_encoder.eval()
    
    renyi_encoder = create_encoder_model(
        model_name="DenseEncoder",
        model_params={
            'in_dim': 512,
            'hidden_dims': [256, 128],
            'out_dim': 64
        }
    )
    renyi_encoder.load_state_dict(renyi_encoder_state)
    renyi_encoder.eval()
    
    logger.info("Encoders loaded successfully")
    return mine_encoder, renyi_encoder

def generate_compressed_embeddings(encoder, embeddings):
    """Generate compressed embeddings using the trained encoder."""
    with torch.no_grad():
        compressed_embeddings = encoder(torch.tensor(embeddings, dtype=torch.float32))
    return compressed_embeddings.numpy()

def evaluate_classification_performance(embeddings, labels, task_name):
    """Evaluate classification performance for a given task."""
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.3, random_state=42
    )
    
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    
    if len(np.unique(labels)) == 2:
        # Binary classification
        auc = roc_auc_score(y_test, y_proba[:, 1])
    else:
        # Multi-class classification
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
    
    accuracy = (y_pred == y_test).mean()
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'task': task_name
    }

def evaluate_correlation_performance(embeddings, labels, task_name):
    """Evaluate correlation performance for continuous labels."""
    correlations = []
    for i in range(min(10, embeddings.shape[1])):
        corr, _ = pearsonr(embeddings[:, i], labels)
        correlations.append(abs(corr))
    
    return {
        'mean_correlation': np.mean(correlations),
        'max_correlation': np.max(correlations),
        'task': task_name
    }

def plot_comprehensive_comparison(original_embeddings, mine_embeddings, renyi_embeddings, 
                                age_labels, gender_labels, accent_labels, output_dir):
    """Create comprehensive comparison plots."""
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 24))
    
    # 1. t-SNE visualization comparison
    from sklearn.manifold import TSNE
    
    # Sample data for t-SNE (computationally expensive)
    n_samples = min(1000, len(original_embeddings))
    indices = np.random.choice(len(original_embeddings), n_samples, replace=False)
    
    sample_original = original_embeddings[indices]
    sample_mine = mine_embeddings[indices]
    sample_renyi = renyi_embeddings[indices]
    sample_genders = gender_labels[indices]
    sample_ages = age_labels[indices]
    sample_accents = accent_labels[indices]
    
    # Compute t-SNE
    logger.info("Computing t-SNE for original embeddings...")
    tsne_original = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_orig = tsne_original.fit_transform(sample_original)
    
    logger.info("Computing t-SNE for MINE embeddings...")
    tsne_mine = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_mine_result = tsne_mine.fit_transform(sample_mine)
    
    logger.info("Computing t-SNE for Renyi MINE v2 embeddings...")
    tsne_renyi = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_renyi_result = tsne_renyi.fit_transform(sample_renyi)
    
    # Plot t-SNE comparisons
    # Original embeddings - Gender
    ax1 = plt.subplot(4, 3, 1)
    colors = ['red', 'blue']
    gender_names = ['Male', 'Female']
    for gender in [0, 1]:
        mask = sample_genders == gender
        ax1.scatter(tsne_orig[mask, 0], tsne_orig[mask, 1], 
                   c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    ax1.set_title('Original Whisper: Gender', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.set_xticks([])
    ax1.set_yticks([])
    
    # MINE embeddings - Gender
    ax2 = plt.subplot(4, 3, 2)
    for gender in [0, 1]:
        mask = sample_genders == gender
        ax2.scatter(tsne_mine_result[mask, 0], tsne_mine_result[mask, 1], 
                   c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    ax2.set_title('MINE WavShape: Gender', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.set_xticks([])
    ax2.set_yticks([])
    
    # Renyi MINE v2 embeddings - Gender
    ax3 = plt.subplot(4, 3, 3)
    for gender in [0, 1]:
        mask = sample_genders == gender
        ax3.scatter(tsne_renyi_result[mask, 0], tsne_renyi_result[mask, 1], 
                   c=colors[gender], label=gender_names[gender], alpha=0.7, s=20)
    ax3.set_title('Renyi MINE v2 WavShape: Gender', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.set_xticks([])
    ax3.set_yticks([])
    
    # Original embeddings - Age
    ax4 = plt.subplot(4, 3, 4)
    scatter = ax4.scatter(tsne_orig[:, 0], tsne_orig[:, 1], 
                         c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    ax4.set_title('Original Whisper: Age', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax4)
    ax4.set_xticks([])
    ax4.set_yticks([])
    
    # MINE embeddings - Age
    ax5 = plt.subplot(4, 3, 5)
    scatter = ax5.scatter(tsne_mine_result[:, 0], tsne_mine_result[:, 1], 
                         c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    ax5.set_title('MINE WavShape: Age', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax5)
    ax5.set_xticks([])
    ax5.set_yticks([])
    
    # Renyi MINE v2 embeddings - Age
    ax6 = plt.subplot(4, 3, 6)
    scatter = ax6.scatter(tsne_renyi_result[:, 0], tsne_renyi_result[:, 1], 
                         c=sample_ages, cmap='viridis', alpha=0.7, s=20)
    ax6.set_title('Renyi MINE v2 WavShape: Age', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax6)
    ax6.set_xticks([])
    ax6.set_yticks([])
    
    # Original embeddings - Accent
    ax7 = plt.subplot(4, 3, 7)
    scatter = ax7.scatter(tsne_orig[:, 0], tsne_orig[:, 1], 
                         c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    ax7.set_title('Original Whisper: Accent', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax7)
    ax7.set_xticks([])
    ax7.set_yticks([])
    
    # MINE embeddings - Accent
    ax8 = plt.subplot(4, 3, 8)
    scatter = ax8.scatter(tsne_mine_result[:, 0], tsne_mine_result[:, 1], 
                         c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    ax8.set_title('MINE WavShape: Accent', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax8)
    ax8.set_xticks([])
    ax8.set_yticks([])
    
    # Renyi MINE v2 embeddings - Accent
    ax9 = plt.subplot(4, 3, 9)
    scatter = ax9.scatter(tsne_renyi_result[:, 0], tsne_renyi_result[:, 1], 
                         c=sample_accents, cmap='tab10', alpha=0.7, s=20)
    ax9.set_title('Renyi MINE v2 WavShape: Accent', fontsize=12, fontweight='bold')
    plt.colorbar(scatter, ax=ax9)
    ax9.set_xticks([])
    ax9.set_yticks([])
    
    # Performance comparison plots
    # Gender classification performance
    ax10 = plt.subplot(4, 3, 10)
    gender_perf_orig = evaluate_classification_performance(original_embeddings, gender_labels, "Gender")
    gender_perf_mine = evaluate_classification_performance(mine_embeddings, gender_labels, "Gender")
    gender_perf_renyi = evaluate_classification_performance(renyi_embeddings, gender_labels, "Gender")
    
    methods = ['Original', 'MINE WavShape', 'Renyi v2 WavShape']
    aucs = [gender_perf_orig['auc'], gender_perf_mine['auc'], gender_perf_renyi['auc']]
    accs = [gender_perf_orig['accuracy'], gender_perf_mine['accuracy'], gender_perf_renyi['accuracy']]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax10.bar(x - width/2, aucs, width, label='AUC', alpha=0.8)
    bars2 = ax10.bar(x + width/2, accs, width, label='Accuracy', alpha=0.8)
    
    ax10.set_ylabel('Performance Score')
    ax10.set_title('Gender Classification (Utility)', fontsize=12, fontweight='bold')
    ax10.set_xticks(x)
    ax10.set_xticklabels(methods, rotation=45)
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax10.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Age correlation performance
    ax11 = plt.subplot(4, 3, 11)
    age_corr_orig = evaluate_correlation_performance(original_embeddings, age_labels, "Age")
    age_corr_mine = evaluate_correlation_performance(mine_embeddings, age_labels, "Age")
    age_corr_renyi = evaluate_correlation_performance(renyi_embeddings, age_labels, "Age")
    
    corrs = [age_corr_orig['mean_correlation'], age_corr_mine['mean_correlation'], age_corr_renyi['mean_correlation']]
    
    bars = ax11.bar(methods, corrs, alpha=0.8, color=['blue', 'red', 'green'])
    ax11.set_ylabel('Mean |Correlation|')
    ax11.set_title('Age Prediction (Privacy)', fontsize=12, fontweight='bold')
    ax11.set_xticklabels(methods, rotation=45)
    ax11.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, corr in zip(bars, corrs):
        ax11.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                f'{corr:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Accent classification performance
    ax12 = plt.subplot(4, 3, 12)
    accent_perf_orig = evaluate_classification_performance(original_embeddings, accent_labels, "Accent")
    accent_perf_mine = evaluate_classification_performance(mine_embeddings, accent_labels, "Accent")
    accent_perf_renyi = evaluate_classification_performance(renyi_embeddings, accent_labels, "Accent")
    
    accent_aucs = [accent_perf_orig['auc'], accent_perf_mine['auc'], accent_perf_renyi['auc']]
    accent_accs = [accent_perf_orig['accuracy'], accent_perf_mine['accuracy'], accent_perf_renyi['accuracy']]
    
    bars3 = ax12.bar(x - width/2, accent_aucs, width, label='AUC', alpha=0.8)
    bars4 = ax12.bar(x + width/2, accent_accs, width, label='Accuracy', alpha=0.8)
    
    ax12.set_ylabel('Performance Score')
    ax12.set_title('Accent Classification (Privacy)', fontsize=12, fontweight='bold')
    ax12.set_xticks(x)
    ax12.set_xticklabels(methods, rotation=45)
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax12.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_dir / "comprehensive_wavshape_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "comprehensive_wavshape_comparison.pdf", bbox_inches='tight')
    plt.show()
    
    logger.info(f"Comprehensive comparison plot saved to {output_dir}")
    
    return {
        'gender_performance': {
            'original': gender_perf_orig,
            'mine': gender_perf_mine,
            'renyi': gender_perf_renyi
        },
        'age_performance': {
            'original': age_corr_orig,
            'mine': age_corr_mine,
            'renyi': age_corr_renyi
        },
        'accent_performance': {
            'original': accent_perf_orig,
            'mine': accent_perf_mine,
            'renyi': accent_perf_renyi
        }
    }

def print_performance_summary(performance_results):
    """Print a comprehensive performance summary."""
    
    print("\n" + "="*80)
    print("WAVSHAPE COMPREHENSIVE COMPARISON: MINE vs RENYI MINE V2")
    print("="*80)
    
    # Gender classification (Utility task)
    print("\n🎯 GENDER CLASSIFICATION (UTILITY TASK):")
    print("-" * 50)
    gender_perf = performance_results['gender_performance']
    
    print(f"Original Whisper:")
    print(f"  AUC: {gender_perf['original']['auc']:.4f}")
    print(f"  Accuracy: {gender_perf['original']['accuracy']:.4f}")
    
    print(f"MINE WavShape:")
    print(f"  AUC: {gender_perf['mine']['auc']:.4f}")
    print(f"  Accuracy: {gender_perf['mine']['accuracy']:.4f}")
    
    print(f"Renyi MINE v2 WavShape:")
    print(f"  AUC: {gender_perf['renyi']['auc']:.4f}")
    print(f"  Accuracy: {gender_perf['renyi']['accuracy']:.4f}")
    
    # Age prediction (Privacy task)
    print("\n🔒 AGE PREDICTION (PRIVACY TASK):")
    print("-" * 50)
    age_perf = performance_results['age_performance']
    
    print(f"Original Whisper:")
    print(f"  Mean |Correlation|: {age_perf['original']['mean_correlation']:.4f}")
    print(f"  Max |Correlation|: {age_perf['original']['max_correlation']:.4f}")
    
    print(f"MINE WavShape:")
    print(f"  Mean |Correlation|: {age_perf['mine']['mean_correlation']:.4f}")
    print(f"  Max |Correlation|: {age_perf['mine']['max_correlation']:.4f}")
    
    print(f"Renyi MINE v2 WavShape:")
    print(f"  Mean |Correlation|: {age_perf['renyi']['mean_correlation']:.4f}")
    print(f"  Max |Correlation|: {age_perf['renyi']['max_correlation']:.4f}")
    
    # Accent classification (Privacy task)
    print("\n🔒 ACCENT CLASSIFICATION (PRIVACY TASK):")
    print("-" * 50)
    accent_perf = performance_results['accent_performance']
    
    print(f"Original Whisper:")
    print(f"  AUC: {accent_perf['original']['auc']:.4f}")
    print(f"  Accuracy: {accent_perf['original']['accuracy']:.4f}")
    
    print(f"MINE WavShape:")
    print(f"  AUC: {accent_perf['mine']['auc']:.4f}")
    print(f"  Accuracy: {accent_perf['mine']['accuracy']:.4f}")
    
    print(f"Renyi MINE v2 WavShape:")
    print(f"  AUC: {accent_perf['renyi']['auc']:.4f}")
    print(f"  Accuracy: {accent_perf['renyi']['accuracy']:.4f}")
    
    # Privacy-Utility Trade-off Analysis
    print("\n⚖️ PRIVACY-UTILITY TRADE-OFF ANALYSIS:")
    print("-" * 50)
    
    # Calculate privacy leakage (higher is worse)
    mine_privacy_leakage = (age_perf['mine']['mean_correlation'] + accent_perf['mine']['auc']) / 2
    renyi_privacy_leakage = (age_perf['renyi']['mean_correlation'] + accent_perf['renyi']['auc']) / 2
    
    # Calculate utility preservation (higher is better)
    mine_utility_preservation = gender_perf['mine']['auc']
    renyi_utility_preservation = gender_perf['renyi']['auc']
    
    print(f"MINE WavShape:")
    print(f"  Privacy Leakage: {mine_privacy_leakage:.4f} (lower is better)")
    print(f"  Utility Preservation: {mine_utility_preservation:.4f} (higher is better)")
    print(f"  Trade-off Ratio: {mine_privacy_leakage/mine_utility_preservation:.4f}")
    
    print(f"Renyi MINE v2 WavShape:")
    print(f"  Privacy Leakage: {renyi_privacy_leakage:.4f} (lower is better)")
    print(f"  Utility Preservation: {renyi_utility_preservation:.4f} (higher is better)")
    print(f"  Trade-off Ratio: {renyi_privacy_leakage/renyi_utility_preservation:.4f}")
    
    # Overall assessment
    print("\n🏆 OVERALL ASSESSMENT:")
    print("-" * 50)
    
    if mine_utility_preservation > renyi_utility_preservation:
        print("✅ MINE WavShape preserves utility better")
    else:
        print("✅ Renyi MINE v2 WavShape preserves utility better")
    
    if mine_privacy_leakage < renyi_privacy_leakage:
        print("✅ MINE WavShape provides better privacy protection")
    else:
        print("✅ Renyi MINE v2 WavShape provides better privacy protection")
    
    if (mine_privacy_leakage/mine_utility_preservation) < (renyi_privacy_leakage/renyi_utility_preservation):
        print("✅ MINE WavShape achieves better privacy-utility trade-off")
    else:
        print("✅ Renyi MINE v2 WavShape achieves better privacy-utility trade-off")
    
    print("\n" + "="*80)

def main():
    """Main comparison function."""
    
    logger.info("Starting comprehensive WavShape comparison...")
    
    # Load data
    original_embeddings, age_labels, gender_labels, accent_labels = load_vctk_data()
    
    # Load trained encoders
    mine_encoder, renyi_encoder = load_trained_encoders()
    
    # Generate compressed embeddings
    logger.info("Generating compressed embeddings...")
    mine_embeddings = generate_compressed_embeddings(mine_encoder, original_embeddings)
    renyi_embeddings = generate_compressed_embeddings(renyi_encoder, original_embeddings)
    
    logger.info(f"MINE embeddings shape: {mine_embeddings.shape}")
    logger.info(f"Renyi MINE v2 embeddings shape: {renyi_embeddings.shape}")
    
    # Create comprehensive comparison
    output_dir = Path("comparison_results")
    performance_results = plot_comprehensive_comparison(
        original_embeddings, mine_embeddings, renyi_embeddings,
        age_labels, gender_labels, accent_labels, output_dir
    )
    
    # Print performance summary
    print_performance_summary(performance_results)
    
    logger.info("Comprehensive WavShape comparison completed!")

if __name__ == "__main__":
    main()
