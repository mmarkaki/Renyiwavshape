#!/usr/bin/env python3
"""
Test script to verify VCTK processing and generate figures with real audio data.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from scipy.stats import pearsonr
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_vctk_data(data_dir: str):
    """Load processed VCTK data."""
    data_path = Path(data_dir)
    
    embeddings = np.load(data_path / "embeddings.npy")
    age_labels = np.load(data_path / "age_labels.npy")
    gender_labels = np.load(data_path / "gender_labels.npy")
    speaker_labels = np.load(data_path / "speaker_labels.npy")
    
    logger.info(f"Loaded VCTK data:")
    logger.info(f"  Embeddings shape: {embeddings.shape}")
    logger.info(f"  Age labels shape: {age_labels.shape}")
    logger.info(f"  Gender labels shape: {gender_labels.shape}")
    logger.info(f"  Speaker labels shape: {speaker_labels.shape}")
    
    return embeddings, age_labels, gender_labels, speaker_labels

def analyze_embedding_quality(embeddings, age_labels, gender_labels):
    """Analyze the quality of the embeddings."""
    logger.info("Analyzing embedding quality...")
    
    # Check correlations
    correlations_age = []
    correlations_gender = []
    
    for i in range(min(20, embeddings.shape[1])):
        corr_age, _ = pearsonr(embeddings[:, i], age_labels)
        corr_gender, _ = pearsonr(embeddings[:, i], gender_labels)
        correlations_age.append(abs(corr_age))
        correlations_gender.append(abs(corr_gender))
    
    logger.info(f"Average age correlation: {np.mean(correlations_age):.4f}")
    logger.info(f"Average gender correlation: {np.mean(correlations_gender):.4f}")
    logger.info(f"Max age correlation: {np.max(correlations_age):.4f}")
    logger.info(f"Max gender correlation: {np.max(correlations_gender):.4f}")
    
    return np.mean(correlations_age), np.mean(correlations_gender)

def test_classification_performance(embeddings, labels, label_name):
    """Test classification performance on the embeddings."""
    logger.info(f"Testing {label_name} classification performance...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train logistic regression
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = clf.predict(X_test_scaled)
    y_pred_proba = clf.predict_proba(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Calculate AUC
    if len(np.unique(labels)) > 2:
        try:
            auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
        except:
            auc = 0.5
    else:
        try:
            auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        except:
            auc = 0.5
    
    logger.info(f"{label_name} - Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
    return accuracy, auc

def generate_tsne_visualization(embeddings, age_labels, gender_labels, save_path=None):
    """Generate t-SNE visualization."""
    logger.info("Generating t-SNE visualization...")
    
    # Subsample for t-SNE
    n_samples = min(1000, len(embeddings))
    indices = np.random.choice(len(embeddings), n_samples, replace=False)
    
    subsample_embeddings = embeddings[indices]
    subsample_ages = age_labels[indices]
    subsample_genders = gender_labels[indices]
    
    # Compute t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results = tsne.fit_transform(subsample_embeddings)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Age visualization
    scatter1 = ax1.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                          c=subsample_ages, cmap='viridis', alpha=0.6)
    ax1.set_title('VCTK Embeddings - Age (Real Audio Data)')
    ax1.set_xlabel('t-SNE 1')
    ax1.set_ylabel('t-SNE 2')
    plt.colorbar(scatter1, ax=ax1)
    
    # Gender visualization
    scatter2 = ax2.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                          c=subsample_genders, cmap='coolwarm', alpha=0.6)
    ax2.set_title('VCTK Embeddings - Gender (Real Audio Data)')
    ax2.set_xlabel('t-SNE 1')
    ax2.set_ylabel('t-SNE 2')
    plt.colorbar(scatter2, ax=ax2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to test VCTK processing."""
    data_dir = "data/vctk_whisper"
    
    if not Path(data_dir).exists():
        logger.error(f"VCTK data directory not found: {data_dir}")
        logger.info("Please run the VCTK processing script first:")
        logger.info("poetry run python process_manual_vctk.py --vctk_dir /path/to/VCTK-Corpus")
        return
    
    # Load data
    embeddings, age_labels, gender_labels, speaker_labels = load_vctk_data(data_dir)
    
    # Analyze embedding quality
    age_corr, gender_corr = analyze_embedding_quality(embeddings, age_labels, gender_labels)
    
    # Test classification performance
    age_acc, age_auc = test_classification_performance(embeddings, age_labels, "Age")
    gender_acc, gender_auc = test_classification_performance(embeddings, gender_labels, "Gender")
    
    # Generate visualization
    generate_tsne_visualization(embeddings, age_labels, gender_labels, 
                               "figures/vctk_real_audio_tsne.png")
    
    # Summary
    logger.info("=== VCTK Processing Results Summary ===")
    logger.info(f"Embedding quality (correlations):")
    logger.info(f"  Age: {age_corr:.4f}")
    logger.info(f"  Gender: {gender_corr:.4f}")
    logger.info(f"Classification performance:")
    logger.info(f"  Age - Accuracy: {age_acc:.4f}, AUC: {age_auc:.4f}")
    logger.info(f"  Gender - Accuracy: {gender_acc:.4f}, AUC: {gender_auc:.4f}")
    
    # Compare with paper results
    logger.info("\n=== Comparison with Paper Results ===")
    logger.info("Expected MI values from paper:")
    logger.info("  Privacy (Gender): ~0.6 → ~0.27 (reduced)")
    logger.info("  Utility (Age): ~0.3 (preserved)")
    logger.info(f"Our correlation values:")
    logger.info(f"  Gender: {gender_corr:.4f}")
    logger.info(f"  Age: {age_corr:.4f}")

if __name__ == "__main__":
    main()
