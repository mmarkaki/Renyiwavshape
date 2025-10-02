#!/usr/bin/env python3
"""
Analyze WavShape training results and generate figures.
This script loads the trained models and generates visualizations similar to the paper.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_trained_model(experiment_dir: Path, epoch: int = 2):
    """Load a trained encoder model from the experiment directory."""
    encoder_path = experiment_dir / "encoder_weights" / f"model_{epoch}.pt"
    
    if not encoder_path.exists():
        raise FileNotFoundError(f"Model file not found: {encoder_path}")
    
    # Load the model architecture
    from src.models.models_to_train import DenseEncoder
    
    model = DenseEncoder(
        in_dim=512,
        hidden_dims=[256, 128],
        out_dim=64
    )
    
    # Load the trained weights
    state_dict = torch.load(encoder_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    
    return model

def load_data():
    """Load the Common Voice data."""
    data_path = Path("data/common_voice")
    
    embeddings = np.load(data_path / "embeddings.npy")
    age_labels = np.load(data_path / "age_labels.npy")
    gender_labels = np.load(data_path / "gender_labels.npy")
    accent_labels = np.load(data_path / "accent_labels.npy")
    
    # Filter valid samples
    valid_mask = (age_labels != -1) & (gender_labels != -1)
    embeddings = embeddings[valid_mask]
    age_labels = age_labels[valid_mask]
    gender_labels = gender_labels[valid_mask]
    accent_labels = accent_labels[valid_mask]
    
    return embeddings, age_labels, gender_labels, accent_labels

def generate_embeddings(model, embeddings, batch_size=1000):
    """Generate encoded embeddings using the trained model."""
    model.eval()
    encoded_embeddings = []
    
    with torch.no_grad():
        for i in range(0, len(embeddings), batch_size):
            batch = torch.tensor(embeddings[i:i+batch_size], dtype=torch.float32)
            encoded = model(batch)
            encoded_embeddings.append(encoded.numpy())
    
    return np.vstack(encoded_embeddings)

def plot_tsne(embeddings, labels, title, save_path=None):
    """Generate t-SNE visualization."""
    logger.info(f"Generating t-SNE for {len(embeddings)} samples...")
    
    # Subsample for t-SNE (it's computationally expensive)
    n_samples = min(5000, len(embeddings))
    indices = np.random.choice(len(embeddings), n_samples, replace=False)
    
    subsample_embeddings = embeddings[indices]
    subsample_labels = labels[indices]
    
    # Compute t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_results = tsne.fit_transform(subsample_embeddings)
    
    # Create the plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                         c=subsample_labels, cmap='tab10', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(f't-SNE Visualization: {title}')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def evaluate_classification_performance(embeddings, labels, label_name):
    """Evaluate classification performance on the embeddings."""
    logger.info(f"Evaluating {label_name} classification performance...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Train logistic regression
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)
    
    # Predictions
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # For multi-class, calculate AUC for each class
    if len(np.unique(labels)) > 2:
        try:
            auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='macro')
        except:
            auc = 0.5  # Random performance
    else:
        try:
            auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        except:
            auc = 0.5
    
    return accuracy, auc

def analyze_mi_estimation():
    """Analyze why MI estimation is so low."""
    logger.info("Analyzing MI estimation issues...")
    
    # Load data
    embeddings, age_labels, gender_labels, accent_labels = load_data()
    
    # Check data statistics
    logger.info(f"Data shape: {embeddings.shape}")
    logger.info(f"Age labels: {np.unique(age_labels, return_counts=True)}")
    logger.info(f"Gender labels: {np.unique(gender_labels, return_counts=True)}")
    logger.info(f"Embedding stats: mean={embeddings.mean():.4f}, std={embeddings.std():.4f}")
    
    # Check if embeddings are meaningful (not just random)
    # Calculate some basic statistics
    embedding_norms = np.linalg.norm(embeddings, axis=1)
    logger.info(f"Embedding norms - mean: {embedding_norms.mean():.4f}, std: {embedding_norms.std():.4f}")
    
    # Check correlation between embeddings and labels
    from scipy.stats import pearsonr
    
    # Sample some dimensions to check correlation
    for i in range(min(5, embeddings.shape[1])):
        corr_age, _ = pearsonr(embeddings[:, i], age_labels)
        corr_gender, _ = pearsonr(embeddings[:, i], gender_labels)
        logger.info(f"Dimension {i}: age_corr={corr_age:.4f}, gender_corr={corr_gender:.4f}")

def main():
    """Main analysis function."""
    experiment_dir = Path("exps/training/2025-09-18_12-11-42")
    
    logger.info("Starting WavShape results analysis...")
    
    # First, analyze why MI is so low
    analyze_mi_estimation()
    
    # Load data
    embeddings, age_labels, gender_labels, accent_labels = load_data()
    
    # Load trained model
    try:
        model = load_trained_model(experiment_dir, epoch=2)
        logger.info("Loaded trained model successfully")
        
        # Generate encoded embeddings
        encoded_embeddings = generate_embeddings(model, embeddings)
        logger.info(f"Generated encoded embeddings: {encoded_embeddings.shape}")
        
        # Generate t-SNE visualizations
        plot_tsne(embeddings, age_labels, "Original Embeddings - Age", 
                 "figures/original_age_tsne.png")
        plot_tsne(encoded_embeddings, age_labels, "Encoded Embeddings - Age", 
                 "figures/encoded_age_tsne.png")
        
        plot_tsne(embeddings, gender_labels, "Original Embeddings - Gender", 
                 "figures/original_gender_tsne.png")
        plot_tsne(encoded_embeddings, gender_labels, "Encoded Embeddings - Gender", 
                 "figures/encoded_gender_tsne.png")
        
        # Evaluate classification performance
        logger.info("Evaluating classification performance...")
        
        # Original embeddings
        orig_age_acc, orig_age_auc = evaluate_classification_performance(
            embeddings, age_labels, "Age (Original)")
        orig_gender_acc, orig_gender_auc = evaluate_classification_performance(
            embeddings, gender_labels, "Gender (Original)")
        
        # Encoded embeddings
        enc_age_acc, enc_age_auc = evaluate_classification_performance(
            encoded_embeddings, age_labels, "Age (Encoded)")
        enc_gender_acc, enc_gender_auc = evaluate_classification_performance(
            encoded_embeddings, gender_labels, "Gender (Encoded)")
        
        # Print results
        logger.info("Classification Results:")
        logger.info(f"Age - Original: Acc={orig_age_acc:.4f}, AUC={orig_age_auc:.4f}")
        logger.info(f"Age - Encoded:  Acc={enc_age_acc:.4f}, AUC={enc_age_auc:.4f}")
        logger.info(f"Gender - Original: Acc={orig_gender_acc:.4f}, AUC={orig_gender_auc:.4f}")
        logger.info(f"Gender - Encoded:  Acc={enc_gender_acc:.4f}, AUC={enc_gender_auc:.4f}")
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        categories = ['Original', 'Encoded']
        age_accs = [orig_age_acc, enc_age_acc]
        gender_accs = [orig_gender_acc, enc_gender_acc]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax1.bar(x - width/2, age_accs, width, label='Age', alpha=0.8)
        ax1.bar(x + width/2, gender_accs, width, label='Gender', alpha=0.8)
        ax1.set_xlabel('Embedding Type')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Classification Accuracy Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # AUC comparison
        age_aucs = [orig_age_auc, enc_age_auc]
        gender_aucs = [orig_gender_auc, enc_gender_auc]
        
        ax2.bar(x - width/2, age_aucs, width, label='Age', alpha=0.8)
        ax2.bar(x + width/2, gender_aucs, width, label='Gender', alpha=0.8)
        ax2.set_xlabel('Embedding Type')
        ax2.set_ylabel('AUC')
        ax2.set_title('AUC Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(categories)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("figures/classification_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        logger.error(f"Error in analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Create figures directory
    Path("figures").mkdir(exist_ok=True)
    main()
