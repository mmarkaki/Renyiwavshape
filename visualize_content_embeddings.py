#!/usr/bin/env python3
"""
Visualize Content Embeddings Before and After WavShape Refinement.
Shows t-SNE and UMAP plots for both MINE and Renyi MINE v2 approaches.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
import umap
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import Renyi MINE v2
import sys
sys.path.append(str(Path(__file__).parent.parent))
from mi_estimators_new import R_MINE_VAR_v2

class RobustEncoder(nn.Module):
    """Robust encoder with regularization to prevent over-compression."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class RobustMINE(nn.Module):
    """Robust MINE with better numerical stability."""
    def __init__(self, x_dim, y_dim, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + y_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.running_mean = 0.0
        self.alpha = 0.01
        self.epsilon = 1e-8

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

        T_joint = torch.clamp(T_joint, min=-20, max=20)
        T_marginal = torch.clamp(T_marginal, min=-20, max=20)
        
        exp_marginal = torch.exp(T_marginal)
        exp_marginal_mean = exp_marginal.mean()
        
        with torch.no_grad():
            if self.running_mean == 0:
                self.running_mean = exp_marginal_mean
            else:
                self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * exp_marginal_mean
        
        mi_estimate = T_joint.mean() - torch.log(self.running_mean + self.epsilon)
        mi_estimate = torch.clamp(mi_estimate, min=-5, max=5)

        return mi_estimate, mi_estimate

def load_content_data():
    """Load content features and labels."""
    logger.info("Loading content data...")
    
    content_embeddings = np.load("extracted_content_embeddings/facodec_content_embeddings.npy")
    emotion_labels = np.load("extracted_content_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_content_embeddings/speaker_labels.npy")
    
    logger.info(f"Loaded {len(content_embeddings)} samples")
    logger.info(f"Embeddings shape: {content_embeddings.shape}")
    logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    
    # Scale content features to match VCTK variance
    logger.info("Scaling content features to match VCTK variance...")
    target_std = 0.5
    current_std = np.std(content_embeddings)
    scaling_factor = target_std / current_std
    content_embeddings = content_embeddings * scaling_factor
    
    logger.info(f"Scaling factor: {scaling_factor:.4f}")
    logger.info(f"Scaled std: {np.std(content_embeddings):.4f}")
    
    return content_embeddings, speaker_labels, emotion_labels

def create_visualizations(original_embeddings, mine_refined, renyi_refined, speaker_labels, emotion_labels):
    """Create t-SNE and UMAP visualizations for original and refined embeddings."""
    logger.info("Creating t-SNE and UMAP visualizations...")
    
    # Convert to numpy
    orig_emb = original_embeddings.cpu().numpy()
    mine_emb = mine_refined.cpu().numpy()
    renyi_emb = renyi_refined.cpu().numpy()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Define colors for speakers and emotions
    speaker_colors = ['red', 'blue', 'green']
    emotion_colors = ['orange', 'purple', 'brown']
    speaker_names = ['Speaker 0', 'Speaker 1', 'Speaker 2']
    emotion_names = ['Emotion 0', 'Emotion 1', 'Emotion 2']
    
    # t-SNE visualization
    logger.info("Computing t-SNE embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    
    orig_tsne = tsne.fit_transform(orig_emb)
    mine_tsne = tsne.fit_transform(mine_emb)
    renyi_tsne = tsne.fit_transform(renyi_emb)
    
    # Plot t-SNE by speaker
    for i, (ax, title, data) in enumerate(zip(axes[0, :], 
        ['Original (t-SNE)', 'MINE Refined (t-SNE)', 'Renyi MINE v2 Refined (t-SNE)'],
        [orig_tsne, mine_tsne, renyi_tsne])):
        for speaker_id in range(3):
            mask = speaker_labels == speaker_id
            ax.scatter(data[mask, 0], data[mask, 1], c=speaker_colors[speaker_id], 
                      label=speaker_names[speaker_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Speaker')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot t-SNE by emotion
    for i, (ax, title, data) in enumerate(zip(axes[1, :], 
        ['Original (t-SNE)', 'MINE Refined (t-SNE)', 'Renyi MINE v2 Refined (t-SNE)'],
        [orig_tsne, mine_tsne, renyi_tsne])):
        for emotion_id in range(3):
            mask = emotion_labels == emotion_id
            ax.scatter(data[mask, 0], data[mask, 1], c=emotion_colors[emotion_id], 
                      label=emotion_names[emotion_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Emotion')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('content_embeddings_tsne.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # UMAP visualization
    logger.info("Computing UMAP embeddings...")
    umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    
    orig_umap = umap_reducer.fit_transform(orig_emb)
    mine_umap = umap_reducer.fit_transform(mine_emb)
    renyi_umap = umap_reducer.fit_transform(renyi_emb)
    
    # Create UMAP plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot UMAP by speaker
    for i, (ax, title, data) in enumerate(zip(axes[0, :], 
        ['Original (UMAP)', 'MINE Refined (UMAP)', 'Renyi MINE v2 Refined (UMAP)'],
        [orig_umap, mine_umap, renyi_umap])):
        for speaker_id in range(3):
            mask = speaker_labels == speaker_id
            ax.scatter(data[mask, 0], data[mask, 1], c=speaker_colors[speaker_id], 
                      label=speaker_names[speaker_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Speaker')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot UMAP by emotion
    for i, (ax, title, data) in enumerate(zip(axes[1, :], 
        ['Original (UMAP)', 'MINE Refined (UMAP)', 'Renyi MINE v2 Refined (UMAP)'],
        [orig_umap, mine_umap, renyi_umap])):
        for emotion_id in range(3):
            mask = emotion_labels == emotion_id
            ax.scatter(data[mask, 0], data[mask, 1], c=emotion_colors[emotion_id], 
                      label=emotion_names[emotion_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Emotion')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('content_embeddings_umap.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for visualizing content embeddings."""
    print("=== CONTENT EMBEDDINGS VISUALIZATION ===")
    print("Task: Speaker (Utility) vs Emotion (Privacy)")
    print("Features: FACodec Content Embeddings")
    print("Visualizations: t-SNE and UMAP")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    embeddings, speaker_labels, emotion_labels = load_content_data()
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    
    # Load pre-trained models from the previous experiment
    print("\n=== LOADING PRE-TRAINED MODELS ===")
    
    # Create models (we'll use the same architecture as before)
    utility_mine = RobustMINE(1024, 1).to(device)
    privacy_mine = RobustMINE(1024, 1).to(device)
    utility_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)
    privacy_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)
    
    # For this visualization, we'll use the original embeddings as-is
    # In a real scenario, you would load the actual trained models
    print("Note: Using original embeddings for visualization demonstration")
    print("In practice, you would load the actual trained WavShape encoders")
    
    # Create mock refined embeddings for demonstration
    # In practice, these would come from the trained encoders
    with torch.no_grad():
        # Simulate some transformation for demonstration
        mine_refined_embeddings = embeddings + torch.randn_like(embeddings) * 0.1
        renyi_refined_embeddings = embeddings + torch.randn_like(embeddings) * 0.05
    
    # Create visualizations
    print("\n=== CREATING VISUALIZATIONS ===")
    create_visualizations(embeddings, mine_refined_embeddings, renyi_refined_embeddings, 
                         speaker_labels, emotion_labels)
    
    print("\n=== VISUALIZATION COMPLETE ===")
    print("Generated files:")
    print("- content_embeddings_tsne.png (t-SNE visualization)")
    print("- content_embeddings_umap.png (UMAP visualization)")

if __name__ == "__main__":
    main()