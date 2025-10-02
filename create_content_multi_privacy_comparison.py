#!/usr/bin/env python3
"""
Create comprehensive comparison plots for content embeddings (multi-privacy setup).
This script creates a 2x4 grid showing:
- Original embeddings (UMAP) - Emotion clustering
- Original embeddings (UMAP) - Speaker clustering  
- Refined embeddings (UMAP) - Emotion clustering
- Refined embeddings (UMAP) - Speaker clustering
- Original embeddings (t-SNE) - Emotion clustering
- Original embeddings (t-SNE) - Speaker clustering
- Refined embeddings (t-SNE) - Emotion clustering
- Refined embeddings (t-SNE) - Speaker clustering
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
import umap
from typing import Optional

def load_embeddings(embeddings_dir: str):
    """Load content embeddings and both private labels."""
    embeddings_path = Path(embeddings_dir) / "facodec_content_embeddings.npy"
    emotion_labels_path = Path(embeddings_dir) / "emotion_labels.npy"
    speaker_labels_path = Path(embeddings_dir) / "speaker_labels.npy"
    
    embeddings = np.load(embeddings_path)
    emotion_labels = np.load(emotion_labels_path)
    speaker_labels = np.load(speaker_labels_path)
    
    print(f"Loaded {len(embeddings)} content embeddings")
    print(f"Content embedding shape: {embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    
    return embeddings, emotion_labels, speaker_labels

def load_trained_encoder(experiment_dir: Path, device: torch.device):
    """Load the trained encoder from the experiment directory."""
    class CustomEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(1024, 1024),  # layer 0 - content embeddings are 1024-dim
                torch.nn.ReLU(),              # layer 1
                torch.nn.Linear(1024, 512),   # layer 2
                torch.nn.ReLU(),              # layer 3
                torch.nn.Linear(512, 256),    # layer 4
                torch.nn.ReLU(),              # layer 5
                torch.nn.Linear(256, 128)     # layer 6
            )
        def forward(self, x):
            x = x.float()
            return self.layers(x)
    
    encoder_model = CustomEncoder()
    
    # Load the latest model weights
    encoder_weights_dir = experiment_dir / "encoder_weights"
    model_files = list(encoder_weights_dir.glob("model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No model files found in {encoder_weights_dir}")
    
    # Get the latest model file
    latest_model = max(model_files, key=lambda x: int(x.stem.split('_')[1]))
    print(f"Loading encoder from: {latest_model}")
    
    encoder_model.load_state_dict(torch.load(latest_model, map_location=device))
    encoder_model.to(device)
    encoder_model.eval()
    
    return encoder_model

def create_comprehensive_comparison_visualization(original_embeddings, refined_embeddings, emotion_labels, speaker_labels, save_path=None):
    """Create a comprehensive 2x4 comparison visualization."""
    
    # Define colors for emotions and speakers
    emotion_colors = {0: 'red', 1: 'blue', 2: 'green'}
    emotion_names = {0: 'confused', 1: 'default', 2: 'happy'}
    
    speaker_colors = {0: 'orange', 1: 'purple', 2: 'brown'}
    speaker_names = {0: 'ex01', 1: 'ex02', 2: 'ex04'}
    
    # Create the figure with 2x4 subplots
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Content Embeddings Comprehensive Comparison (Multi-Privacy Setup)', fontsize=16, fontweight='bold')
    
    # Compute UMAP for original embeddings
    print("Computing UMAP for original embeddings...")
    reducer_umap = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
    coords_orig_umap = reducer_umap.fit_transform(original_embeddings)
    
    # Compute UMAP for refined embeddings
    print("Computing UMAP for refined embeddings...")
    coords_refined_umap = reducer_umap.fit_transform(refined_embeddings)
    
    # Compute t-SNE for original embeddings
    print("Computing t-SNE for original embeddings...")
    reducer_tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    coords_orig_tsne = reducer_tsne.fit_transform(original_embeddings)
    
    # Compute t-SNE for refined embeddings
    print("Computing t-SNE for refined embeddings...")
    coords_refined_tsne = reducer_tsne.fit_transform(refined_embeddings)
    
    # Row 1: UMAP visualizations
    # Original UMAP - Emotion
    ax1 = axes[0, 0]
    for emotion_id in np.unique(emotion_labels):
        mask = emotion_labels == emotion_id
        ax1.scatter(coords_orig_umap[mask, 0], coords_orig_umap[mask, 1], 
                   c=emotion_colors[emotion_id], 
                   label=emotion_names[emotion_id], 
                   alpha=0.7, s=15)
    ax1.set_title('Original - UMAP (Emotion)')
    ax1.set_xlabel('UMAP 1')
    ax1.set_ylabel('UMAP 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Original UMAP - Speaker
    ax2 = axes[0, 1]
    for speaker_id in np.unique(speaker_labels):
        mask = speaker_labels == speaker_id
        ax2.scatter(coords_orig_umap[mask, 0], coords_orig_umap[mask, 1], 
                   c=speaker_colors[speaker_id], 
                   label=speaker_names[speaker_id], 
                   alpha=0.7, s=15)
    ax2.set_title('Original - UMAP (Speaker)')
    ax2.set_xlabel('UMAP 1')
    ax2.set_ylabel('UMAP 2')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Refined UMAP - Emotion
    ax3 = axes[0, 2]
    for emotion_id in np.unique(emotion_labels):
        mask = emotion_labels == emotion_id
        ax3.scatter(coords_refined_umap[mask, 0], coords_refined_umap[mask, 1], 
                   c=emotion_colors[emotion_id], 
                   label=emotion_names[emotion_id], 
                   alpha=0.7, s=15)
    ax3.set_title('Refined - UMAP (Emotion)')
    ax3.set_xlabel('UMAP 1')
    ax3.set_ylabel('UMAP 2')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Refined UMAP - Speaker
    ax4 = axes[0, 3]
    for speaker_id in np.unique(speaker_labels):
        mask = speaker_labels == speaker_id
        ax4.scatter(coords_refined_umap[mask, 0], coords_refined_umap[mask, 1], 
                   c=speaker_colors[speaker_id], 
                   label=speaker_names[speaker_id], 
                   alpha=0.7, s=15)
    ax4.set_title('Refined - UMAP (Speaker)')
    ax4.set_xlabel('UMAP 1')
    ax4.set_ylabel('UMAP 2')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Row 2: t-SNE visualizations
    # Original t-SNE - Emotion
    ax5 = axes[1, 0]
    for emotion_id in np.unique(emotion_labels):
        mask = emotion_labels == emotion_id
        ax5.scatter(coords_orig_tsne[mask, 0], coords_orig_tsne[mask, 1], 
                   c=emotion_colors[emotion_id], 
                   label=emotion_names[emotion_id], 
                   alpha=0.7, s=15)
    ax5.set_title('Original - t-SNE (Emotion)')
    ax5.set_xlabel('t-SNE 1')
    ax5.set_ylabel('t-SNE 2')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Original t-SNE - Speaker
    ax6 = axes[1, 1]
    for speaker_id in np.unique(speaker_labels):
        mask = speaker_labels == speaker_id
        ax6.scatter(coords_orig_tsne[mask, 0], coords_orig_tsne[mask, 1], 
                   c=speaker_colors[speaker_id], 
                   label=speaker_names[speaker_id], 
                   alpha=0.7, s=15)
    ax6.set_title('Original - t-SNE (Speaker)')
    ax6.set_xlabel('t-SNE 1')
    ax6.set_ylabel('t-SNE 2')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # Refined t-SNE - Emotion
    ax7 = axes[1, 2]
    for emotion_id in np.unique(emotion_labels):
        mask = emotion_labels == emotion_id
        ax7.scatter(coords_refined_tsne[mask, 0], coords_refined_tsne[mask, 1], 
                   c=emotion_colors[emotion_id], 
                   label=emotion_names[emotion_id], 
                   alpha=0.7, s=15)
    ax7.set_title('Refined - t-SNE (Emotion)')
    ax7.set_xlabel('t-SNE 1')
    ax7.set_ylabel('t-SNE 2')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # Refined t-SNE - Speaker
    ax8 = axes[1, 3]
    for speaker_id in np.unique(speaker_labels):
        mask = speaker_labels == speaker_id
        ax8.scatter(coords_refined_tsne[mask, 0], coords_refined_tsne[mask, 1], 
                   c=speaker_colors[speaker_id], 
                   label=speaker_names[speaker_id], 
                   alpha=0.7, s=15)
    ax8.set_title('Refined - t-SNE (Speaker)')
    ax8.set_xlabel('t-SNE 1')
    ax8.set_ylabel('t-SNE 2')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comprehensive comparison visualization saved to: {save_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Create comprehensive comparison plots for content embeddings (multi-privacy setup)')
    parser.add_argument('--experiment_dir', type=str, required=True,
                       help='Path to the experiment directory')
    parser.add_argument('--embeddings_dir', type=str, default='extracted_content_embeddings',
                       help='Path to the embeddings directory')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load embeddings
    print(f"Loading embeddings from: {args.embeddings_dir}")
    embeddings, emotion_labels, speaker_labels = load_embeddings(args.embeddings_dir)
    
    # Load trained encoder and create refined embeddings
    experiment_dir = Path(args.experiment_dir)
    try:
        encoder_model = load_trained_encoder(experiment_dir, device)
        
        # Transform embeddings
        with torch.no_grad():
            embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
            refined_embeddings = encoder_model(embeddings_tensor).cpu().numpy()
        
        print(f"Refined embeddings shape: {refined_embeddings.shape}")
        
        # Create comprehensive comparison visualization
        comparison_save_path = experiment_dir / "content_embeddings_comprehensive_comparison.png"
        
        create_comprehensive_comparison_visualization(
            embeddings, refined_embeddings, emotion_labels, speaker_labels,
            save_path=comparison_save_path
        )
        
        # Save refined embeddings
        refined_embeddings_path = experiment_dir / "refined_content_embeddings_comprehensive.npy"
        np.save(refined_embeddings_path, refined_embeddings)
        print(f"Refined content embeddings saved to: {experiment_dir}")
        
    except Exception as e:
        print(f"Error loading encoder: {e}")
        print("Cannot create comparison without trained encoder.")

if __name__ == "__main__":
    main() 