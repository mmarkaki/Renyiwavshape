#!/usr/bin/env python3
"""
Visualize content embeddings (privacy-only setup) using UMAP or t-SNE.
This script visualizes both original and WavShape-refined content embeddings,
focusing only on emotion-based clustering since there's no public label.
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
    """Load content embeddings and emotion labels."""
    embeddings_path = Path(embeddings_dir) / "facodec_content_embeddings.npy"
    emotion_labels_path = Path(embeddings_dir) / "emotion_labels.npy"
    
    embeddings = np.load(embeddings_path)
    emotion_labels = np.load(emotion_labels_path)
    
    print(f"Loaded {len(embeddings)} content embeddings")
    print(f"Content embedding shape: {embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    
    return embeddings, emotion_labels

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

def create_visualization(embeddings, labels, method='umap', title='', save_path=None):
    """Create UMAP or t-SNE visualization."""
    print(f"Computing {method.upper()} for {title}...")
    
    if method.lower() == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
        coords = reducer.fit_transform(embeddings)
    elif method.lower() == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        coords = reducer.fit_transform(embeddings)
    else:
        raise ValueError(f"Unsupported method: {method}")
    
    # Create visualization
    plt.figure(figsize=(10, 8))
    
    # Define colors for emotions
    emotion_colors = {0: 'red', 1: 'blue', 2: 'green'}
    emotion_names = {0: 'confused', 1: 'default', 2: 'happy'}
    
    for emotion_id in np.unique(labels):
        mask = labels == emotion_id
        plt.scatter(coords[mask, 0], coords[mask, 1], 
                   c=emotion_colors[emotion_id], 
                   label=emotion_names[emotion_id], 
                   alpha=0.7, s=20)
    
    plt.title(f'{title} - {method.upper()} Visualization (Privacy-Only Setup)')
    plt.xlabel(f'{method.upper()} 1')
    plt.ylabel(f'{method.upper()} 2')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Visualize content embeddings (privacy-only setup)')
    parser.add_argument('--experiment_dir', type=str, required=True,
                       help='Path to the experiment directory')
    parser.add_argument('--embeddings_dir', type=str, default='extracted_content_embeddings',
                       help='Path to the embeddings directory')
    parser.add_argument('--method', type=str, choices=['umap', 'tsne'], default='umap',
                       help='Dimensionality reduction method')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load embeddings
    print(f"Loading embeddings from: {args.embeddings_dir}")
    embeddings, emotion_labels = load_embeddings(args.embeddings_dir)
    
    # Create visualization for original embeddings
    experiment_dir = Path(args.experiment_dir)
    original_save_path = experiment_dir / f"content_embeddings_{args.method}.png"
    
    create_visualization(
        embeddings, emotion_labels, 
        method=args.method, 
        title='Original Content Embeddings',
        save_path=original_save_path
    )
    
    # Load trained encoder and create refined embeddings
    try:
        encoder_model = load_trained_encoder(experiment_dir, device)
        
        # Transform embeddings
        with torch.no_grad():
            embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
            refined_embeddings = encoder_model(embeddings_tensor).cpu().numpy()
        
        print(f"Refined embeddings shape: {refined_embeddings.shape}")
        
        # Create visualization for refined embeddings
        refined_save_path = experiment_dir / f"wavshape_content_embeddings_{args.method}.png"
        
        create_visualization(
            refined_embeddings, emotion_labels,
            method=args.method,
            title='WavShape Refined Content Embeddings (Privacy-Only)',
            save_path=refined_save_path
        )
        
        # Save refined embeddings
        refined_embeddings_path = experiment_dir / "refined_content_embeddings.npy"
        np.save(refined_embeddings_path, refined_embeddings)
        print(f"Refined content embeddings saved to: {experiment_dir}")
        
    except Exception as e:
        print(f"Error loading encoder: {e}")
        print("Only original embeddings visualization will be created.")

if __name__ == "__main__":
    main() 