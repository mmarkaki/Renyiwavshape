#!/usr/bin/env python3
"""
Create comparison plots for content embeddings (original vs refined).
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
import umap
from matplotlib.lines import Line2D


def load_trained_encoder(experiment_dir: Path, device: torch.device):
    """Load the trained encoder from the experiment directory."""
    # Create a custom encoder that matches the saved architecture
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
    
    # Find the latest encoder weights
    encoder_weights_dir = experiment_dir / "encoder_weights"
    if not encoder_weights_dir.exists():
        raise FileNotFoundError(f"Encoder weights directory not found: {encoder_weights_dir}")
    
    # Get the latest model file
    model_files = list(encoder_weights_dir.glob("model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No model files found in {encoder_weights_dir}")
    
    latest_model = max(model_files, key=lambda x: int(x.stem.split('_')[1]))
    print(f"Loading encoder from: {latest_model}")
    
    # Load state dict
    state_dict = torch.load(latest_model, map_location=device)
    encoder_model.load_state_dict(state_dict)
    encoder_model.to(device)
    encoder_model.eval()
    
    return encoder_model


def create_comparison_visualization(original_embeddings, refined_embeddings, emotion_labels, speaker_labels, save_path=None):
    """Create a 2x2 comparison visualization."""
    
    # Color and marker mappings
    colors = {
        0: 'yellow',   # confused
        1: 'blue',     # default
        2: 'red'       # happy
    }
    
    markers = {
        0: 'o',        # ex01 - circle
        1: 's',        # ex02 - square
        2: '^'         # ex04 - triangle
    }
    
    # Perform dimensionality reduction for both original and refined embeddings
    print("Computing UMAP for original embeddings...")
    reducer_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    original_umap = reducer_umap.fit_transform(original_embeddings)
    
    print("Computing UMAP for refined embeddings...")
    refined_umap = reducer_umap.fit_transform(refined_embeddings)
    
    print("Computing t-SNE for original embeddings...")
    tsne = TSNE(n_components=2, random_state=42)
    original_tsne = tsne.fit_transform(original_embeddings)
    
    print("Computing t-SNE for refined embeddings...")
    refined_tsne = tsne.fit_transform(refined_embeddings)
    
    # Create the comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Plot function for individual subplots
    def plot_embeddings(ax, embeddings, title):
        for emotion in [0, 1, 2]:
            for speaker in [0, 1, 2]:
                mask = (emotion_labels == emotion) & (speaker_labels == speaker)
                if np.any(mask):
                    ax.scatter(
                        embeddings[mask, 0], 
                        embeddings[mask, 1],
                        c=colors[emotion], 
                        marker=markers[speaker],
                        alpha=0.7, 
                        edgecolors='k', 
                        linewidths=0.5,
                        s=30
                    )
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3)
    
    # Plot all four visualizations
    plot_embeddings(axes[0, 0], original_umap, "Original Content Embeddings - UMAP")
    plot_embeddings(axes[0, 1], original_tsne, "Original Content Embeddings - t-SNE")
    plot_embeddings(axes[1, 0], refined_umap, "WavShape Refined Content Embeddings - UMAP")
    plot_embeddings(axes[1, 1], refined_tsne, "WavShape Refined Content Embeddings - t-SNE")
    
    # Create legend
    handles = []
    
    # Speaker markers
    for speaker in [0, 1, 2]:
        handles.append(Line2D(
            [0], [0], 
            marker=markers[speaker], 
            color='w', 
            label=f'Speaker {speaker+1}',
            markerfacecolor='gray', 
            markersize=10, 
            markeredgecolor='k'
        ))
    
    # Emotion colors
    for emotion in [0, 1, 2]:
        emotion_names = ['confused', 'default', 'happy']
        handles.append(Line2D(
            [0], [0], 
            marker='o', 
            color='w', 
            label=emotion_names[emotion],
            markerfacecolor=colors[emotion], 
            markersize=10, 
            markeredgecolor='k'
        ))
    
    # Add legend to the figure
    fig.legend(handles=handles, title='Speaker (shape) / Emotion (color)', 
              loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=6, fontsize=12)
    
    # Add overall title
    fig.suptitle('Content Embeddings Comparison: Original vs WavShape Refined', fontsize=16, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison visualization saved to: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Create comparison plots for content embeddings')
    parser.add_argument('--experiment_dir', type=str, required=True, 
                       help='Path to the experiment directory')
    parser.add_argument('--embeddings_dir', type=str, default='extracted_content_embeddings',
                       help='Directory containing content embeddings')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load saved embeddings
    embeddings_dir = Path(args.embeddings_dir)
    print(f"Loading embeddings from: {embeddings_dir}")
    
    try:
        embeddings = np.load(embeddings_dir / "facodec_content_embeddings.npy")
        emotions = np.load(embeddings_dir / "emotion_labels.npy")
        speakers = np.load(embeddings_dir / "speaker_labels.npy")
        
        print(f"Loaded {len(embeddings)} content embeddings")
        print(f"Content embedding shape: {embeddings.shape}")
        print(f"Emotion labels: {np.unique(emotions)}")
        print(f"Speaker labels: {np.unique(speakers)}")
        
    except Exception as e:
        print(f"Error loading embeddings: {e}")
        return
    
    # Find experiment directory
    experiment_dir = Path(args.experiment_dir)
    if not experiment_dir.exists():
        print(f"Experiment directory not found: {experiment_dir}")
        return
    
    # Load trained encoder and create refined embeddings
    try:
        encoder_model = load_trained_encoder(experiment_dir, device)
        
        # Convert embeddings to tensor
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
        
        # Extract refined embeddings
        with torch.no_grad():
            refined_embeddings = encoder_model(embeddings_tensor).cpu().numpy()
        
        print(f"Refined embeddings shape: {refined_embeddings.shape}")
        
        # Create comparison visualization
        save_path = experiment_dir / "content_embeddings_comparison.png"
        create_comparison_visualization(
            embeddings, 
            refined_embeddings,
            emotions, 
            speakers, 
            save_path=save_path
        )
        
        # Save refined embeddings
        np.save(experiment_dir / "wavshape_content_embeddings.npy", refined_embeddings)
        np.save(experiment_dir / "content_emotion_labels.npy", emotions)
        np.save(experiment_dir / "content_speaker_labels.npy", speakers)
        print(f"Refined content embeddings saved to: {experiment_dir}")
        
    except Exception as e:
        print(f"Error with wavshape encoder: {e}")
        return


if __name__ == "__main__":
    main() 