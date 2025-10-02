#!/usr/bin/env python3
"""
Create comparison plots showing UMAP and t-SNE side by side for original and refined embeddings.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from sklearn.manifold import TSNE
try:
    import umap
    has_umap = True
except ImportError:
    has_umap = False


def load_trained_encoder(experiment_dir: Path, device: torch.device):
    """Load the trained encoder from the experiment directory."""
    # Create a custom encoder that matches the saved architecture
    class CustomEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(768, 768),  # layer 0
                torch.nn.ReLU(),            # layer 1
                torch.nn.Linear(768, 384),  # layer 2
                torch.nn.ReLU(),            # layer 3
                torch.nn.Linear(384, 128),  # layer 4
                torch.nn.ReLU(),            # layer 5
                torch.nn.Linear(128, 128)   # layer 6 (additional layer)
            )
        
        def forward(self, x):
            x = x.float()
            return self.layers(x)
    
    encoder_model = CustomEncoder()
    
    # Load the best encoder weights
    encoder_weights_dir = experiment_dir / "encoder_weights"
    weight_files = list(encoder_weights_dir.glob("model_*.pt"))
    best_model_path = max(weight_files, key=lambda x: int(x.stem.split('_')[1]))
    print(f"Loading encoder weights from: {best_model_path}")
    
    encoder_model.load_state_dict(torch.load(best_model_path, map_location=device))
    encoder_model.to(device)
    encoder_model.eval()
    
    return encoder_model


def create_comparison_visualization(original_embeddings, refined_embeddings, emotion_labels, speaker_labels, save_path=None):
    """Create side-by-side comparison of UMAP and t-SNE for original and refined embeddings."""
    # Define color and marker mappings
    emotion_colors = {
        0: 'yellow',   # confused
        1: 'blue',     # default
        2: 'red'       # happy
    }
    
    speaker_markers = {
        0: 'o',        # ex01
        1: 's',        # ex02
        2: '^'         # ex04
    }
    
    emotion_names = {0: 'confused', 1: 'default', 2: 'happy'}
    speaker_names = {0: 'ex01', 1: 'ex02', 2: 'ex04'}
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Perform dimensionality reduction for original embeddings
    print("Processing original embeddings...")
    
    # UMAP for original
    if has_umap:
        print("UMAP for original embeddings...")
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        original_umap = reducer.fit_transform(original_embeddings)
    else:
        print("UMAP not available, using t-SNE for both...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(original_embeddings)-1))
        original_umap = tsne.fit_transform(original_embeddings)
    
    # t-SNE for original
    print("t-SNE for original embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(original_embeddings)-1))
    original_tsne = tsne.fit_transform(original_embeddings)
    
    # Perform dimensionality reduction for refined embeddings
    print("Processing refined embeddings...")
    
    # UMAP for refined
    if has_umap:
        print("UMAP for refined embeddings...")
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        refined_umap = reducer.fit_transform(refined_embeddings)
    else:
        print("UMAP not available, using t-SNE for both...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(refined_embeddings)-1))
        refined_umap = tsne.fit_transform(refined_embeddings)
    
    # t-SNE for refined
    print("t-SNE for refined embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(refined_embeddings)-1))
    refined_tsne = tsne.fit_transform(refined_embeddings)
    
    # Plot function
    def plot_embeddings(ax, embeddings, title):
        for emotion_id in np.unique(emotion_labels):
            for speaker_id in np.unique(speaker_labels):
                # Find indices for this combination
                mask = (emotion_labels == emotion_id) & (speaker_labels == speaker_id)
                if not np.any(mask):
                    continue
                
                ax.scatter(embeddings[mask, 0], embeddings[mask, 1],
                          c=emotion_colors[emotion_id], marker=speaker_markers[speaker_id],
                          label=f"{emotion_names[emotion_id]} ({speaker_names[speaker_id]})",
                          alpha=0.7, edgecolors='k', linewidths=0.5, s=30)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # Plot all four visualizations
    plot_embeddings(axes[0, 0], original_umap, "Original FACodec Embeddings - UMAP")
    plot_embeddings(axes[0, 1], original_tsne, "Original FACodec Embeddings - t-SNE")
    plot_embeddings(axes[1, 0], refined_umap, "WavShape Refined Embeddings - UMAP")
    plot_embeddings(axes[1, 1], refined_tsne, "WavShape Refined Embeddings - t-SNE")
    
    # Create custom legend
    handles = []
    from matplotlib.lines import Line2D
    
    # Add speaker markers to legend
    for speaker_id, marker in speaker_markers.items():
        handles.append(Line2D([0], [0], marker=marker, color='w', 
                             label=speaker_names[speaker_id],
                             markerfacecolor='gray', markersize=10, markeredgecolor='k'))
    
    # Add emotion colors to legend
    for emotion_id, color in emotion_colors.items():
        handles.append(Line2D([0], [0], marker='o', color='w', 
                             label=emotion_names[emotion_id],
                             markerfacecolor=color, markersize=10, markeredgecolor='k'))
    
    # Add legend to the figure
    fig.legend(handles=handles, title='Emotion (color) / Speaker (shape)', 
              loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=6, fontsize=12)
    
    # Add overall title
    fig.suptitle('Comparison of Original vs WavShape Refined Embeddings\nSpeaker Identity (Public) vs Emotion (Private)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # Make room for legend
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison visualization saved to: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Create comparison plots of original vs refined embeddings')
    parser.add_argument('--experiment', type=str, default=None,
                       help='Experiment directory name (default: latest)')
    parser.add_argument('--embeddings_dir', type=str, default='extracted_embeddings',
                       help='Directory containing saved embeddings')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load saved embeddings
    embeddings_dir = Path(args.embeddings_dir)
    print(f"Loading embeddings from: {embeddings_dir}")
    
    try:
        embeddings = np.load(embeddings_dir / "facodec_embeddings.npy")
        emotions = np.load(embeddings_dir / "emotion_labels.npy")
        speakers = np.load(embeddings_dir / "speaker_labels.npy")
        
        print(f"Loaded {len(embeddings)} embeddings")
        print(f"Embedding shape: {embeddings.shape}")
        print(f"Emotion labels: {np.unique(emotions)}")
        print(f"Speaker labels: {np.unique(speakers)}")
    except Exception as e:
        print(f"Error loading embeddings: {e}")
        return
    
    # Find experiment directory
    exp_dir = Path("exps/training")
    if not exp_dir.exists():
        print("No experiments found!")
        return
    
    if args.experiment:
        experiment_dir = exp_dir / args.experiment
        if not experiment_dir.exists():
            print(f"Experiment directory not found: {experiment_dir}")
            return
    else:
        # Use the latest experiment
        exp_dirs = [d for d in exp_dir.iterdir() if d.is_dir()]
        experiment_dir = max(exp_dirs, key=lambda x: x.name)
    
    print(f"Using experiment: {experiment_dir.name}")
    
    # Load trained encoder and create refined embeddings
    try:
        encoder_model = load_trained_encoder(experiment_dir, device)
        print("Successfully loaded trained encoder")
        
        # Pad or truncate embeddings to 768 dimensions if needed
        if embeddings.shape[1] != 768:
            if embeddings.shape[1] < 768:
                # Pad with zeros
                padding = np.zeros((embeddings.shape[0], 768 - embeddings.shape[1]))
                embeddings_padded = np.hstack([embeddings, padding])
            else:
                # Truncate
                embeddings_padded = embeddings[:, :768]
        else:
            embeddings_padded = embeddings
        
        # Convert to torch tensors
        embeddings_tensor = torch.tensor(embeddings_padded, dtype=torch.float32).to(device)
        
        # Extract refined embeddings using the trained encoder
        print("Extracting refined embeddings with wavshape encoder...")
        with torch.no_grad():
            refined_embeddings = encoder_model(embeddings_tensor).cpu().numpy()
        
        print(f"Refined embedding shape: {refined_embeddings.shape}")
        
        # Create comparison visualization
        save_path = experiment_dir / "embeddings_comparison.png"
        create_comparison_visualization(
            embeddings, 
            refined_embeddings,
            emotions, 
            speakers, 
            save_path=save_path
        )
        
    except Exception as e:
        print(f"Error with wavshape encoder: {e}")
        return


if __name__ == "__main__":
    main() 