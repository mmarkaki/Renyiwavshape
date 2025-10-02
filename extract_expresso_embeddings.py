#!/usr/bin/env python3
"""
Extract FACodec embeddings from Expresso dataset and visualize with wavshape encoder.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import os
from sklearn.manifold import TSNE
try:
    import umap
    has_umap = True
except ImportError:
    has_umap = False

# Import wavshape components
import sys
sys.path.append('.')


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


def extract_facodec_embeddings(data_dir: Path):
    """
    Extract FACodec embeddings from the Expresso dataset directory structure.
    
    Args:
        data_dir: Path to the Expresso dataset root directory
        
    Returns:
        Tuple of (embeddings, emotions, speakers)
    """
    # Define emotion and speaker mappings
    emotion_mapping = {
        'confused': 0, 'default': 1, 'happy': 2
    }
    
    # Collect all embeddings and labels
    all_embeddings = []
    all_emotions = []
    all_speakers = []
    
    # Walk through the directory structure: Plaachtaa/FAcodec/emov2/{speaker}/{emotion}/base/...
    for speaker_dir in data_dir.iterdir():
        if speaker_dir.is_dir() and speaker_dir.name != "processed":
            speaker_id = speaker_dir.name
            
            for emotion_dir in speaker_dir.iterdir():
                if emotion_dir.is_dir() and emotion_dir.name in emotion_mapping:
                    emotion = emotion_dir.name
                    base_dir = emotion_dir / "base"
                    
                    if base_dir.exists():
                        # Look for FACodec embedding files
                        for file_path in base_dir.rglob("*.npy"):
                            try:
                                # Load embedding
                                embedding = np.load(file_path)
                                if embedding.ndim == 1:
                                    embedding = embedding.reshape(1, -1)
                                
                                # Pad or truncate to 768 dimensions if needed
                                if embedding.shape[1] != 768:
                                    if embedding.shape[1] < 768:
                                        # Pad with zeros
                                        padding = np.zeros((embedding.shape[0], 768 - embedding.shape[1]))
                                        embedding = np.hstack([embedding, padding])
                                    else:
                                        # Truncate
                                        embedding = embedding[:, :768]
                                
                                all_embeddings.append(embedding)
                                all_emotions.append(emotion_mapping[emotion])
                                all_speakers.append(speaker_id)
                                
                            except Exception as e:
                                print(f"Error loading {file_path}: {e}")
                                continue
                        
                        # Also check for .pt files
                        for file_path in base_dir.rglob("*.pt"):
                            try:
                                # Load embedding
                                embedding = torch.load(file_path, map_location='cpu')
                                if isinstance(embedding, torch.Tensor):
                                    embedding = embedding.numpy()
                                if embedding.ndim == 1:
                                    embedding = embedding.reshape(1, -1)
                                
                                # Pad or truncate to 768 dimensions if needed
                                if embedding.shape[1] != 768:
                                    if embedding.shape[1] < 768:
                                        # Pad with zeros
                                        padding = np.zeros((embedding.shape[0], 768 - embedding.shape[1]))
                                        embedding = np.hstack([embedding, padding])
                                    else:
                                        # Truncate
                                        embedding = embedding[:, :768]
                                
                                all_embeddings.append(embedding)
                                all_emotions.append(emotion_mapping[emotion])
                                all_speakers.append(speaker_id)
                                
                            except Exception as e:
                                print(f"Error loading {file_path}: {e}")
                                continue
    
    if not all_embeddings:
        raise ValueError("No embeddings found in the specified directory structure")
    
    # Convert to numpy arrays
    all_embeddings = np.vstack(all_embeddings)
    all_emotions = np.array(all_emotions)
    all_speakers = np.array(all_speakers)
    
    # Create speaker mapping
    unique_speakers = np.unique(all_speakers)
    speaker_mapping = {speaker: idx for idx, speaker in enumerate(unique_speakers)}
    all_speakers_encoded = np.array([speaker_mapping[s] for s in all_speakers])
    
    print(f"Loaded {len(all_embeddings)} samples")
    print(f"Embedding shape: {all_embeddings.shape}")
    print(f"Number of emotions: {len(emotion_mapping)}")
    print(f"Number of speakers: {len(unique_speakers)}")
    
    return all_embeddings, all_emotions, all_speakers_encoded


def create_visualization(embeddings, emotion_labels, speaker_labels, method='umap', save_path=None):
    """Create UMAP or t-SNE visualization of the embeddings."""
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
    
    # Perform dimensionality reduction
    if method == 'umap':
        if not has_umap:
            print("UMAP not available, falling back to t-SNE")
            method = 'tsne'
        else:
            print("Performing UMAP dimensionality reduction...")
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
            reduced_embeddings = reducer.fit_transform(embeddings)
    else:
        print("Performing t-SNE dimensionality reduction...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)-1))
        reduced_embeddings = tsne.fit_transform(embeddings)
    
    # Create the plot
    plt.figure(figsize=(12, 10))
    
    # Plot each combination of emotion and speaker
    for emotion_id in np.unique(emotion_labels):
        for speaker_id in np.unique(speaker_labels):
            # Find indices for this combination
            mask = (emotion_labels == emotion_id) & (speaker_labels == speaker_id)
            if not np.any(mask):
                continue
            
            plt.scatter(reduced_embeddings[mask, 0], reduced_embeddings[mask, 1],
                       c=emotion_colors[emotion_id], marker=speaker_markers[speaker_id],
                       label=f"{emotion_names[emotion_id]} ({speaker_names[speaker_id]})",
                       alpha=0.7, edgecolors='k', linewidths=0.5, s=50)
    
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
    
    plt.legend(handles=handles, title='Emotion (color) / Speaker (shape)', 
              loc='best', fontsize=10, bbox_to_anchor=(1.05, 1))
    
    method_title = method.upper()
    plt.title(f'{method_title} of WavShape Refined Embeddings\nSpeaker Identity (Public) vs Emotion (Private)', 
              fontsize=14, fontweight='bold')
    plt.xlabel(f'{method_title} 1')
    plt.ylabel(f'{method_title} 2')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Extract and visualize Expresso embeddings with wavshape')
    parser.add_argument('--method', type=str, default='umap', choices=['umap', 'tsne'],
                       help='Dimensionality reduction method')
    parser.add_argument('--experiment', type=str, default=None,
                       help='Experiment directory name (default: latest)')
    parser.add_argument('--data_dir', type=str, default='../Plaachtaa/FAcodec/emov2',
                       help='Path to Expresso dataset directory')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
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
    
    # Load the trained encoder
    try:
        encoder_model = load_trained_encoder(experiment_dir, device)
        print("Successfully loaded trained encoder")
    except Exception as e:
        print(f"Error loading encoder: {e}")
        return
    
    # Extract FACodec embeddings
    try:
        data_dir = Path(args.data_dir)
        print(f"Extracting embeddings from: {data_dir}")
        embeddings, emotions, speakers = extract_facodec_embeddings(data_dir)
    except Exception as e:
        print(f"Error extracting embeddings: {e}")
        return
    
    # Convert to torch tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    
    # Extract refined embeddings using the trained encoder
    print("Extracting refined embeddings...")
    with torch.no_grad():
        refined_embeddings = encoder_model(embeddings_tensor).cpu().numpy()
    
    print(f"Extracted {len(refined_embeddings)} refined embeddings")
    print(f"Original embedding shape: {embeddings.shape}")
    print(f"Refined embedding shape: {refined_embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotions)}")
    print(f"Speaker labels: {np.unique(speakers)}")
    
    # Create visualization
    save_path = experiment_dir / f"wavshape_embeddings_{args.method}.png"
    create_visualization(
        refined_embeddings, 
        emotions, 
        speakers, 
        method=args.method,
        save_path=save_path
    )
    
    # Also save the embeddings for further analysis
    np.save(experiment_dir / "original_embeddings.npy", embeddings)
    np.save(experiment_dir / "refined_embeddings.npy", refined_embeddings)
    np.save(experiment_dir / "emotion_labels.npy", emotions)
    np.save(experiment_dir / "speaker_labels.npy", speakers)
    print(f"Embeddings saved to: {experiment_dir}")


if __name__ == "__main__":
    main() 