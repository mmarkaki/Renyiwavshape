#!/usr/bin/env python3
"""
Visualize timbre embeddings with opposite configuration using t-SNE.
This script loads original FACodec timbre embeddings and WavShape refined embeddings,
then creates t-SNE visualizations showing the utility-privacy trade-off.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
import pickle

def load_trained_encoder(experiment_dir: Path, device: torch.device):
    """Load the trained encoder from the experiment directory."""
    class CustomEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.Sequential(
                torch.nn.Linear(1024, 1024),  # layer 0 - timbre embeddings are 1024-dim
                torch.nn.ReLU(),              # layer 1
                torch.nn.Linear(1024, 512),   # layer 2
                torch.nn.ReLU(),              # layer 3
                torch.nn.Linear(512, 256),    # layer 4
                torch.nn.ReLU(),              # layer 5
                torch.nn.Linear(256, 128),    # layer 6
            )
        
        def forward(self, x):
            return self.layers(x)
    
    # Find the latest model file
    model_files = list(experiment_dir.glob("encoder_weights/model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No model files found in {experiment_dir}/encoder_weights/")
    
    # Sort by modification time and get the latest
    latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
    print(f"Loading encoder from: {latest_model}")
    
    # Load the model
    encoder = CustomEncoder()
    encoder.load_state_dict(torch.load(latest_model, map_location=device))
    encoder.to(device)
    encoder.eval()
    
    return encoder

def load_embeddings_and_labels():
    """Load original timbre embeddings and labels."""
    embeddings_path = Path("extracted_embeddings/facodec_embeddings.npy")
    emotion_labels_path = Path("extracted_embeddings/emotion_labels.npy")
    speaker_labels_path = Path("extracted_embeddings/speaker_labels.npy")
    
    embeddings = np.load(embeddings_path)
    emotion_labels = np.load(emotion_labels_path)
    speaker_labels = np.load(speaker_labels_path)
    
    print(f"Loaded {len(embeddings)} timbre embeddings")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    
    return embeddings, emotion_labels, speaker_labels

def get_refined_embeddings(encoder, embeddings, device):
    """Get refined embeddings using the trained encoder."""
    with torch.no_grad():
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
        refined_embeddings = encoder(embeddings_tensor)
        return refined_embeddings.cpu().numpy()

def create_tsne_visualization(embeddings, labels, title, filename, label_names=None):
    """Create t-SNE visualization of embeddings."""
    print(f"Creating t-SNE visualization for {title}...")
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_2d = tsne.fit_transform(embeddings)
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Color by emotion (utility)
    unique_labels = np.unique(labels)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label_names:
            label_name = label_names[label]
        else:
            label_name = f"Class {label}"
        
        plt.scatter(embedding_2d[mask, 0], embedding_2d[mask, 1], 
                   c=[colors[i]], label=label_name, alpha=0.7, s=30)
    
    plt.title(f"{title} - t-SNE Visualization\n(Colored by Emotion - Utility)", fontsize=14, fontweight='bold')
    plt.xlabel("t-SNE 1", fontsize=12)
    plt.ylabel("t-SNE 2", fontsize=12)
    plt.legend(title="Emotion", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()

def create_speaker_visualization_tsne(embeddings, labels, title, filename, label_names=None):
    """Create t-SNE visualization colored by speaker (privacy)."""
    print(f"Creating speaker t-SNE visualization for {title}...")
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_2d = tsne.fit_transform(embeddings)
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Color by speaker (privacy)
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        if label_names:
            label_name = label_names[label]
        else:
            label_name = f"Speaker {label}"
        
        plt.scatter(embedding_2d[mask, 0], embedding_2d[mask, 1], 
                   c=[colors[i]], label=label_name, alpha=0.7, s=30)
    
    plt.title(f"{title} - t-SNE Visualization\n(Colored by Speaker - Privacy)", fontsize=14, fontweight='bold')
    plt.xlabel("t-SNE 1", fontsize=12)
    plt.ylabel("t-SNE 2", fontsize=12)
    plt.legend(title="Speaker", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()

def create_combined_visualization_tsne(original_embeddings, refined_embeddings, emotion_labels, speaker_labels):
    """Create a combined t-SNE visualization showing both original and refined embeddings."""
    print("Creating combined t-SNE visualization...")
    
    # Apply t-SNE to both
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    
    original_2d = tsne.fit_transform(original_embeddings)
    refined_2d = tsne.fit_transform(refined_embeddings)
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Emotion label names
    emotion_names = {0: 'Confused', 1: 'Default', 2: 'Happy'}
    speaker_names = {0: 'Speaker 1', 1: 'Speaker 2', 2: 'Speaker 4'}
    
    # Original embeddings - colored by emotion
    unique_emotions = np.unique(emotion_labels)
    colors_emotion = plt.cm.Set1(np.linspace(0, 1, len(unique_emotions)))
    
    for i, emotion in enumerate(unique_emotions):
        mask = emotion_labels == emotion
        axes[0, 0].scatter(original_2d[mask, 0], original_2d[mask, 1], 
                          c=[colors_emotion[i]], label=emotion_names[emotion], alpha=0.7, s=30)
    
    axes[0, 0].set_title("Original Timbre Embeddings\n(Colored by Emotion - Utility)", fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel("t-SNE 1", fontsize=12)
    axes[0, 0].set_ylabel("t-SNE 2", fontsize=12)
    axes[0, 0].legend(title="Emotion", fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Original embeddings - colored by speaker
    unique_speakers = np.unique(speaker_labels)
    colors_speaker = plt.cm.tab10(np.linspace(0, 1, len(unique_speakers)))
    
    for i, speaker in enumerate(unique_speakers):
        mask = speaker_labels == speaker
        axes[0, 1].scatter(original_2d[mask, 0], original_2d[mask, 1], 
                          c=[colors_speaker[i]], label=speaker_names[speaker], alpha=0.7, s=30)
    
    axes[0, 1].set_title("Original Timbre Embeddings\n(Colored by Speaker - Privacy)", fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel("t-SNE 1", fontsize=12)
    axes[0, 1].set_ylabel("t-SNE 2", fontsize=12)
    axes[0, 1].legend(title="Speaker", fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Refined embeddings - colored by emotion
    for i, emotion in enumerate(unique_emotions):
        mask = emotion_labels == emotion
        axes[1, 0].scatter(refined_2d[mask, 0], refined_2d[mask, 1], 
                          c=[colors_emotion[i]], label=emotion_names[emotion], alpha=0.7, s=30)
    
    axes[1, 0].set_title("WavShape Refined Timbre Embeddings\n(Colored by Emotion - Utility)", fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel("t-SNE 1", fontsize=12)
    axes[1, 0].set_ylabel("t-SNE 2", fontsize=12)
    axes[1, 0].legend(title="Emotion", fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Refined embeddings - colored by speaker
    for i, speaker in enumerate(unique_speakers):
        mask = speaker_labels == speaker
        axes[1, 1].scatter(refined_2d[mask, 0], refined_2d[mask, 1], 
                          c=[colors_speaker[i]], label=speaker_names[speaker], alpha=0.7, s=30)
    
    axes[1, 1].set_title("WavShape Refined Timbre Embeddings\n(Colored by Speaker - Privacy)", fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel("t-SNE 1", fontsize=12)
    axes[1, 1].set_ylabel("t-SNE 2", fontsize=12)
    axes[1, 1].legend(title="Speaker", fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle("Timbre Embeddings: Original vs WavShape Refined (Opposite Config) - t-SNE\n(Emotion as Utility, Speaker as Privacy)", 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save the plot
    output_file = "timbre_opposite_embeddings_comparison_tsne.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved combined t-SNE visualization: {output_file}")
    plt.close()

def main():
    """Main function to create all t-SNE visualizations."""
    print("Starting timbre opposite embeddings t-SNE visualization...")
    
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load embeddings and labels
    original_embeddings, emotion_labels, speaker_labels = load_embeddings_and_labels()
    
    # Find the latest experiment directory
    exps_dir = Path("exps/training")
    experiment_dirs = [d for d in exps_dir.iterdir() if d.is_dir()]
    
    if not experiment_dirs:
        print("No experiment directories found!")
        return
    
    # Get the latest experiment
    latest_experiment = max(experiment_dirs, key=lambda x: x.stat().st_mtime)
    print(f"Using experiment: {latest_experiment}")
    
    # Load the trained encoder
    try:
        encoder = load_trained_encoder(latest_experiment, device)
        print("Successfully loaded trained encoder")
    except Exception as e:
        print(f"Error loading encoder: {e}")
        return
    
    # Get refined embeddings
    refined_embeddings = get_refined_embeddings(encoder, original_embeddings, device)
    print(f"Refined embeddings shape: {refined_embeddings.shape}")
    
    # Create output directory
    output_dir = Path("timbre_opposite_visualizations_tsne")
    output_dir.mkdir(exist_ok=True)
    
    # Label mappings
    emotion_names = {0: 'Confused', 1: 'Default', 2: 'Happy'}
    speaker_names = {0: 'Speaker 1', 1: 'Speaker 2', 2: 'Speaker 4'}
    
    # Create individual visualizations
    create_tsne_visualization(
        original_embeddings, emotion_labels, 
        "Original Timbre Embeddings", 
        output_dir / "original_timbre_opposite_emotion_tsne.png",
        emotion_names
    )
    
    create_speaker_visualization_tsne(
        original_embeddings, speaker_labels, 
        "Original Timbre Embeddings", 
        output_dir / "original_timbre_opposite_speaker_tsne.png",
        speaker_names
    )
    
    create_tsne_visualization(
        refined_embeddings, emotion_labels, 
        "WavShape Refined Timbre Embeddings", 
        output_dir / "refined_timbre_opposite_emotion_tsne.png",
        emotion_names
    )
    
    create_speaker_visualization_tsne(
        refined_embeddings, speaker_labels, 
        "WavShape Refined Timbre Embeddings", 
        output_dir / "refined_timbre_opposite_speaker_tsne.png",
        speaker_names
    )
    
    # Create combined visualization
    create_combined_visualization_tsne(original_embeddings, refined_embeddings, emotion_labels, speaker_labels)
    
    print("\nAll t-SNE visualizations completed!")
    print(f"Individual plots saved in: {output_dir}")
    print("Combined comparison saved as: timbre_opposite_embeddings_comparison_tsne.png")

if __name__ == "__main__":
    main() 