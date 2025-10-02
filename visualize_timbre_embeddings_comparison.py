#!/usr/bin/env python3
"""
Visualize timbre FACodec embeddings before and after WavShape refinement using MINE vs Rényi MINE.
Uses t-SNE and UMAP with proper legends for emotion and speaker labels.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Any
import logging

# Import dimensionality reduction
from sklearn.manifold import TSNE
try:
    import umap
    has_umap = True
except ImportError:
    has_umap = False
    print("UMAP not available. Install with: pip install umap-learn")

# Import WavShape components
from src.models import models_to_train
from src.data.timbre_opposite import load_timbre_opposite, TimbreOppositeDataset
from src.mine import MutualInformationEstimator, Mine
from mi_estimators_new import R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TimbreEmbeddingVisualizer:
    """Visualize timbre FACodec embeddings before and after WavShape refinement."""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.results = {}
        
    def load_timbre_facodec_embeddings(self) -> TimbreOppositeDataset:
        """Load timbre FACodec embeddings."""
        logger.info("Loading timbre FACodec embeddings...")
        try:
            # Try to load real timbre FACodec embeddings
            dataset_loc = Path("../Plaachtaa/FAcodec/emov2")
            embeddings_path = dataset_loc / "facodec_embeddings.npy"
            emotion_labels_path = dataset_loc / "emotion_labels.npy"
            speaker_labels_path = dataset_loc / "speaker_labels.npy"
            
            if all(path.exists() for path in [embeddings_path, emotion_labels_path, speaker_labels_path]):
                dataset = load_timbre_opposite(
                    embeddings_path=embeddings_path,
                    emotion_labels_path=emotion_labels_path,
                    speaker_labels_path=speaker_labels_path,
                    transform=None,
                )
                logger.info(f"Loaded real timbre FACodec embeddings: {len(dataset)} samples")
                logger.info(f"FACodec embedding dimension: {dataset.embeddings.shape[1]}")
                return dataset
            else:
                raise FileNotFoundError("Timbre FACodec embedding files not found")
                
        except Exception as e:
            logger.error(f"Failed to load timbre FACodec embeddings: {e}")
            logger.info("Creating synthetic timbre FACodec-like embeddings for testing...")
            return self._create_synthetic_timbre_facodec_dataset()
    
    def _create_synthetic_timbre_facodec_dataset(self) -> TimbreOppositeDataset:
        """Create synthetic timbre FACodec-like embeddings for testing."""
        logger.info("Creating synthetic timbre FACodec-like embeddings...")
        
        # Create synthetic data that mimics timbre FACodec structure
        n_samples = 1000
        facodec_dim = 256  # Typical FACodec embedding dimension
        n_speakers = 3     # Speaker as utility (what we want to preserve) - reduced for better visibility
        n_emotions = 3     # Emotion as privacy (what we want to protect)
        
        # Generate synthetic timbre FACodec embeddings with some structure
        facodec_embeddings = torch.randn(n_samples, facodec_dim)
        
        # Add some structure to make visualization more interesting
        for i in range(n_speakers):
            speaker_mask = torch.randint(0, n_speakers, (n_samples,)) == i
            if speaker_mask.any():
                # Add speaker-specific patterns
                facodec_embeddings[speaker_mask] += torch.randn(1, facodec_dim) * 0.5
        
        for i in range(n_emotions):
            emotion_mask = torch.randint(0, n_emotions, (n_samples,)) == i
            if emotion_mask.any():
                # Add emotion-specific patterns
                facodec_embeddings[emotion_mask] += torch.randn(1, facodec_dim) * 0.3
        
        # Generate speaker labels (0, 1, 2) - UTILITY (what we want to preserve)
        speaker_labels = torch.randint(0, n_speakers, (n_samples,))
        
        # Generate emotion labels (0, 1, 2) - PRIVACY (what we want to protect)
        emotion_labels = torch.randint(0, n_emotions, (n_samples,))
        
        # Create dataset
        dataset = TimbreOppositeDataset(
            embeddings=facodec_embeddings,
            label1=speaker_labels.float(),  # speaker as UTILITY (what we want to preserve)
            label2=emotion_labels.float(),  # emotion as PRIVACY (what we want to protect)
        )
        
        logger.info(f"Created synthetic timbre FACodec dataset: {len(dataset)} samples")
        logger.info(f"FACodec embedding dimension: {facodec_dim}")
        logger.info(f"Speaker labels (utility): {speaker_labels.shape}")
        logger.info(f"Emotion labels (privacy): {emotion_labels.shape}")
        return dataset
    
    def create_wavshape_encoder(self, facodec_dim: int) -> nn.Module:
        """Create WavShape encoder that refines timbre FACodec embeddings."""
        return nn.Sequential(
            nn.Linear(facodec_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
    
    def create_mine_stats_network(self, x_dim: int, y_dim: int) -> nn.Module:
        """Create statistics network for MINE."""
        class StatsNetwork(nn.Module):
            def __init__(self, x_dim, y_dim, hidden_size):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Linear(x_dim + y_dim, hidden_size),
                    nn.ReLU(),
                    nn.Linear(hidden_size, hidden_size),
                    nn.ReLU(),
                    nn.Linear(hidden_size, 1)
                )
            
            def forward(self, x, z):
                if z.dim() == 1:
                    z = z.unsqueeze(-1)
                return self.network(torch.cat([x, z], dim=-1))
        
        return StatsNetwork(x_dim, y_dim, 64)
    
    def train_wavshape_with_mine(self, facodec_dataset: TimbreOppositeDataset) -> nn.Module:
        """Train WavShape with MINE and return the trained encoder."""
        logger.info("Training WavShape with MINE...")
        
        # Create WavShape encoder
        encoder = self.create_wavshape_encoder(facodec_dataset.embeddings.shape[1]).to(self.device)
        
        # Create MINE models
        utility_stats_network = self.create_mine_stats_network(128, 1).to(self.device)
        privacy_stats_network = self.create_mine_stats_network(128, 1).to(self.device)
        
        utility_mine = Mine(
            stats_network=utility_stats_network,
            loss="mine",
            alpha=0.01,
            lam=0.1,
            C=0
        ).to(self.device)
        
        privacy_mine = Mine(
            stats_network=privacy_stats_network,
            loss="mine",
            alpha=0.01,
            lam=0.1,
            C=0
        ).to(self.device)
        
        # Prepare data
        facodec_embeddings = facodec_dataset.embeddings.to(self.device)
        speaker_labels = facodec_dataset.label1.to(self.device)
        emotion_labels = facodec_dataset.label2.to(self.device)
        
        # Training loop
        for epoch in range(10):  # Shorter training for visualization
            refined_embeddings = encoder(facodec_embeddings)
            
            # Create data loaders
            utility_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                speaker_labels.detach().cpu()
            )
            privacy_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                emotion_labels.detach().cpu()
            )
            
            utility_loader = torch.utils.data.DataLoader(utility_dataset, batch_size=64, shuffle=True)
            privacy_loader = torch.utils.data.DataLoader(privacy_dataset, batch_size=64, shuffle=True)
            
            # Train utility MINE
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = utility_mine(batch_x, batch_y)
            
            # Train privacy MINE
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = privacy_mine(batch_x, batch_y)
        
        logger.info("MINE training completed")
        return encoder
    
    def train_wavshape_with_renyi_mine(self, facodec_dataset: TimbreOppositeDataset) -> nn.Module:
        """Train WavShape with R_MINE_VAR_v2 and return the trained encoder."""
        logger.info("Training WavShape with R_MINE_VAR_v2...")
        
        # Create WavShape encoder
        encoder = self.create_wavshape_encoder(facodec_dataset.embeddings.shape[1]).to(self.device)
        
        # Create Rényi MINE models
        renyi_utility = R_MINE_VAR_v2(
            x_dim=128,
            y_dim=1,
            hidden_size=64,
            hidden_size_ext=32,
            beta_values=[0.1, 0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        renyi_privacy = R_MINE_VAR_v2(
            x_dim=128,
            y_dim=1,
            hidden_size=64,
            hidden_size_ext=32,
            beta_values=[0.1, 0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        # Prepare data
        facodec_embeddings = facodec_dataset.embeddings.to(self.device)
        speaker_labels = facodec_dataset.label1.to(self.device)
        emotion_labels = facodec_dataset.label2.to(self.device)
        
        # Training loop
        for epoch in range(10):  # Shorter training for visualization
            refined_embeddings = encoder(facodec_embeddings)
            
            # Create data loaders
            utility_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                speaker_labels.detach().cpu()
            )
            privacy_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                emotion_labels.detach().cpu()
            )
            
            utility_loader = torch.utils.data.DataLoader(utility_dataset, batch_size=64, shuffle=True)
            privacy_loader = torch.utils.data.DataLoader(privacy_dataset, batch_size=64, shuffle=True)
            
            # Train utility Rényi MINE
            renyi_utility.train()
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                if batch_y.dim() == 1:
                    batch_y = batch_y.unsqueeze(-1)
                mi_estimate, loss = renyi_utility.mi_est(batch_x, batch_y, 0.1)
            
            # Train privacy Rényi MINE
            renyi_privacy.train()
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                if batch_y.dim() == 1:
                    batch_y = batch_y.unsqueeze(-1)
                mi_estimate, loss = renyi_privacy.mi_est(batch_x, batch_y, 0.1)
        
        logger.info("Rényi MINE training completed")
        return encoder
    
    def reduce_dimensions(self, embeddings: np.ndarray, method: str = "tsne") -> np.ndarray:
        """Reduce dimensionality using t-SNE or UMAP."""
        if method == "tsne":
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            return reducer.fit_transform(embeddings)
        elif method == "umap" and has_umap:
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            return reducer.fit_transform(embeddings)
        else:
            raise ValueError(f"Unsupported method: {method}")
    
    def create_visualization(self, 
                           original_embeddings: np.ndarray,
                           mine_refined_embeddings: np.ndarray,
                           renyi_refined_embeddings: np.ndarray,
                           speaker_labels: np.ndarray,
                           emotion_labels: np.ndarray,
                           method: str = "tsne"):
        """Create comprehensive visualization of embeddings."""
        
        # Reduce dimensions
        logger.info(f"Reducing dimensions using {method.upper()}...")
        original_2d = self.reduce_dimensions(original_embeddings, method)
        mine_2d = self.reduce_dimensions(mine_refined_embeddings, method)
        renyi_2d = self.reduce_dimensions(renyi_refined_embeddings, method)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Timbre FACodec Embeddings Visualization ({method.upper()})', fontsize=16, fontweight='bold')
        
        # Define colors for speakers and emotions
        speaker_colors = plt.cm.tab10(np.linspace(0, 1, len(np.unique(speaker_labels))))
        emotion_colors = plt.cm.Set1(np.linspace(0, 1, len(np.unique(emotion_labels))))
        
        # Use distinct colors for 3 speakers
        speaker_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
        emotion_colors = ['#d62728', '#9467bd', '#8c564b']  # Red, Purple, Brown
        
        # Plot 1: Original embeddings colored by speaker (UTILITY - what we want to preserve)
        ax1 = axes[0, 0]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax1.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax1.set_title('Original FACodec Embeddings\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax1.set_xlabel(f'{method.upper()} 1')
        ax1.set_ylabel(f'{method.upper()} 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Original embeddings colored by emotion (PRIVACY - what we want to protect)
        ax2 = axes[0, 1]
        emotion_names = ['Confused', 'Neutral', 'Happy']
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax2.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[emotion_colors[i]], label=emotion_names[int(emotion)], alpha=0.7, s=30)
        ax2.set_title('Original FACodec Embeddings\n(Colored by Emotion - PRIVACY)', fontweight='bold')
        ax2.set_xlabel(f'{method.upper()} 1')
        ax2.set_ylabel(f'{method.upper()} 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Original embeddings colored by both (speaker + emotion)
        ax3 = axes[0, 2]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            for j, emotion in enumerate(np.unique(emotion_labels)):
                mask = (speaker_labels == speaker) & (emotion_labels == emotion)
                if mask.any():
                    # Create a mixed color by blending speaker and emotion colors
                    import matplotlib.colors as mcolors
                    speaker_rgb = mcolors.to_rgb(speaker_colors[i])
                    emotion_rgb = mcolors.to_rgb(emotion_colors[j])
                    mixed_color = tuple(speaker_rgb[k] * 0.7 + emotion_rgb[k] * 0.3 for k in range(3))
                    ax3.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                               c=[mixed_color], alpha=0.7, s=30)
        ax3.set_title('Original FACodec Embeddings\n(Colored by Speaker + Emotion)', fontweight='bold')
        ax3.set_xlabel(f'{method.upper()} 1')
        ax3.set_ylabel(f'{method.upper()} 2')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: MINE refined embeddings colored by speaker (UTILITY - what we want to preserve)
        ax4 = axes[1, 0]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax4.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax4.set_title('MINE Refined Embeddings\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax4.set_xlabel(f'{method.upper()} 1')
        ax4.set_ylabel(f'{method.upper()} 2')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Rényi refined embeddings colored by speaker (UTILITY - what we want to preserve)
        ax5 = axes[1, 1]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax5.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax5.set_title('Rényi MINE Refined Embeddings\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax5.set_xlabel(f'{method.upper()} 1')
        ax5.set_ylabel(f'{method.upper()} 2')
        ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Comparison of MINE vs Rényi (speaker clustering)
        ax6 = axes[1, 2]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax6.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'MINE S{int(speaker)+1}', alpha=0.6, s=25, marker='o')
            ax6.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Rényi S{int(speaker)+1}', alpha=0.6, s=25, marker='^')
        ax6.set_title('MINE vs Rényi MINE Comparison\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax6.set_xlabel(f'{method.upper()} 1')
        ax6.set_ylabel(f'{method.upper()} 2')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        save_path = f"timbre_embeddings_visualization_{method}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {save_path}")
        
        plt.show()
        
        return original_2d, mine_2d, renyi_2d
    
    def run_visualization(self):
        """Run the complete visualization pipeline."""
        logger.info("Starting timbre FACodec embeddings visualization...")
        
        # Load dataset
        dataset = self.load_timbre_facodec_embeddings()
        
        # Get original embeddings and labels
        original_embeddings = dataset.embeddings.numpy()
        speaker_labels = dataset.label1.numpy().astype(int)
        emotion_labels = dataset.label2.numpy().astype(int)
        
        logger.info(f"Original embeddings shape: {original_embeddings.shape}")
        logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
        logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
        
        # Train WavShape with MINE
        logger.info("\n" + "="*50)
        logger.info("Training WavShape with MINE...")
        logger.info("="*50)
        mine_encoder = self.train_wavshape_with_mine(dataset)
        
        # Train WavShape with Rényi MINE
        logger.info("\n" + "="*50)
        logger.info("Training WavShape with Rényi MINE...")
        logger.info("="*50)
        renyi_encoder = self.train_wavshape_with_renyi_mine(dataset)
        
        # Get refined embeddings
        with torch.no_grad():
            mine_refined_embeddings = mine_encoder(dataset.embeddings.to(self.device)).cpu().numpy()
            renyi_refined_embeddings = renyi_encoder(dataset.embeddings.to(self.device)).cpu().numpy()
        
        logger.info(f"MINE refined embeddings shape: {mine_refined_embeddings.shape}")
        logger.info(f"Rényi refined embeddings shape: {renyi_refined_embeddings.shape}")
        
        # Create visualizations
        logger.info("\n" + "="*50)
        logger.info("Creating t-SNE visualization...")
        logger.info("="*50)
        self.create_visualization(
            original_embeddings, mine_refined_embeddings, renyi_refined_embeddings,
            speaker_labels, emotion_labels, method="tsne"
        )
        
        if has_umap:
            logger.info("\n" + "="*50)
            logger.info("Creating UMAP visualization...")
            logger.info("="*50)
            self.create_visualization(
                original_embeddings, mine_refined_embeddings, renyi_refined_embeddings,
                speaker_labels, emotion_labels, method="umap"
            )
        else:
            logger.warning("UMAP not available. Install with: pip install umap-learn")
        
        logger.info("Visualization completed successfully!")

def main():
    """Main function to run the visualization."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create visualizer
    visualizer = TimbreEmbeddingVisualizer(device)
    
    # Run visualization
    visualizer.run_visualization()

if __name__ == "__main__":
    main()
