#!/usr/bin/env python3
"""
Timbre FACodec Embeddings Visualization with Privacy/Utility Switched
- Speaker as PRIVACY (what we want to protect)
- Emotion as UTILITY (what we want to preserve)
- 3 speakers for better visibility
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap
import logging
import os
from pathlib import Path

# Import existing modules
from src.models import models_to_train
from src.data.timbre_opposite import load_timbre_opposite, TimbreOppositeDataset
from src.utils.config import MineParams, EncoderParams
from src.mine import MutualInformationEstimator

# Import Rényi MINE estimators
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v3

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TimbreEmbeddingsVisualizerPrivacySwitched:
    """Visualize timbre FACodec embeddings with privacy/utility switched."""
    
    def __init__(self, device='cuda'):
        self.device = device
        logger.info(f"Using device: {device}")
        
    def _create_synthetic_timbre_facodec_dataset_privacy_switched(self) -> TimbreOppositeDataset:
        """Create synthetic timbre FACodec-like embeddings with privacy/utility switched."""
        logger.info("Creating synthetic timbre FACodec-like embeddings with privacy/utility switched...")
        
        # Create synthetic data that mimics timbre FACodec structure
        n_samples = 1000
        facodec_dim = 256  # Typical FACodec embedding dimension
        n_speakers = 3     # Speaker as PRIVACY (what we want to protect) - reduced for better visibility
        n_emotions = 3     # Emotion as UTILITY (what we want to preserve)
        
        # Generate synthetic timbre FACodec embeddings with some structure
        facodec_embeddings = torch.randn(n_samples, facodec_dim)
        
        # Add some structure to make visualization more interesting
        # Add speaker-specific patterns (for privacy - we want to protect this)
        for i in range(n_speakers):
            speaker_mask = torch.randint(0, n_speakers, (n_samples,)) == i
            if speaker_mask.any():
                # Add speaker-specific patterns
                facodec_embeddings[speaker_mask] += torch.randn(1, facodec_dim) * 0.2
        
        # Add emotion-specific patterns (for utility - we want to preserve this)
        for i in range(n_emotions):
            emotion_mask = torch.randint(0, n_emotions, (n_samples,)) == i
            if emotion_mask.any():
                # Add emotion-specific patterns
                facodec_embeddings[emotion_mask] += torch.randn(1, facodec_dim) * 0.3
        
        # Generate speaker labels (0, 1, 2) - PRIVACY (what we want to protect)
        speaker_labels = torch.randint(0, n_speakers, (n_samples,))
        
        # Generate emotion labels (0, 1, 2) - UTILITY (what we want to preserve)
        emotion_labels = torch.randint(0, n_emotions, (n_samples,))
        
        # Create dataset with SWITCHED labels
        dataset = TimbreOppositeDataset(
            embeddings=facodec_embeddings,
            label1=emotion_labels.float(),  # emotion as UTILITY (what we want to preserve)
            label2=speaker_labels.float()   # speaker as PRIVACY (what we want to protect)
        )
        
        logger.info(f"Created synthetic timbre FACodec dataset: {len(dataset)} samples")
        logger.info(f"FACodec embedding dimension: {facodec_dim}")
        logger.info(f"Speaker labels (privacy): {speaker_labels.shape}")
        logger.info(f"Emotion labels (utility): {emotion_labels.shape}")
        
        return dataset, speaker_labels, emotion_labels
    
    def load_timbre_facodec_embeddings_privacy_switched(self) -> tuple:
        """Load timbre FACodec embeddings with privacy/utility switched."""
        logger.info("Loading timbre FACodec embeddings with privacy/utility switched...")
        
        try:
            # Try to load real data
            dataset = load_timbre_opposite()
            if dataset is None:
                raise ValueError("Failed to load real data")
            
            # Extract embeddings and labels
            embeddings = dataset.embeddings
            emotion_labels = dataset.label1  # emotion as UTILITY
            speaker_labels = dataset.label2  # speaker as PRIVACY
            
            logger.info(f"Loaded real timbre FACodec dataset: {len(dataset)} samples")
            logger.info(f"FACodec embedding dimension: {embeddings.shape[1]}")
            logger.info(f"Speaker labels (privacy): {speaker_labels.shape}")
            logger.info(f"Emotion labels (utility): {emotion_labels.shape}")
            
            return dataset, speaker_labels, emotion_labels
            
        except Exception as e:
            logger.error(f"Failed to load timbre FACodec embeddings: {e}")
            logger.info("Creating synthetic timbre FACodec-like embeddings for testing...")
            return self._create_synthetic_timbre_facodec_dataset_privacy_switched()
    
    def train_wavshape_with_mine_privacy_switched(self, dataset, n_epochs=50):
        """Train WavShape with MINE for privacy/utility switched setup."""
        logger.info("Training WavShape with MINE for privacy/utility switched setup...")
        
        # Create data loader
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create simple encoder
        encoder = models_to_train.DenseEncoder(
            in_dim=dataset.embeddings.shape[1],
            hidden_dims=[128, 64],
            out_dim=128
        ).to(self.device)
        
        # Create MINE model for emotion (utility)
        mine_model = models_to_train.MINE_Model(
            in_dim=128 + 1,  # refined embeddings + emotion label
            hidden_dims=[128, 64]
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(list(mine_model.parameters()) + list(encoder.parameters()), lr=0.001)
        
        for epoch in range(n_epochs):
            epoch_loss = 0
            epoch_mi = 0
            
            for batch_embeddings, batch_emotion, batch_speaker in dataloader:
                batch_embeddings = batch_embeddings.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                
                # Get refined embeddings
                refined_embeddings = encoder(batch_embeddings)
                
                # Train MINE with emotion as utility (what we want to preserve)
                # Concatenate refined embeddings with emotion labels
                mine_input = torch.cat([refined_embeddings, batch_emotion], dim=1)
                mi_output = mine_model(mine_input)
                
                # Simple MI loss (negative log-likelihood)
                loss = -torch.mean(mi_output)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                epoch_mi += -loss.item()  # MI estimate
            
            if epoch % 10 == 0:
                avg_loss = epoch_loss / len(dataloader)
                avg_mi = epoch_mi / len(dataloader)
                logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("MINE training completed")
        
        # Get refined embeddings
        with torch.no_grad():
            refined_embeddings = encoder(dataset.embeddings.to(self.device))
        
        return refined_embeddings.cpu()
    
    def train_wavshape_with_renyi_mine_privacy_switched(self, dataset, n_epochs=50):
        """Train WavShape with Rényi MINE for privacy/utility switched setup."""
        logger.info("Training WavShape with Rényi MINE for privacy/utility switched setup...")
        
        # Create data loader
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create simple encoder
        encoder = models_to_train.DenseEncoder(
            in_dim=dataset.embeddings.shape[1],
            hidden_dims=[128, 64],
            out_dim=128
        ).to(self.device)
        
        # Create Rényi MINE model for emotion (utility)
        renyi_mine = R_MINE_VAR_v2(
            x_dim=128,  # refined embedding dimension
            y_dim=1,    # emotion label dimension
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(list(renyi_mine.parameters()) + list(encoder.parameters()), lr=0.001)
        
        for epoch in range(n_epochs):
            epoch_loss = 0
            epoch_mi = 0
            
            for batch_embeddings, batch_emotion, batch_speaker in dataloader:
                batch_embeddings = batch_embeddings.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                
                # Get refined embeddings
                refined_embeddings = encoder(batch_embeddings)
                
                # Train Rényi MINE with emotion as utility (what we want to preserve)
                mi_estimate, loss = renyi_mine.mi_est(refined_embeddings, batch_emotion, lambda_VR=0.1)
                
                if isinstance(loss, torch.Tensor):
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                else:
                    epoch_loss += loss
                
                if isinstance(mi_estimate, torch.Tensor):
                    epoch_mi += mi_estimate.item()
                else:
                    epoch_mi += mi_estimate
            
            if epoch % 10 == 0:
                avg_loss = epoch_loss / len(dataloader)
                avg_mi = epoch_mi / len(dataloader)
                logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("Rényi MINE training completed")
        
        # Get refined embeddings
        with torch.no_grad():
            refined_embeddings = encoder(dataset.embeddings.to(self.device))
        
        return refined_embeddings.cpu()
    
    def create_visualization(self, original_embeddings, mine_embeddings, renyi_embeddings, 
                           speaker_labels, emotion_labels, method='tsne'):
        """Create visualization of embeddings."""
        logger.info(f"Creating {method.upper()} visualization...")
        
        # Reduce dimensions
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        else:  # umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        
        logger.info(f"Reducing dimensions using {method.upper()}...")
        original_2d = reducer.fit_transform(original_embeddings.numpy())
        mine_2d = reducer.fit_transform(mine_embeddings.numpy())
        renyi_2d = reducer.fit_transform(renyi_embeddings.numpy())
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Timbre FACodec Embeddings Visualization - Privacy Switched ({method.upper()})', fontsize=16, fontweight='bold')
        
        # Define colors for speakers and emotions
        speaker_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
        emotion_colors = ['#d62728', '#9467bd', '#8c564b']  # Red, Purple, Brown
        
        # Plot 1: Original embeddings colored by emotion (UTILITY - what we want to preserve)
        ax1 = axes[0, 0]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax1.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax1.set_title('Original FACodec Embeddings\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax1.set_xlabel(f'{method.upper()} 1')
        ax1.set_ylabel(f'{method.upper()} 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Original embeddings colored by speaker (PRIVACY - what we want to protect)
        ax2 = axes[0, 1]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax2.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax2.set_title('Original FACodec Embeddings\n(Colored by Speaker - PRIVACY)', fontweight='bold')
        ax2.set_xlabel(f'{method.upper()} 1')
        ax2.set_ylabel(f'{method.upper()} 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Original embeddings colored by both (emotion + speaker)
        ax3 = axes[0, 2]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            for j, speaker in enumerate(np.unique(speaker_labels)):
                mask = (emotion_labels == emotion) & (speaker_labels == speaker)
                if mask.any():
                    # Create a mixed color by blending emotion and speaker colors
                    import matplotlib.colors as mcolors
                    emotion_rgb = mcolors.to_rgb(emotion_colors[i])
                    speaker_rgb = mcolors.to_rgb(speaker_colors[j])
                    mixed_color = tuple(emotion_rgb[k] * 0.7 + speaker_rgb[k] * 0.3 for k in range(3))
                    ax3.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                               c=[mixed_color], alpha=0.7, s=30)
        ax3.set_title('Original FACodec Embeddings\n(Colored by Emotion + Speaker)', fontweight='bold')
        ax3.set_xlabel(f'{method.upper()} 1')
        ax3.set_ylabel(f'{method.upper()} 2')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: MINE refined embeddings colored by emotion (UTILITY - what we want to preserve)
        ax4 = axes[1, 0]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax4.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax4.set_title('MINE Refined Embeddings\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax4.set_xlabel(f'{method.upper()} 1')
        ax4.set_ylabel(f'{method.upper()} 2')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Rényi refined embeddings colored by emotion (UTILITY - what we want to preserve)
        ax5 = axes[1, 1]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax5.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax5.set_title('Rényi MINE Refined Embeddings\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax5.set_xlabel(f'{method.upper()} 1')
        ax5.set_ylabel(f'{method.upper()} 2')
        ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Comparison of MINE vs Rényi (emotion clustering)
        ax6 = axes[1, 2]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax6.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'MINE E{int(emotion)+1}', alpha=0.6, s=25, marker='o')
            ax6.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Rényi E{int(emotion)+1}', alpha=0.6, s=25, marker='^')
        ax6.set_title('MINE vs Rényi MINE Comparison\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax6.set_xlabel(f'{method.upper()} 1')
        ax6.set_ylabel(f'{method.upper()} 2')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save visualization
        filename = f'timbre_embeddings_privacy_switched_visualization_{method}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {filename}")
        
        plt.show()
    
    def run_visualization(self):
        """Run the complete visualization pipeline."""
        logger.info("Starting timbre FACodec embeddings visualization with privacy/utility switched...")
        
        # Load data
        dataset, speaker_labels, emotion_labels = self.load_timbre_facodec_embeddings_privacy_switched()
        
        # Get original embeddings
        original_embeddings = dataset.embeddings
        logger.info(f"Original embeddings shape: {original_embeddings.shape}")
        logger.info(f"Speaker labels: {np.unique(speaker_labels.numpy())}")
        logger.info(f"Emotion labels: {np.unique(emotion_labels.numpy())}")
        
        # Train WavShape with MINE
        logger.info("\n" + "="*50)
        logger.info("Training WavShape with MINE...")
        logger.info("="*50)
        mine_embeddings = self.train_wavshape_with_mine_privacy_switched(dataset)
        logger.info(f"MINE refined embeddings shape: {mine_embeddings.shape}")
        
        # Train WavShape with Rényi MINE
        logger.info("\n" + "="*50)
        logger.info("Training WavShape with Rényi MINE...")
        logger.info("="*50)
        renyi_embeddings = self.train_wavshape_with_renyi_mine_privacy_switched(dataset)
        logger.info(f"Rényi refined embeddings shape: {renyi_embeddings.shape}")
        
        # Create visualizations
        logger.info("\n" + "="*50)
        logger.info("Creating t-SNE visualization...")
        logger.info("="*50)
        self.create_visualization(
            original_embeddings, mine_embeddings, renyi_embeddings,
            speaker_labels, emotion_labels, method='tsne'
        )
        
        logger.info("\n" + "="*50)
        logger.info("Creating UMAP visualization...")
        logger.info("="*50)
        self.create_visualization(
            original_embeddings, mine_embeddings, renyi_embeddings,
            speaker_labels, emotion_labels, method='umap'
        )
        
        logger.info("Visualization completed successfully!")

def main():
    """Main function."""
    visualizer = TimbreEmbeddingsVisualizerPrivacySwitched()
    visualizer.run_visualization()

if __name__ == "__main__":
    main()
