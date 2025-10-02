#!/usr/bin/env python3
"""
FACodec Timbre Embeddings Visualization - Speaker Utility
- Work with real FACodec timbre embeddings from extracted_embeddings directory
- Speaker as UTILITY (what we want to preserve)
- Emotion as PRIVACY (what we want to protect)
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

class FACodecTimbreEmbeddingsSpeakerUtilityVisualizer:
    """Visualize FACodec timbre embeddings with emotion privacy and speaker utility."""
    
    def __init__(self, device='cuda'):
        self.device = device
        logger.info(f"Using device: {device}")
        
    def load_facodec_timbre_embeddings(self) -> tuple:
        """Load real FACodec timbre embeddings."""
        logger.info("Loading real FACodec timbre embeddings...")
        
        try:
            # Load real FACodec timbre embeddings
            timbre_embeddings = np.load('extracted_embeddings/facodec_embeddings.npy')
            emotion_labels = np.load('extracted_embeddings/emotion_labels.npy')
            speaker_labels = np.load('extracted_embeddings/speaker_labels.npy')
            
            # Convert to torch tensors
            timbre_embeddings = torch.from_numpy(timbre_embeddings).float()
            emotion_labels = torch.from_numpy(emotion_labels).long()
            speaker_labels = torch.from_numpy(speaker_labels).long()
            
            logger.info(f"Loaded real FACodec timbre embeddings: {len(timbre_embeddings)} samples")
            logger.info(f"Timbre embeddings shape: {timbre_embeddings.shape}")
            logger.info(f"Speaker labels (utility): {speaker_labels.shape}")
            logger.info(f"Emotion labels (privacy): {emotion_labels.shape}")
            logger.info(f"Speaker labels: {torch.unique(speaker_labels).numpy()}")
            logger.info(f"Emotion labels: {torch.unique(emotion_labels).numpy()}")
            
            return timbre_embeddings, speaker_labels, emotion_labels
            
        except Exception as e:
            logger.error(f"Failed to load FACodec timbre embeddings: {e}")
            raise e
    
    def train_timbre_refinement_with_mine(self, timbre_embeddings, speaker_labels, emotion_labels, n_epochs=50):
        """Train timbre refinement with MINE to remove emotion info and enhance speaker."""
        logger.info("Training timbre refinement with MINE...")
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            timbre_embeddings, speaker_labels, emotion_labels
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create timbre refiner (encoder that removes emotion info, enhances speaker)
        timbre_refiner = models_to_train.DenseEncoder(
            in_dim=timbre_embeddings.shape[1],
            hidden_dims=[512, 256],
            out_dim=128
        ).to(self.device)
        
        # Create MINE model for speaker (utility - what we want to preserve)
        speaker_mine = models_to_train.MINE_Model(
            in_dim=128 + 1,  # refined timbre + speaker label
            hidden_dims=[128, 64]
        ).to(self.device)
        
        # Create MINE model for emotion (privacy - what we want to remove)
        emotion_mine = models_to_train.MINE_Model(
            in_dim=128 + 1,  # refined timbre + emotion label
            hidden_dims=[128, 64]
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(
            list(timbre_refiner.parameters()) + 
            list(speaker_mine.parameters()) + 
            list(emotion_mine.parameters()), 
            lr=0.001
        )
        
        for epoch in range(n_epochs):
            epoch_speaker_mi = 0
            epoch_emotion_mi = 0
            epoch_loss = 0
            
            for batch_timbre, batch_speaker, batch_emotion in dataloader:
                batch_timbre = batch_timbre.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                
                # Get refined timbre embeddings
                refined_timbre = timbre_refiner(batch_timbre)
                
                # Train speaker MINE (utility - maximize MI with speaker)
                speaker_input = torch.cat([refined_timbre, batch_speaker], dim=1)
                speaker_mi_output = speaker_mine(speaker_input)
                speaker_mi_loss = -torch.mean(speaker_mi_output)  # Maximize MI
                
                # Train emotion MINE (privacy - minimize MI with emotion)
                emotion_input = torch.cat([refined_timbre, batch_emotion], dim=1)
                emotion_mi_output = emotion_mine(emotion_input)
                emotion_mi_loss = torch.mean(emotion_mi_output)  # Minimize MI
                
                # Combined loss: maximize speaker MI, minimize emotion MI
                total_loss = speaker_mi_loss + emotion_mi_loss
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                epoch_speaker_mi += -speaker_mi_loss.item()
                epoch_emotion_mi += emotion_mi_loss.item()
                epoch_loss += total_loss.item()
            
            if epoch % 10 == 0:
                avg_speaker_mi = epoch_speaker_mi / len(dataloader)
                avg_emotion_mi = epoch_emotion_mi / len(dataloader)
                avg_loss = epoch_loss / len(dataloader)
                logger.info(f"Epoch {epoch}: Speaker MI = {avg_speaker_mi:.6f}, Emotion MI = {avg_emotion_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("MINE timbre refinement completed")
        
        # Get refined timbre embeddings
        with torch.no_grad():
            refined_timbre = timbre_refiner(timbre_embeddings.to(self.device))
        
        return refined_timbre.cpu()
    
    def train_timbre_refinement_with_renyi_mine(self, timbre_embeddings, speaker_labels, emotion_labels, n_epochs=50):
        """Train timbre refinement with Rényi MINE v3 to remove emotion info and enhance speaker."""
        logger.info("Training timbre refinement with Rényi MINE v3...")
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            timbre_embeddings, speaker_labels, emotion_labels
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create timbre refiner
        timbre_refiner = models_to_train.DenseEncoder(
            in_dim=timbre_embeddings.shape[1],
            hidden_dims=[512, 256],
            out_dim=128
        ).to(self.device)
        
        # Create Rényi MINE models (v3)
        speaker_renyi_mine = R_MINE_VAR_v3(
            x_dim=128,  # refined timbre dimension
            y_dim=1,    # speaker label dimension
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        emotion_renyi_mine = R_MINE_VAR_v3(
            x_dim=128,  # refined timbre dimension
            y_dim=1,    # emotion label dimension
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(
            list(timbre_refiner.parameters()) + 
            list(speaker_renyi_mine.parameters()) + 
            list(emotion_renyi_mine.parameters()), 
            lr=0.001
        )
        
        for epoch in range(n_epochs):
            epoch_speaker_mi = 0
            epoch_emotion_mi = 0
            epoch_loss = 0
            
            for batch_timbre, batch_speaker, batch_emotion in dataloader:
                batch_timbre = batch_timbre.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                
                # Get refined timbre embeddings
                refined_timbre = timbre_refiner(batch_timbre)
                
                # Train speaker Rényi MINE (utility - maximize MI with speaker)
                speaker_mi_est, speaker_loss = speaker_renyi_mine.mi_est(
                    refined_timbre, batch_speaker, lambda_VR=0.1
                )
                
                # Train emotion Rényi MINE (privacy - minimize MI with emotion)
                emotion_mi_est, emotion_loss = emotion_renyi_mine.mi_est(
                    refined_timbre, batch_emotion, lambda_VR=0.1
                )
                
                # Combined loss: maximize speaker MI, minimize emotion MI
                if isinstance(speaker_loss, torch.Tensor) and isinstance(emotion_loss, torch.Tensor):
                    total_loss = -speaker_loss + emotion_loss  # Maximize speaker, minimize emotion
                else:
                    total_loss = -speaker_loss + emotion_loss
                
                optimizer.zero_grad()
                if isinstance(total_loss, torch.Tensor):
                    total_loss.backward()
                    optimizer.step()
                
                # Track metrics
                if isinstance(speaker_mi_est, torch.Tensor):
                    epoch_speaker_mi += speaker_mi_est.item()
                else:
                    epoch_speaker_mi += speaker_mi_est
                
                if isinstance(emotion_mi_est, torch.Tensor):
                    epoch_emotion_mi += emotion_mi_est.item()
                else:
                    epoch_emotion_mi += emotion_mi_est
                
                if isinstance(total_loss, torch.Tensor):
                    epoch_loss += total_loss.item()
                else:
                    epoch_loss += total_loss
            
            if epoch % 10 == 0:
                avg_speaker_mi = epoch_speaker_mi / len(dataloader)
                avg_emotion_mi = epoch_emotion_mi / len(dataloader)
                avg_loss = epoch_loss / len(dataloader)
                logger.info(f"Epoch {epoch}: Speaker MI = {avg_speaker_mi:.6f}, Emotion MI = {avg_emotion_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("Rényi MINE v3 timbre refinement completed")
        
        # Get refined timbre embeddings
        with torch.no_grad():
            refined_timbre = timbre_refiner(timbre_embeddings.to(self.device))
        
        return refined_timbre.cpu()
    
    def create_visualization(self, original_timbre, mine_refined_timbre, renyi_refined_timbre, 
                           speaker_labels, emotion_labels, method='tsne'):
        """Create visualization of timbre embeddings."""
        logger.info(f"Creating {method.upper()} visualization...")
        
        # Reduce dimensions
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        else:  # umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        
        logger.info(f"Reducing dimensions using {method.upper()}...")
        original_2d = reducer.fit_transform(original_timbre.numpy())
        mine_2d = reducer.fit_transform(mine_refined_timbre.numpy())
        renyi_2d = reducer.fit_transform(renyi_refined_timbre.numpy())
        
        # Create figure with subplots (3 rows, 3 columns for more plots)
        fig, axes = plt.subplots(3, 3, figsize=(20, 18))
        fig.suptitle(f'FACodec Timbre Embeddings Visualization - Speaker Utility ({method.upper()})', fontsize=16, fontweight='bold')
        
        # Define colors
        speaker_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
        emotion_colors = ['#d62728', '#9467bd', '#8c564b']  # Red, Purple, Brown
        
        # Plot 1: Original timbre colored by speaker (UTILITY - what we want to preserve)
        ax1 = axes[0, 0]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax1.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax1.set_title('Original Timbre Embeddings\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax1.set_xlabel(f'{method.upper()} 1')
        ax1.set_ylabel(f'{method.upper()} 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Original timbre colored by emotion (PRIVACY - what we want to protect)
        ax2 = axes[0, 1]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax2.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax2.set_title('Original Timbre Embeddings\n(Colored by Emotion - PRIVACY)', fontweight='bold')
        ax2.set_xlabel(f'{method.upper()} 1')
        ax2.set_ylabel(f'{method.upper()} 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Original timbre colored by both
        ax3 = axes[0, 2]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            for j, emotion in enumerate(np.unique(emotion_labels)):
                mask = (speaker_labels == speaker) & (emotion_labels == emotion)
                if mask.any():
                    import matplotlib.colors as mcolors
                    speaker_rgb = mcolors.to_rgb(speaker_colors[i])
                    emotion_rgb = mcolors.to_rgb(emotion_colors[j])
                    mixed_color = tuple(speaker_rgb[k] * 0.7 + emotion_rgb[k] * 0.3 for k in range(3))
                    ax3.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                               c=[mixed_color], alpha=0.7, s=30)
        ax3.set_title('Original Timbre Embeddings\n(Colored by Speaker + Emotion)', fontweight='bold')
        ax3.set_xlabel(f'{method.upper()} 1')
        ax3.set_ylabel(f'{method.upper()} 2')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: MINE refined timbre colored by speaker (UTILITY)
        ax4 = axes[1, 0]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax4.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax4.set_title('MINE Refined Timbre\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax4.set_xlabel(f'{method.upper()} 1')
        ax4.set_ylabel(f'{method.upper()} 2')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: MINE refined timbre colored by emotion (PRIVACY)
        ax5 = axes[1, 1]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax5.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax5.set_title('MINE Refined Timbre\n(Colored by Emotion - PRIVACY)', fontweight='bold')
        ax5.set_xlabel(f'{method.upper()} 1')
        ax5.set_ylabel(f'{method.upper()} 2')
        ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Rényi refined timbre colored by speaker (UTILITY)
        ax6 = axes[1, 2]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax6.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax6.set_title('Rényi MINE v3 Refined Timbre\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax6.set_xlabel(f'{method.upper()} 1')
        ax6.set_ylabel(f'{method.upper()} 2')
        ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax6.grid(True, alpha=0.3)
        
        # Plot 7: Rényi refined timbre colored by emotion (PRIVACY)
        ax7 = axes[2, 0]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax7.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax7.set_title('Rényi MINE v3 Refined Timbre\n(Colored by Emotion - PRIVACY)', fontweight='bold')
        ax7.set_xlabel(f'{method.upper()} 1')
        ax7.set_ylabel(f'{method.upper()} 2')
        ax7.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax7.grid(True, alpha=0.3)
        
        # Plot 8: Comparison of MINE vs Rényi (speaker clustering)
        ax8 = axes[2, 1]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax8.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'MINE S{int(speaker)+1}', alpha=0.6, s=25, marker='o')
            ax8.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Rényi v3 S{int(speaker)+1}', alpha=0.6, s=25, marker='^')
        ax8.set_title('MINE vs Rényi MINE v3 Comparison\n(Colored by Speaker - UTILITY)', fontweight='bold')
        ax8.set_xlabel(f'{method.upper()} 1')
        ax8.set_ylabel(f'{method.upper()} 2')
        ax8.grid(True, alpha=0.3)
        
        # Plot 9: Comparison of MINE vs Rényi (emotion clustering)
        ax9 = axes[2, 2]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax9.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'MINE E{int(emotion)+1}', alpha=0.6, s=25, marker='o')
            ax9.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Rényi v3 E{int(emotion)+1}', alpha=0.6, s=25, marker='^')
        ax9.set_title('MINE vs Rényi MINE v3 Comparison\n(Colored by Emotion - PRIVACY)', fontweight='bold')
        ax9.set_xlabel(f'{method.upper()} 1')
        ax9.set_ylabel(f'{method.upper()} 2')
        ax9.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save visualization
        filename = f'facodec_timbre_embeddings_speaker_utility_visualization_{method}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {filename}")
        
        plt.show()
    
    def run_visualization(self):
        """Run the complete visualization pipeline."""
        logger.info("Starting FACodec timbre embeddings visualization - Speaker Utility...")
        
        # Load real FACodec timbre embeddings
        timbre_embeddings, speaker_labels, emotion_labels = self.load_facodec_timbre_embeddings()
        
        logger.info(f"Timbre embeddings shape: {timbre_embeddings.shape}")
        logger.info(f"Speaker labels: {np.unique(speaker_labels.numpy())}")
        logger.info(f"Emotion labels: {np.unique(emotion_labels.numpy())}")
        
        # Train timbre refinement with MINE
        logger.info("\n" + "="*50)
        logger.info("Training timbre refinement with MINE...")
        logger.info("="*50)
        mine_refined_timbre = self.train_timbre_refinement_with_mine(
            timbre_embeddings, speaker_labels, emotion_labels
        )
        logger.info(f"MINE refined timbre shape: {mine_refined_timbre.shape}")
        
        # Train timbre refinement with Rényi MINE v3
        logger.info("\n" + "="*50)
        logger.info("Training timbre refinement with Rényi MINE v3...")
        logger.info("="*50)
        renyi_refined_timbre = self.train_timbre_refinement_with_renyi_mine(
            timbre_embeddings, speaker_labels, emotion_labels
        )
        logger.info(f"Rényi refined timbre shape: {renyi_refined_timbre.shape}")
        
        # Create visualizations
        logger.info("\n" + "="*50)
        logger.info("Creating t-SNE visualization...")
        logger.info("="*50)
        self.create_visualization(
            timbre_embeddings, mine_refined_timbre, renyi_refined_timbre,
            speaker_labels, emotion_labels, method='tsne'
        )
        
        logger.info("\n" + "="*50)
        logger.info("Creating UMAP visualization...")
        logger.info("="*50)
        self.create_visualization(
            timbre_embeddings, mine_refined_timbre, renyi_refined_timbre,
            speaker_labels, emotion_labels, method='umap'
        )
        
        logger.info("Visualization completed successfully!")

def main():
    """Main function."""
    visualizer = FACodecTimbreEmbeddingsSpeakerUtilityVisualizer()
    visualizer.run_visualization()

if __name__ == "__main__":
    main()
