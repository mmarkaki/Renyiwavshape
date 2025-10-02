#!/usr/bin/env python3
"""
FACodec Prosody Embeddings Visualization
- Work with FACodec's disentangled embeddings (timbre, content, prosody)
- For prosody embeddings: remove speaker information (privacy) and enhance emotion (utility)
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

class FACodecProsodyEmbeddingsVisualizer:
    """Visualize FACodec prosody embeddings with speaker privacy and emotion utility."""
    
    def __init__(self, device='cuda'):
        self.device = device
        logger.info(f"Using device: {device}")
        
    def _create_synthetic_facodec_disentangled_dataset(self) -> tuple:
        """Create synthetic FACodec disentangled embeddings for testing."""
        logger.info("Creating synthetic FACodec disentangled embeddings...")
        
        # Create synthetic data that mimics FACodec's disentangled structure
        n_samples = 1000
        timbre_dim = 256    # Timbre embeddings (speaker characteristics - PRIVACY)
        content_dim = 256   # Content embeddings (linguistic content - UTILITY)
        prosody_dim = 256   # Prosody embeddings (emotional patterns - UTILITY)
        n_speakers = 3      # Speaker as PRIVACY (what we want to protect)
        n_emotions = 3      # Emotion as UTILITY (what we want to preserve)
        
        # Generate synthetic FACodec disentangled embeddings
        timbre_embeddings = torch.randn(n_samples, timbre_dim)  # Speaker characteristics
        content_embeddings = torch.randn(n_samples, content_dim)  # Linguistic content
        prosody_embeddings = torch.randn(n_samples, prosody_dim)  # Emotional patterns
        
        # Add structure to make visualization more interesting
        # Add speaker-specific patterns to timbre (for privacy - we want to protect this)
        for i in range(n_speakers):
            speaker_mask = torch.randint(0, n_speakers, (n_samples,)) == i
            if speaker_mask.any():
                timbre_embeddings[speaker_mask] += torch.randn(1, timbre_dim) * 0.3
                # Also add some speaker influence to prosody (what we want to remove)
                prosody_embeddings[speaker_mask] += torch.randn(1, prosody_dim) * 0.2
        
        # Add emotion-specific patterns to prosody (for utility - we want to preserve this)
        for i in range(n_emotions):
            emotion_mask = torch.randint(0, n_emotions, (n_samples,)) == i
            if emotion_mask.any():
                prosody_embeddings[emotion_mask] += torch.randn(1, prosody_dim) * 0.4
        
        # Generate labels
        speaker_labels = torch.randint(0, n_speakers, (n_samples,))  # PRIVACY
        emotion_labels = torch.randint(0, n_emotions, (n_samples,))  # UTILITY
        
        logger.info(f"Created synthetic FACodec disentangled dataset: {n_samples} samples")
        logger.info(f"Timbre embeddings (speaker - PRIVACY): {timbre_embeddings.shape}")
        logger.info(f"Content embeddings (linguistic - UTILITY): {content_embeddings.shape}")
        logger.info(f"Prosody embeddings (emotional - UTILITY): {prosody_embeddings.shape}")
        logger.info(f"Speaker labels (privacy): {speaker_labels.shape}")
        logger.info(f"Emotion labels (utility): {emotion_labels.shape}")
        
        return timbre_embeddings, content_embeddings, prosody_embeddings, speaker_labels, emotion_labels
    
    def load_facodec_disentangled_embeddings(self) -> tuple:
        """Load FACodec disentangled embeddings."""
        logger.info("Loading FACodec disentangled embeddings...")
        
        try:
            # Load real FACodec prosody embeddings
            prosody_embeddings = np.load('extracted_prosody_embeddings/facodec_prosody_embeddings.npy')
            emotion_labels = np.load('extracted_prosody_embeddings/emotion_labels.npy')
            speaker_labels = np.load('extracted_prosody_embeddings/speaker_labels.npy')
            
            # Convert to torch tensors
            prosody_embeddings = torch.from_numpy(prosody_embeddings).float()
            emotion_labels = torch.from_numpy(emotion_labels).long()
            speaker_labels = torch.from_numpy(speaker_labels).long()
            
            # For FACodec, we only have prosody embeddings, so we'll create synthetic timbre and content
            # In a real scenario, you would load these from separate files
            n_samples = prosody_embeddings.shape[0]
            timbre_dim = 256
            content_dim = 256
            
            # Create synthetic timbre embeddings (speaker characteristics - PRIVACY)
            timbre_embeddings = torch.randn(n_samples, timbre_dim)
            
            # Add speaker-specific patterns to timbre
            for speaker in torch.unique(speaker_labels):
                speaker_mask = speaker_labels == speaker
                if speaker_mask.any():
                    timbre_embeddings[speaker_mask] += torch.randn(1, timbre_dim) * 0.3
            
            # Create synthetic content embeddings (linguistic content - UTILITY)
            content_embeddings = torch.randn(n_samples, content_dim)
            
            logger.info(f"Loaded real FACodec prosody embeddings: {n_samples} samples")
            logger.info(f"Prosody embeddings shape: {prosody_embeddings.shape}")
            logger.info(f"Timbre embeddings shape: {timbre_embeddings.shape}")
            logger.info(f"Content embeddings shape: {content_embeddings.shape}")
            logger.info(f"Speaker labels: {torch.unique(speaker_labels).numpy()}")
            logger.info(f"Emotion labels: {torch.unique(emotion_labels).numpy()}")
            
            return timbre_embeddings, content_embeddings, prosody_embeddings, speaker_labels, emotion_labels
            
        except Exception as e:
            logger.error(f"Failed to load FACodec embeddings: {e}")
            logger.info("Creating synthetic FACodec disentangled embeddings for testing...")
            return self._create_synthetic_facodec_disentangled_dataset()
    
    def train_prosody_refinement_with_mine(self, prosody_embeddings, timbre_embeddings, 
                                         speaker_labels, emotion_labels, n_epochs=50):
        """Train prosody refinement with MINE to remove speaker info and enhance emotion."""
        logger.info("Training prosody refinement with MINE...")
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            prosody_embeddings, timbre_embeddings, speaker_labels, emotion_labels
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create prosody refiner (encoder that removes speaker info, enhances emotion)
        prosody_refiner = models_to_train.DenseEncoder(
            in_dim=prosody_embeddings.shape[1],
            hidden_dims=[256, 128],
            out_dim=128
        ).to(self.device)
        
        # Create MINE model for emotion (utility - what we want to preserve)
        emotion_mine = models_to_train.MINE_Model(
            in_dim=128 + 1,  # refined prosody + emotion label
            hidden_dims=[128, 64]
        ).to(self.device)
        
        # Create MINE model for speaker (privacy - what we want to remove)
        speaker_mine = models_to_train.MINE_Model(
            in_dim=128 + 1,  # refined prosody + speaker label
            hidden_dims=[128, 64]
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(
            list(prosody_refiner.parameters()) + 
            list(emotion_mine.parameters()) + 
            list(speaker_mine.parameters()), 
            lr=0.001
        )
        
        for epoch in range(n_epochs):
            epoch_emotion_mi = 0
            epoch_speaker_mi = 0
            epoch_loss = 0
            
            for batch_prosody, batch_timbre, batch_speaker, batch_emotion in dataloader:
                batch_prosody = batch_prosody.to(self.device)
                batch_timbre = batch_timbre.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                
                # Get refined prosody embeddings
                refined_prosody = prosody_refiner(batch_prosody)
                
                # Train emotion MINE (utility - maximize MI with emotion)
                emotion_input = torch.cat([refined_prosody, batch_emotion], dim=1)
                emotion_mi_output = emotion_mine(emotion_input)
                emotion_mi_loss = -torch.mean(emotion_mi_output)  # Maximize MI
                
                # Train speaker MINE (privacy - minimize MI with speaker)
                speaker_input = torch.cat([refined_prosody, batch_speaker], dim=1)
                speaker_mi_output = speaker_mine(speaker_input)
                speaker_mi_loss = torch.mean(speaker_mi_output)  # Minimize MI
                
                # Combined loss: maximize emotion MI, minimize speaker MI
                total_loss = emotion_mi_loss + speaker_mi_loss
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                epoch_emotion_mi += -emotion_mi_loss.item()
                epoch_speaker_mi += speaker_mi_loss.item()
                epoch_loss += total_loss.item()
            
            if epoch % 10 == 0:
                avg_emotion_mi = epoch_emotion_mi / len(dataloader)
                avg_speaker_mi = epoch_speaker_mi / len(dataloader)
                avg_loss = epoch_loss / len(dataloader)
                logger.info(f"Epoch {epoch}: Emotion MI = {avg_emotion_mi:.6f}, Speaker MI = {avg_speaker_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("MINE prosody refinement completed")
        
        # Get refined prosody embeddings
        with torch.no_grad():
            refined_prosody = prosody_refiner(prosody_embeddings.to(self.device))
        
        return refined_prosody.cpu()
    
    def train_prosody_refinement_with_renyi_mine(self, prosody_embeddings, timbre_embeddings, 
                                               speaker_labels, emotion_labels, n_epochs=50):
        """Train prosody refinement with Rényi MINE v3 to remove speaker info and enhance emotion."""
        logger.info("Training prosody refinement with Rényi MINE v3...")
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            prosody_embeddings, timbre_embeddings, speaker_labels, emotion_labels
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Create prosody refiner
        prosody_refiner = models_to_train.DenseEncoder(
            in_dim=prosody_embeddings.shape[1],
            hidden_dims=[256, 128],
            out_dim=128
        ).to(self.device)
        
        # Create Rényi MINE models (v3)
        emotion_renyi_mine = R_MINE_VAR_v3(
            x_dim=128,  # refined prosody dimension
            y_dim=1,    # emotion label dimension
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        speaker_renyi_mine = R_MINE_VAR_v3(
            x_dim=128,  # refined prosody dimension
            y_dim=1,    # speaker label dimension
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        # Training loop
        optimizer = torch.optim.Adam(
            list(prosody_refiner.parameters()) + 
            list(emotion_renyi_mine.parameters()) + 
            list(speaker_renyi_mine.parameters()), 
            lr=0.001
        )
        
        for epoch in range(n_epochs):
            epoch_emotion_mi = 0
            epoch_speaker_mi = 0
            epoch_loss = 0
            
            for batch_prosody, batch_timbre, batch_speaker, batch_emotion in dataloader:
                batch_prosody = batch_prosody.to(self.device)
                batch_timbre = batch_timbre.to(self.device)
                batch_speaker = batch_speaker.to(self.device)
                batch_emotion = batch_emotion.to(self.device)
                
                # Ensure labels have 2 dimensions
                if batch_speaker.dim() == 1:
                    batch_speaker = batch_speaker.unsqueeze(-1)
                if batch_emotion.dim() == 1:
                    batch_emotion = batch_emotion.unsqueeze(-1)
                
                # Get refined prosody embeddings
                refined_prosody = prosody_refiner(batch_prosody)
                
                # Train emotion Rényi MINE (utility - maximize MI with emotion)
                emotion_mi_est, emotion_loss = emotion_renyi_mine.mi_est(
                    refined_prosody, batch_emotion, lambda_VR=0.1
                )
                
                # Train speaker Rényi MINE (privacy - minimize MI with speaker)
                speaker_mi_est, speaker_loss = speaker_renyi_mine.mi_est(
                    refined_prosody, batch_speaker, lambda_VR=0.1
                )
                
                # Combined loss: maximize emotion MI, minimize speaker MI
                if isinstance(emotion_loss, torch.Tensor) and isinstance(speaker_loss, torch.Tensor):
                    total_loss = -emotion_loss + speaker_loss  # Maximize emotion, minimize speaker
                else:
                    total_loss = -emotion_loss + speaker_loss
                
                optimizer.zero_grad()
                if isinstance(total_loss, torch.Tensor):
                    total_loss.backward()
                    optimizer.step()
                
                # Track metrics
                if isinstance(emotion_mi_est, torch.Tensor):
                    epoch_emotion_mi += emotion_mi_est.item()
                else:
                    epoch_emotion_mi += emotion_mi_est
                
                if isinstance(speaker_mi_est, torch.Tensor):
                    epoch_speaker_mi += speaker_mi_est.item()
                else:
                    epoch_speaker_mi += speaker_mi_est
                
                if isinstance(total_loss, torch.Tensor):
                    epoch_loss += total_loss.item()
                else:
                    epoch_loss += total_loss
            
            if epoch % 10 == 0:
                avg_emotion_mi = epoch_emotion_mi / len(dataloader)
                avg_speaker_mi = epoch_speaker_mi / len(dataloader)
                avg_loss = epoch_loss / len(dataloader)
                logger.info(f"Epoch {epoch}: Emotion MI = {avg_emotion_mi:.6f}, Speaker MI = {avg_speaker_mi:.6f}, Loss = {avg_loss:.6f}")
        
        logger.info("Rényi MINE v3 prosody refinement completed")
        
        # Get refined prosody embeddings
        with torch.no_grad():
            refined_prosody = prosody_refiner(prosody_embeddings.to(self.device))
        
        return refined_prosody.cpu()
    
    def create_visualization(self, original_prosody, mine_refined_prosody, renyi_refined_prosody, 
                           speaker_labels, emotion_labels, method='tsne'):
        """Create visualization of prosody embeddings."""
        logger.info(f"Creating {method.upper()} visualization...")
        
        # Reduce dimensions
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        else:  # umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        
        logger.info(f"Reducing dimensions using {method.upper()}...")
        original_2d = reducer.fit_transform(original_prosody.numpy())
        mine_2d = reducer.fit_transform(mine_refined_prosody.numpy())
        renyi_2d = reducer.fit_transform(renyi_refined_prosody.numpy())
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'FACodec Prosody Embeddings Visualization ({method.upper()})', fontsize=16, fontweight='bold')
        
        # Define colors
        speaker_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
        emotion_colors = ['#d62728', '#9467bd', '#8c564b']  # Red, Purple, Brown
        
        # Plot 1: Original prosody colored by emotion (UTILITY - what we want to preserve)
        ax1 = axes[0, 0]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax1.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax1.set_title('Original Prosody Embeddings\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax1.set_xlabel(f'{method.upper()} 1')
        ax1.set_ylabel(f'{method.upper()} 2')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Original prosody colored by speaker (PRIVACY - what we want to protect)
        ax2 = axes[0, 1]
        for i, speaker in enumerate(np.unique(speaker_labels)):
            mask = speaker_labels == speaker
            ax2.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                       c=[speaker_colors[i]], label=f'Speaker {int(speaker)+1}', alpha=0.7, s=30)
        ax2.set_title('Original Prosody Embeddings\n(Colored by Speaker - PRIVACY)', fontweight='bold')
        ax2.set_xlabel(f'{method.upper()} 1')
        ax2.set_ylabel(f'{method.upper()} 2')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Original prosody colored by both
        ax3 = axes[0, 2]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            for j, speaker in enumerate(np.unique(speaker_labels)):
                mask = (emotion_labels == emotion) & (speaker_labels == speaker)
                if mask.any():
                    import matplotlib.colors as mcolors
                    emotion_rgb = mcolors.to_rgb(emotion_colors[i])
                    speaker_rgb = mcolors.to_rgb(speaker_colors[j])
                    mixed_color = tuple(emotion_rgb[k] * 0.7 + speaker_rgb[k] * 0.3 for k in range(3))
                    ax3.scatter(original_2d[mask, 0], original_2d[mask, 1], 
                               c=[mixed_color], alpha=0.7, s=30)
        ax3.set_title('Original Prosody Embeddings\n(Colored by Emotion + Speaker)', fontweight='bold')
        ax3.set_xlabel(f'{method.upper()} 1')
        ax3.set_ylabel(f'{method.upper()} 2')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: MINE refined prosody colored by emotion (UTILITY)
        ax4 = axes[1, 0]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax4.scatter(mine_2d[mask, 0], mine_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax4.set_title('MINE Refined Prosody\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax4.set_xlabel(f'{method.upper()} 1')
        ax4.set_ylabel(f'{method.upper()} 2')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Rényi refined prosody colored by emotion (UTILITY)
        ax5 = axes[1, 1]
        for i, emotion in enumerate(np.unique(emotion_labels)):
            mask = emotion_labels == emotion
            ax5.scatter(renyi_2d[mask, 0], renyi_2d[mask, 1], 
                       c=[emotion_colors[i]], label=f'Emotion {int(emotion)+1}', alpha=0.7, s=30)
        ax5.set_title('Rényi MINE v3 Refined Prosody\n(Colored by Emotion - UTILITY)', fontweight='bold')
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
                       c=[emotion_colors[i]], label=f'Rényi v3 E{int(emotion)+1}', alpha=0.6, s=25, marker='^')
        ax6.set_title('MINE vs Rényi MINE v3 Comparison\n(Colored by Emotion - UTILITY)', fontweight='bold')
        ax6.set_xlabel(f'{method.upper()} 1')
        ax6.set_ylabel(f'{method.upper()} 2')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save visualization
        filename = f'facodec_prosody_embeddings_visualization_{method}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"Visualization saved to: {filename}")
        
        plt.show()
    
    def run_visualization(self):
        """Run the complete visualization pipeline."""
        logger.info("Starting FACodec prosody embeddings visualization...")
        
        # Load FACodec disentangled embeddings
        timbre_embeddings, content_embeddings, prosody_embeddings, speaker_labels, emotion_labels = self.load_facodec_disentangled_embeddings()
        
        logger.info(f"Timbre embeddings shape: {timbre_embeddings.shape}")
        logger.info(f"Content embeddings shape: {content_embeddings.shape}")
        logger.info(f"Prosody embeddings shape: {prosody_embeddings.shape}")
        logger.info(f"Speaker labels: {np.unique(speaker_labels.numpy())}")
        logger.info(f"Emotion labels: {np.unique(emotion_labels.numpy())}")
        
        # Train prosody refinement with MINE
        logger.info("\n" + "="*50)
        logger.info("Training prosody refinement with MINE...")
        logger.info("="*50)
        mine_refined_prosody = self.train_prosody_refinement_with_mine(
            prosody_embeddings, timbre_embeddings, speaker_labels, emotion_labels
        )
        logger.info(f"MINE refined prosody shape: {mine_refined_prosody.shape}")
        
        # Train prosody refinement with Rényi MINE
        logger.info("\n" + "="*50)
        logger.info("Training prosody refinement with Rényi MINE v3...")
        logger.info("="*50)
        renyi_refined_prosody = self.train_prosody_refinement_with_renyi_mine(
            prosody_embeddings, timbre_embeddings, speaker_labels, emotion_labels
        )
        logger.info(f"Rényi refined prosody shape: {renyi_refined_prosody.shape}")
        
        # Create visualizations
        logger.info("\n" + "="*50)
        logger.info("Creating t-SNE visualization...")
        logger.info("="*50)
        self.create_visualization(
            prosody_embeddings, mine_refined_prosody, renyi_refined_prosody,
            speaker_labels, emotion_labels, method='tsne'
        )
        
        logger.info("\n" + "="*50)
        logger.info("Creating UMAP visualization...")
        logger.info("="*50)
        self.create_visualization(
            prosody_embeddings, mine_refined_prosody, renyi_refined_prosody,
            speaker_labels, emotion_labels, method='umap'
        )
        
        logger.info("Visualization completed successfully!")

def main():
    """Main function."""
    visualizer = FACodecProsodyEmbeddingsVisualizer()
    visualizer.run_visualization()

if __name__ == "__main__":
    main()
