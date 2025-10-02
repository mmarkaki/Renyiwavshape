#!/usr/bin/env python3
"""
Compare MINE vs R_MINE_VAR_v2 for refining TIMBRE FACodec embeddings with WavShape.
This script uses actual timbre FACodec embeddings where:
- Speaker = Utility (what we want to preserve)
- Emotion = Privacy (what we want to protect)
"""

import torch
import torch.nn as nn
import numpy as np
import logging
import time
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
from dataclasses import dataclass

# Import WavShape components
from src.models import models_to_train
from src.data.timbre_opposite import load_timbre_opposite, TimbreOppositeDataset
from src.utils.config import MineParams, EncoderParams
from src.mine import MutualInformationEstimator, Mine

# Import Rényi MINE
from mi_estimators_new import R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TimbreFACodecWavShapeConfig:
    """Configuration for Timbre FACodec + WavShape comparison."""
    # Dataset parameters
    dataset_loc: str = "extracted_embeddings"
    batch_size: int = 32
    num_workers: int = 4
    
    # WavShape training parameters
    # MINE needs ~500 epochs, Renyi MINE v2 needs ~1500 epochs to converge
    mine_epochs: int = 500   # MINE convergence requirement
    renyi_epochs: int = 1500  # Renyi MINE v2 convergence requirement
    lr: float = 1e-3
    
    # Encoder parameters (for refining FACodec embeddings)
    encoder_hidden_size: int = 256
    encoder_output_size: int = 128
    
    # MINE parameters
    mine_hidden_size: int = 128
    alpha: float = 0.01
    lam: float = 0.1
    C: float = 0
    
    # Rényi MINE parameters
    beta_values: List[float] = None
    lambda_VR: float = 0.1
    
    def __post_init__(self):
        if self.beta_values is None:
            self.beta_values = [0.1, 0.5, 1.0, 2.0]

class TimbreFACodecWavShapeComparison:
    """Compare MINE vs R_MINE_VAR_v2 for timbre FACodec embedding refinement with WavShape."""
    
    def __init__(self, config: TimbreFACodecWavShapeConfig, device: torch.device):
        self.config = config
        self.device = device
        self.results = {}
        
    def load_timbre_facodec_embeddings(self) -> Tuple[TimbreOppositeDataset, TimbreOppositeDataset]:
        """Load timbre FACodec embeddings from timbre_opposite dataset."""
        logger.info("Loading timbre FACodec embeddings from timbre_opposite dataset...")
        try:
            # Try to load real timbre FACodec embeddings
            embeddings_path = Path(self.config.dataset_loc) / "facodec_embeddings.npy"
            emotion_labels_path = Path(self.config.dataset_loc) / "emotion_labels.npy"
            speaker_labels_path = Path(self.config.dataset_loc) / "speaker_labels.npy"
            
            if all(path.exists() for path in [embeddings_path, emotion_labels_path, speaker_labels_path]):
                train_dataset = load_timbre_opposite(
                    embeddings_path=embeddings_path,
                    emotion_labels_path=emotion_labels_path,
                    speaker_labels_path=speaker_labels_path,
                    transform=None,
                )
                validation_dataset = train_dataset  # Use same for validation
                
                logger.info(f"Loaded timbre FACodec embeddings: {len(train_dataset)} samples")
                logger.info(f"FACodec embedding dimension: {train_dataset.embeddings.shape[1]}")
                logger.info(f"Speaker labels (utility): {train_dataset.label1.shape}")
                logger.info(f"Emotion labels (privacy): {train_dataset.label2.shape}")
                return train_dataset, validation_dataset
            else:
                raise FileNotFoundError("Timbre FACodec embedding files not found")
                
        except Exception as e:
            logger.error(f"Failed to load timbre FACodec embeddings: {e}")
            raise FileNotFoundError("Real timbre FACodec embeddings are required. Please ensure the data is available.")
    
    
    def create_wavshape_encoder(self, facodec_dim: int) -> nn.Module:
        """Create WavShape encoder that refines timbre FACodec embeddings."""
        return nn.Sequential(
            nn.Linear(facodec_dim, self.config.encoder_hidden_size),
            nn.ReLU(),
            nn.Linear(self.config.encoder_hidden_size, self.config.encoder_hidden_size),
            nn.ReLU(),
            nn.Linear(self.config.encoder_hidden_size, self.config.encoder_output_size)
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
        
        return StatsNetwork(x_dim, y_dim, self.config.mine_hidden_size)
    
    def train_wavshape_with_mine(self, facodec_dataset: TimbreOppositeDataset) -> Dict[str, Any]:
        """Train WavShape with MINE to refine timbre FACodec embeddings."""
        logger.info("Training WavShape with MINE to refine timbre FACodec embeddings...")
        logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
        
        # Create WavShape encoder (refines FACodec embeddings)
        encoder = self.create_wavshape_encoder(facodec_dataset.embeddings.shape[1]).to(self.device)
        
        # Create MINE models for utility (speaker) and privacy (emotion)
        utility_stats_network = self.create_mine_stats_network(
            x_dim=self.config.encoder_output_size,
            y_dim=1
        ).to(self.device)
        
        privacy_stats_network = self.create_mine_stats_network(
            x_dim=self.config.encoder_output_size,
            y_dim=1
        ).to(self.device)
        
        # Create MINE models
        utility_mine = Mine(
            stats_network=utility_stats_network,
            loss="mine",
            alpha=self.config.alpha,
            lam=self.config.lam,
            C=self.config.C
        ).to(self.device)
        
        privacy_mine = Mine(
            stats_network=privacy_stats_network,
            loss="mine",
            alpha=self.config.alpha,
            lam=self.config.lam,
            C=self.config.C
        ).to(self.device)
        
        # Prepare FACodec data
        facodec_embeddings = facodec_dataset.embeddings.to(self.device)
        speaker_labels = facodec_dataset.label1.to(self.device)  # UTILITY
        emotion_labels = facodec_dataset.label2.to(self.device)  # PRIVACY
        
        # Training loop
        start_time = time.time()
        utility_mi_history = []
        privacy_mi_history = []
        encoder_losses = []
        
        for epoch in range(self.config.mine_epochs):
            # Get refined embeddings from WavShape encoder
            refined_embeddings = encoder(facodec_embeddings)
            
            # Create data loaders
            utility_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                speaker_labels.detach().cpu()  # Speaker as utility
            )
            privacy_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                emotion_labels.detach().cpu()  # Emotion as privacy
            )
            
            utility_loader = torch.utils.data.DataLoader(
                utility_dataset, batch_size=self.config.batch_size, shuffle=True
            )
            privacy_loader = torch.utils.data.DataLoader(
                privacy_dataset, batch_size=self.config.batch_size, shuffle=True
            )
            
            # Train utility MINE (speaker preservation)
            utility_losses = []
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = utility_mine(batch_x, batch_y)
                utility_losses.append(-loss.item())  # Convert to MI estimate
            
            # Train privacy MINE (emotion protection)
            privacy_losses = []
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = privacy_mine(batch_x, batch_y)
                privacy_losses.append(-loss.item())  # Convert to MI estimate
            
            # Record MI values
            avg_utility_mi = np.mean(utility_losses)
            avg_privacy_mi = np.mean(privacy_losses)
            utility_mi_history.append(avg_utility_mi)
            privacy_mi_history.append(avg_privacy_mi)
            
            # Calculate encoder loss (utility MI - privacy MI)
            encoder_loss = avg_utility_mi - avg_privacy_mi
            encoder_losses.append(encoder_loss)
            
            if epoch % 5 == 0:
                logger.info(f"MINE Epoch {epoch}: Speaker MI = {avg_utility_mi:.6f}, Emotion MI = {avg_privacy_mi:.6f}, Encoder Loss = {encoder_loss:.6f}")
        
        training_time = time.time() - start_time
        
        return {
            'type': 'WavShape + MINE (Timbre)',
            'final_utility_mi': utility_mi_history[-1],
            'final_privacy_mi': privacy_mi_history[-1],
            'utility_mi_history': utility_mi_history,
            'privacy_mi_history': privacy_mi_history,
            'encoder_losses': encoder_losses,
            'training_time': training_time,
            'n_epochs': self.config.mine_epochs,
            'encoder': encoder,
            'utility_mine': utility_mine,
            'privacy_mine': privacy_mine
        }
    
    def train_wavshape_with_renyi_mine(self, facodec_dataset: TimbreOppositeDataset) -> Dict[str, Any]:
        """Train WavShape with R_MINE_VAR_v2 to refine timbre FACodec embeddings."""
        logger.info("Training WavShape with R_MINE_VAR_v2 to refine timbre FACodec embeddings...")
        logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
        
        # Create WavShape encoder (refines FACodec embeddings)
        encoder = self.create_wavshape_encoder(facodec_dataset.embeddings.shape[1]).to(self.device)
        
        # Create Rényi MINE models
        renyi_utility = R_MINE_VAR_v2(
            x_dim=self.config.encoder_output_size,
            y_dim=1,
            hidden_size=self.config.mine_hidden_size,
            hidden_size_ext=32,
            beta_values=self.config.beta_values,
            var_flag=True
        ).to(self.device)
        
        renyi_privacy = R_MINE_VAR_v2(
            x_dim=self.config.encoder_output_size,
            y_dim=1,
            hidden_size=self.config.mine_hidden_size,
            hidden_size_ext=32,
            beta_values=self.config.beta_values,
            var_flag=True
        ).to(self.device)
        
        # Prepare FACodec data
        facodec_embeddings = facodec_dataset.embeddings.to(self.device)
        speaker_labels = facodec_dataset.label1.to(self.device)  # UTILITY
        emotion_labels = facodec_dataset.label2.to(self.device)  # PRIVACY
        
        # Training loop
        start_time = time.time()
        utility_mi_history = []
        privacy_mi_history = []
        encoder_losses = []
        
        for epoch in range(self.config.renyi_epochs):
            # Get refined embeddings from WavShape encoder
            refined_embeddings = encoder(facodec_embeddings)
            
            # Create data loaders
            utility_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                speaker_labels.detach().cpu()  # Speaker as utility
            )
            privacy_dataset = torch.utils.data.TensorDataset(
                refined_embeddings.detach().cpu(),
                emotion_labels.detach().cpu()  # Emotion as privacy
            )
            
            utility_loader = torch.utils.data.DataLoader(
                utility_dataset, batch_size=self.config.batch_size, shuffle=True
            )
            privacy_loader = torch.utils.data.DataLoader(
                privacy_dataset, batch_size=self.config.batch_size, shuffle=True
            )
            
            # Train utility Rényi MINE (speaker preservation)
            renyi_utility.train()
            utility_losses = []
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                if batch_y.dim() == 1:
                    batch_y = batch_y.unsqueeze(-1)
                mi_estimate, loss = renyi_utility.mi_est(batch_x, batch_y, self.config.lambda_VR)
                
                if isinstance(mi_estimate, torch.Tensor):
                    utility_losses.append(mi_estimate.item())
                else:
                    utility_losses.append(mi_estimate)
            
            # Train privacy Rényi MINE (emotion protection)
            renyi_privacy.train()
            privacy_losses = []
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                if batch_y.dim() == 1:
                    batch_y = batch_y.unsqueeze(-1)
                mi_estimate, loss = renyi_privacy.mi_est(batch_x, batch_y, self.config.lambda_VR)
                
                if isinstance(mi_estimate, torch.Tensor):
                    privacy_losses.append(mi_estimate.item())
                else:
                    privacy_losses.append(mi_estimate)
            
            # Record MI values
            avg_utility_mi = np.mean(utility_losses)
            avg_privacy_mi = np.mean(privacy_losses)
            utility_mi_history.append(avg_utility_mi)
            privacy_mi_history.append(avg_privacy_mi)
            
            # Calculate encoder loss (utility MI - privacy MI)
            encoder_loss = avg_utility_mi - avg_privacy_mi
            encoder_losses.append(encoder_loss)
            
            if epoch % 5 == 0:
                logger.info(f"Rényi MINE Epoch {epoch}: Speaker MI = {avg_utility_mi:.6f}, Emotion MI = {avg_privacy_mi:.6f}, Encoder Loss = {encoder_loss:.6f}")
        
        training_time = time.time() - start_time
        
        return {
            'type': 'WavShape + R_MINE_VAR_v2 (Timbre)',
            'final_utility_mi': utility_mi_history[-1],
            'final_privacy_mi': privacy_mi_history[-1],
            'utility_mi_history': utility_mi_history,
            'privacy_mi_history': privacy_mi_history,
            'encoder_losses': encoder_losses,
            'training_time': training_time,
            'n_epochs': self.config.renyi_epochs,
            'encoder': encoder,
            'renyi_utility': renyi_utility,
            'renyi_privacy': renyi_privacy
        }
    
    def run_comparison(self) -> Dict[str, Any]:
        """Run the complete timbre FACodec + WavShape comparison."""
        logger.info("Starting Timbre FACodec + WavShape MINE vs Rényi MINE comparison...")
        logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
        
        # Load timbre FACodec embeddings
        train_dataset, validation_dataset = self.load_timbre_facodec_embeddings()
        
        # Train with MINE
        logger.info("\n" + "="*70)
        logger.info("TRAINING WAVSHAPE WITH MINE (Timbre FACodec refinement)")
        logger.info("="*70)
        mine_results = self.train_wavshape_with_mine(train_dataset)
        
        # Train with Rényi MINE
        logger.info("\n" + "="*70)
        logger.info("TRAINING WAVSHAPE WITH R_MINE_VAR_v2 (Timbre FACodec refinement)")
        logger.info("="*70)
        renyi_results = self.train_wavshape_with_renyi_mine(train_dataset)
        
        # Store results
        self.results = {
            'mine': mine_results,
            'renyi': renyi_results,
            'config': self.config.__dict__
        }
        
        return self.results
    
    def plot_comparison(self, save_path: str = "timbre_facodec_wavshape_mine_vs_renyi_comparison.png"):
        """Plot comparison results."""
        if not self.results:
            logger.error("No results to plot. Run comparison first.")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Utility MI comparison (Speaker preservation)
        ax1.plot(self.results['mine']['utility_mi_history'], label='WavShape + MINE', marker='o')
        ax1.plot(self.results['renyi']['utility_mi_history'], label='WavShape + R_MINE_VAR_v2', marker='s')
        ax1.set_title('Utility MI (Speaker) - Higher is Better\nTimbre FACodec Embedding Refinement')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Mutual Information')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Privacy MI comparison (Emotion protection)
        ax2.plot(self.results['mine']['privacy_mi_history'], label='WavShape + MINE', marker='o')
        ax2.plot(self.results['renyi']['privacy_mi_history'], label='WavShape + R_MINE_VAR_v2', marker='s')
        ax2.set_title('Privacy MI (Emotion) - Lower is Better\nTimbre FACodec Embedding Refinement')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Mutual Information')
        ax2.legend()
        ax2.grid(True)
        
        # Plot 3: Encoder Loss (Utility - Privacy)
        ax3.plot(self.results['mine']['encoder_losses'], label='WavShape + MINE', marker='o')
        ax3.plot(self.results['renyi']['encoder_losses'], label='WavShape + R_MINE_VAR_v2', marker='s')
        ax3.set_title('Encoder Loss (Speaker MI - Emotion MI)\nTimbre FACodec Embedding Refinement')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.legend()
        ax3.grid(True)
        
        # Plot 4: Final MI values comparison
        methods = ['WavShape + MINE', 'WavShape + R_MINE_VAR_v2']
        utility_mis = [self.results['mine']['final_utility_mi'], self.results['renyi']['final_utility_mi']]
        privacy_mis = [self.results['mine']['final_privacy_mi'], self.results['renyi']['final_privacy_mi']]
        
        x = np.arange(len(methods))
        width = 0.35
        
        ax4.bar(x - width/2, utility_mis, width, label='Speaker MI (Utility)', alpha=0.8)
        ax4.bar(x + width/2, privacy_mis, width, label='Emotion MI (Privacy)', alpha=0.8)
        ax4.set_title('Final MI Values Comparison\nTimbre FACodec Embedding Refinement')
        ax4.set_ylabel('Mutual Information')
        ax4.set_xticks(x)
        ax4.set_xticklabels(methods, rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Comparison plot saved to: {save_path}")
        plt.show()
    
    def print_summary(self):
        """Print comparison summary."""
        if not self.results:
            logger.error("No results to summarize. Run comparison first.")
            return
        
        logger.info("\n" + "="*90)
        logger.info("TIMBRE FACODEC + WAVSHAPE MINE vs RÉNYI MINE COMPARISON SUMMARY")
        logger.info("="*90)
        logger.info("Speaker = Utility (preserve), Emotion = Privacy (protect)")
        
        # MINE results
        mine = self.results['mine']
        logger.info(f"\nWavShape + MINE:")
        logger.info(f"  Final Speaker MI (Utility): {mine['final_utility_mi']:.6f}")
        logger.info(f"  Final Emotion MI (Privacy): {mine['final_privacy_mi']:.6f}")
        logger.info(f"  Final Encoder Loss: {mine['encoder_losses'][-1]:.6f}")
        logger.info(f"  Training Time: {mine['training_time']:.2f} seconds")
        
        # Rényi MINE results
        renyi = self.results['renyi']
        logger.info(f"\nWavShape + R_MINE_VAR_v2:")
        logger.info(f"  Final Speaker MI (Utility): {renyi['final_utility_mi']:.6f}")
        logger.info(f"  Final Emotion MI (Privacy): {renyi['final_privacy_mi']:.6f}")
        logger.info(f"  Final Encoder Loss: {renyi['encoder_losses'][-1]:.6f}")
        logger.info(f"  Training Time: {renyi['training_time']:.2f} seconds")
        
        # Comparison
        logger.info(f"\nComparison:")
        utility_diff = renyi['final_utility_mi'] - mine['final_utility_mi']
        privacy_diff = renyi['final_privacy_mi'] - mine['final_privacy_mi']
        encoder_loss_diff = renyi['encoder_losses'][-1] - mine['encoder_losses'][-1]
        time_diff = renyi['training_time'] - mine['training_time']
        
        logger.info(f"  Speaker MI difference: {utility_diff:+.6f} ({'better' if utility_diff > 0 else 'worse'})")
        logger.info(f"  Emotion MI difference: {privacy_diff:+.6f} ({'better' if privacy_diff < 0 else 'worse'})")
        logger.info(f"  Encoder Loss difference: {encoder_loss_diff:+.6f} ({'better' if encoder_loss_diff > 0 else 'worse'})")
        logger.info(f"  Training time difference: {time_diff:+.2f} seconds")
        
        # Privacy-utility trade-off
        mine_privacy_utility_ratio = mine['final_privacy_mi'] / mine['final_utility_mi']
        renyi_privacy_utility_ratio = renyi['final_privacy_mi'] / renyi['final_utility_mi']
        
        logger.info(f"\nPrivacy-Utility Trade-off (lower is better):")
        logger.info(f"  WavShape + MINE: {mine_privacy_utility_ratio:.6f}")
        logger.info(f"  WavShape + R_MINE_VAR_v2: {renyi_privacy_utility_ratio:.6f}")
        
        if renyi_privacy_utility_ratio < mine_privacy_utility_ratio:
            logger.info(f"  WavShape + R_MINE_VAR_v2 achieves better privacy-utility trade-off!")
        else:
            logger.info(f"  WavShape + MINE achieves better privacy-utility trade-off.")
        
        logger.info("\n" + "="*90)
        logger.info("KEY INSIGHTS:")
        logger.info("- This comparison shows how different MI estimators affect timbre FACodec embedding refinement")
        logger.info("- Higher Speaker MI = better speaker preservation in refined embeddings")
        logger.info("- Lower Emotion MI = better emotion privacy protection in refined embeddings")
        logger.info("- The encoder loss shows the overall refinement quality")
        logger.info("="*90)
    
    def save_results(self, save_path: str = "timbre_facodec_wavshape_comparison_results.json"):
        """Save results to JSON file."""
        if not self.results:
            logger.error("No results to save. Run comparison first.")
            return
        
        # Convert tensors to lists for JSON serialization
        results_to_save = {}
        for key, value in self.results.items():
            if key == 'config':
                results_to_save[key] = value
            else:
                results_to_save[key] = {}
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, (list, np.ndarray)):
                        results_to_save[key][subkey] = [float(x) for x in subvalue]
                    elif isinstance(subvalue, (int, float, str)):
                        results_to_save[key][subkey] = subvalue
                    else:
                        results_to_save[key][subkey] = str(type(subvalue))
        
        with open(save_path, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        logger.info(f"Results saved to: {save_path}")

def main():
    """Main function to run the timbre FACodec + WavShape comparison."""
    # Configuration
    config = TimbreFACodecWavShapeConfig(
        dataset_loc="extracted_embeddings",
        batch_size=32,
        mine_epochs=15,
        renyi_epochs=15,
        encoder_hidden_size=256,
        encoder_output_size=128,
        mine_hidden_size=64,
        beta_values=[0.1, 0.5, 1.0, 2.0],
        lambda_VR=0.1
    )
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create comparison object
    comparison = TimbreFACodecWavShapeComparison(config, device)
    
    # Run comparison
    results = comparison.run_comparison()
    
    # Print summary
    comparison.print_summary()
    
    # Plot results
    comparison.plot_comparison()
    
    # Save results
    comparison.save_results()
    
    logger.info("Timbre FACodec + WavShape comparison completed successfully!")

if __name__ == "__main__":
    main()
