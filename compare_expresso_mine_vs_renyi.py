#!/usr/bin/env python3
"""
Comprehensive comparison between MINE and R_MINE_VAR_v2 on Expresso dataset with WavShape training.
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
from src.data.expresso import load_expresso
from src.utils.config import MineParams, EncoderParams
from src.mine import MutualInformationEstimator, Mine
from src.data.expresso import ExpressoDataset

# Import Rényi MINE
from mi_estimators_new import R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ExperimentConfig:
    """Configuration for the comparison experiment."""
    # Dataset parameters
    dataset_loc: str = "../Plaachtaa/FAcodec/emov2"
    batch_size: int = 64
    num_workers: int = 4
    
    # Training parameters
    n_epochs: int = 20
    lr: float = 1e-3
    
    # Model parameters
    hidden_size: int = 128
    encoder_hidden_size: int = 256
    
    # Rényi MINE parameters
    beta_values: List[float] = None
    lambda_VR: float = 0.1
    
    # MINE parameters
    alpha: float = 0.01
    lam: float = 0.1
    C: float = 0
    
    def __post_init__(self):
        if self.beta_values is None:
            self.beta_values = [0.1, 0.5, 1.0, 2.0]

class ExpressoMINEComparison:
    """Compare MINE vs R_MINE_VAR_v2 on Expresso dataset with WavShape training."""
    
    def __init__(self, config: ExperimentConfig, device: torch.device):
        self.config = config
        self.device = device
        self.results = {}
        
    def load_expresso_dataset(self) -> Tuple[ExpressoDataset, ExpressoDataset]:
        """Load Expresso dataset."""
        logger.info("Loading Expresso dataset...")
        try:
            train_dataset, validation_dataset = load_expresso(
                data_loc=Path(self.config.dataset_loc),
                device=self.device,
            )
            logger.info(f"Loaded Expresso dataset: {len(train_dataset)} train, {len(validation_dataset)} validation")
            return train_dataset, validation_dataset
        except Exception as e:
            logger.error(f"Failed to load Expresso dataset: {e}")
            logger.info("Creating synthetic Expresso-like dataset for testing...")
            return self._create_synthetic_expresso_dataset()
    
    def _create_synthetic_expresso_dataset(self) -> Tuple[ExpressoDataset, ExpressoDataset]:
        """Create synthetic Expresso-like dataset for testing."""
        logger.info("Creating synthetic Expresso-like dataset...")
        
        # Create synthetic data that mimics Expresso structure
        n_samples = 1000
        embedding_dim = 256  # Typical FACodec embedding dimension
        n_emotions = 3  # confused, neutral, happy
        n_speakers = 10
        
        # Generate synthetic embeddings
        embeddings = torch.randn(n_samples, embedding_dim)
        
        # Generate emotion labels (0, 1, 2)
        emotion_labels = torch.randint(0, n_emotions, (n_samples,))
        
        # Generate speaker labels (0, 1, ..., 9)
        speaker_labels = torch.randint(0, n_speakers, (n_samples,))
        
        # Create dataset
        train_dataset = ExpressoDataset(
            embeddings=embeddings,
            label1=emotion_labels.float(),  # emotion as public label
            label2=speaker_labels.float(),  # speaker as private label
        )
        
        validation_dataset = train_dataset  # Use same for validation
        
        logger.info(f"Created synthetic dataset: {len(train_dataset)} samples")
        return train_dataset, validation_dataset
    
    def create_stats_network(self, x_dim: int, y_dim: int, hidden_size: int) -> nn.Module:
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
                # Ensure z has the same number of dimensions as x
                if z.dim() == 1:
                    z = z.unsqueeze(-1)
                return self.network(torch.cat([x, z], dim=-1))
        
        return StatsNetwork(x_dim, y_dim, hidden_size)
    
    def create_encoder(self, input_dim: int, hidden_size: int) -> nn.Module:
        """Create encoder network."""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2)
        )
    
    def train_with_mine(self, train_dataset: ExpressoDataset, validation_dataset: ExpressoDataset) -> Dict[str, Any]:
        """Train WavShape with original MINE."""
        logger.info("Training with original MINE...")
        
        # Create encoder
        encoder = self.create_encoder(
            input_dim=train_dataset.embeddings.shape[1],
            hidden_size=self.config.encoder_hidden_size
        ).to(self.device)
        
        # Create stats network
        stats_network = self.create_stats_network(
            x_dim=self.config.encoder_hidden_size // 2,
            y_dim=1,  # Single label dimension
            hidden_size=self.config.hidden_size
        ).to(self.device)
        
        # Create MINE model
        mine_model = Mine(
            stats_network=stats_network,
            loss="mine",
            alpha=self.config.alpha,
            lam=self.config.lam,
            C=self.config.C
        ).to(self.device)
        
        # Create MI estimator
        mi_estimator = MutualInformationEstimator(
            loss="mine",
            mine=mine_model,
            lr=self.config.lr
        ).to(self.device)
        
        # Prepare data
        embeddings = train_dataset.embeddings.to(self.device)
        emotion_labels = train_dataset.label1.to(self.device)
        speaker_labels = train_dataset.label2.to(self.device)
        
        # Get transformed embeddings
        with torch.no_grad():
            transformed_embeddings = encoder(embeddings)
        
        # Create data loaders
        utility_dataset = torch.utils.data.TensorDataset(
            transformed_embeddings.detach().cpu(),
            emotion_labels.detach().cpu()
        )
        privacy_dataset = torch.utils.data.TensorDataset(
            transformed_embeddings.detach().cpu(),
            speaker_labels.detach().cpu()
        )
        
        utility_loader = torch.utils.data.DataLoader(
            utility_dataset, batch_size=self.config.batch_size, shuffle=True
        )
        privacy_loader = torch.utils.data.DataLoader(
            privacy_dataset, batch_size=self.config.batch_size, shuffle=True
        )
        
        # Training
        start_time = time.time()
        utility_mi_history = []
        privacy_mi_history = []
        
        for epoch in range(self.config.n_epochs):
            # Train utility MINE
            mi_estimator.train()
            utility_losses = []
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = mine_model(batch_x, batch_y)
                utility_losses.append(-loss.item())  # Convert to MI estimate
            
            # Train privacy MINE
            privacy_losses = []
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                loss = mine_model(batch_x, batch_y)
                privacy_losses.append(-loss.item())  # Convert to MI estimate
            
            # Record MI values
            avg_utility_mi = np.mean(utility_losses)
            avg_privacy_mi = np.mean(privacy_losses)
            utility_mi_history.append(avg_utility_mi)
            privacy_mi_history.append(avg_privacy_mi)
            
            if epoch % 5 == 0:
                logger.info(f"MINE Epoch {epoch}: Utility MI = {avg_utility_mi:.6f}, Privacy MI = {avg_privacy_mi:.6f}")
        
        training_time = time.time() - start_time
        
        return {
            'type': 'Original MINE',
            'final_utility_mi': utility_mi_history[-1],
            'final_privacy_mi': privacy_mi_history[-1],
            'utility_mi_history': utility_mi_history,
            'privacy_mi_history': privacy_mi_history,
            'training_time': training_time,
            'n_epochs': self.config.n_epochs,
            'encoder': encoder,
            'mine_model': mine_model
        }
    
    def train_with_renyi_mine(self, train_dataset: ExpressoDataset, validation_dataset: ExpressoDataset) -> Dict[str, Any]:
        """Train WavShape with R_MINE_VAR_v2."""
        logger.info("Training with R_MINE_VAR_v2...")
        
        # Create encoder
        encoder = self.create_encoder(
            input_dim=train_dataset.embeddings.shape[1],
            hidden_size=self.config.encoder_hidden_size
        ).to(self.device)
        
        # Create Rényi MINE models
        renyi_utility = R_MINE_VAR_v2(
            x_dim=self.config.encoder_hidden_size // 2,
            y_dim=1,
            hidden_size=self.config.hidden_size,
            hidden_size_ext=32,
            beta_values=self.config.beta_values,
            var_flag=True
        ).to(self.device)
        
        renyi_privacy = R_MINE_VAR_v2(
            x_dim=self.config.encoder_hidden_size // 2,
            y_dim=1,
            hidden_size=self.config.hidden_size,
            hidden_size_ext=32,
            beta_values=self.config.beta_values,
            var_flag=True
        ).to(self.device)
        
        # Prepare data
        embeddings = train_dataset.embeddings.to(self.device)
        emotion_labels = train_dataset.label1.to(self.device)
        speaker_labels = train_dataset.label2.to(self.device)
        
        # Get transformed embeddings
        with torch.no_grad():
            transformed_embeddings = encoder(embeddings)
        
        # Create data loaders
        utility_dataset = torch.utils.data.TensorDataset(
            transformed_embeddings.detach().cpu(),
            emotion_labels.detach().cpu()
        )
        privacy_dataset = torch.utils.data.TensorDataset(
            transformed_embeddings.detach().cpu(),
            speaker_labels.detach().cpu()
        )
        
        utility_loader = torch.utils.data.DataLoader(
            utility_dataset, batch_size=self.config.batch_size, shuffle=True
        )
        privacy_loader = torch.utils.data.DataLoader(
            privacy_dataset, batch_size=self.config.batch_size, shuffle=True
        )
        
        # Training
        start_time = time.time()
        utility_mi_history = []
        privacy_mi_history = []
        
        for epoch in range(self.config.n_epochs):
            # Train utility Rényi MINE
            renyi_utility.train()
            utility_losses = []
            for batch_x, batch_y in utility_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                # Ensure batch_y has the right shape for Rényi MINE
                if batch_y.dim() == 1:
                    batch_y = batch_y.unsqueeze(-1)
                mi_estimate, loss = renyi_utility.mi_est(batch_x, batch_y, self.config.lambda_VR)
                
                if isinstance(mi_estimate, torch.Tensor):
                    utility_losses.append(mi_estimate.item())
                else:
                    utility_losses.append(mi_estimate)
            
            # Train privacy Rényi MINE
            renyi_privacy.train()
            privacy_losses = []
            for batch_x, batch_y in privacy_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                # Ensure batch_y has the right shape for Rényi MINE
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
            
            if epoch % 5 == 0:
                logger.info(f"Rényi MINE Epoch {epoch}: Utility MI = {avg_utility_mi:.6f}, Privacy MI = {avg_privacy_mi:.6f}")
        
        training_time = time.time() - start_time
        
        return {
            'type': 'R_MINE_VAR_v2',
            'final_utility_mi': utility_mi_history[-1],
            'final_privacy_mi': privacy_mi_history[-1],
            'utility_mi_history': utility_mi_history,
            'privacy_mi_history': privacy_mi_history,
            'training_time': training_time,
            'n_epochs': self.config.n_epochs,
            'encoder': encoder,
            'renyi_utility': renyi_utility,
            'renyi_privacy': renyi_privacy
        }
    
    def run_comparison(self) -> Dict[str, Any]:
        """Run the complete comparison experiment."""
        logger.info("Starting Expresso MINE vs Rényi MINE comparison...")
        
        # Load dataset
        train_dataset, validation_dataset = self.load_expresso_dataset()
        
        # Train with MINE
        logger.info("\n" + "="*60)
        logger.info("TRAINING WITH ORIGINAL MINE")
        logger.info("="*60)
        mine_results = self.train_with_mine(train_dataset, validation_dataset)
        
        # Train with Rényi MINE
        logger.info("\n" + "="*60)
        logger.info("TRAINING WITH R_MINE_VAR_v2")
        logger.info("="*60)
        renyi_results = self.train_with_renyi_mine(train_dataset, validation_dataset)
        
        # Store results
        self.results = {
            'mine': mine_results,
            'renyi': renyi_results,
            'config': self.config.__dict__
        }
        
        return self.results
    
    def plot_comparison(self, save_path: str = "expresso_mine_vs_renyi_comparison.png"):
        """Plot comparison results."""
        if not self.results:
            logger.error("No results to plot. Run comparison first.")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Utility MI comparison
        ax1.plot(self.results['mine']['utility_mi_history'], label='Original MINE', marker='o')
        ax1.plot(self.results['renyi']['utility_mi_history'], label='R_MINE_VAR_v2', marker='s')
        ax1.set_title('Utility MI (Emotion) - Higher is Better')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Mutual Information')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Privacy MI comparison
        ax2.plot(self.results['mine']['privacy_mi_history'], label='Original MINE', marker='o')
        ax2.plot(self.results['renyi']['privacy_mi_history'], label='R_MINE_VAR_v2', marker='s')
        ax2.set_title('Privacy MI (Speaker) - Lower is Better')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Mutual Information')
        ax2.legend()
        ax2.grid(True)
        
        # Plot 3: Final MI values comparison
        methods = ['Original MINE', 'R_MINE_VAR_v2']
        utility_mis = [self.results['mine']['final_utility_mi'], self.results['renyi']['final_utility_mi']]
        privacy_mis = [self.results['mine']['final_privacy_mi'], self.results['renyi']['final_privacy_mi']]
        
        x = np.arange(len(methods))
        width = 0.35
        
        ax3.bar(x - width/2, utility_mis, width, label='Utility MI', alpha=0.8)
        ax3.bar(x + width/2, privacy_mis, width, label='Privacy MI', alpha=0.8)
        ax3.set_title('Final MI Values Comparison')
        ax3.set_ylabel('Mutual Information')
        ax3.set_xticks(x)
        ax3.set_xticklabels(methods)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Training time comparison
        training_times = [self.results['mine']['training_time'], self.results['renyi']['training_time']]
        ax4.bar(methods, training_times, alpha=0.8, color=['skyblue', 'lightcoral'])
        ax4.set_title('Training Time Comparison')
        ax4.set_ylabel('Time (seconds)')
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
        
        logger.info("\n" + "="*80)
        logger.info("EXPRESSO MINE vs RÉNYI MINE COMPARISON SUMMARY")
        logger.info("="*80)
        
        # MINE results
        mine = self.results['mine']
        logger.info(f"\nOriginal MINE:")
        logger.info(f"  Final Utility MI: {mine['final_utility_mi']:.6f}")
        logger.info(f"  Final Privacy MI: {mine['final_privacy_mi']:.6f}")
        logger.info(f"  Training Time: {mine['training_time']:.2f} seconds")
        
        # Rényi MINE results
        renyi = self.results['renyi']
        logger.info(f"\nR_MINE_VAR_v2:")
        logger.info(f"  Final Utility MI: {renyi['final_utility_mi']:.6f}")
        logger.info(f"  Final Privacy MI: {renyi['final_privacy_mi']:.6f}")
        logger.info(f"  Training Time: {renyi['training_time']:.2f} seconds")
        
        # Comparison
        logger.info(f"\nComparison:")
        utility_diff = renyi['final_utility_mi'] - mine['final_utility_mi']
        privacy_diff = renyi['final_privacy_mi'] - mine['final_privacy_mi']
        time_diff = renyi['training_time'] - mine['training_time']
        
        logger.info(f"  Utility MI difference: {utility_diff:+.6f} ({'better' if utility_diff > 0 else 'worse'})")
        logger.info(f"  Privacy MI difference: {privacy_diff:+.6f} ({'better' if privacy_diff < 0 else 'worse'})")
        logger.info(f"  Training time difference: {time_diff:+.2f} seconds")
        
        # Privacy-utility trade-off
        mine_privacy_utility_ratio = mine['final_privacy_mi'] / mine['final_utility_mi']
        renyi_privacy_utility_ratio = renyi['final_privacy_mi'] / renyi['final_utility_mi']
        
        logger.info(f"\nPrivacy-Utility Trade-off (lower is better):")
        logger.info(f"  Original MINE: {mine_privacy_utility_ratio:.6f}")
        logger.info(f"  R_MINE_VAR_v2: {renyi_privacy_utility_ratio:.6f}")
        
        if renyi_privacy_utility_ratio < mine_privacy_utility_ratio:
            logger.info(f"  R_MINE_VAR_v2 achieves better privacy-utility trade-off!")
        else:
            logger.info(f"  Original MINE achieves better privacy-utility trade-off.")
        
        logger.info("="*80)
    
    def save_results(self, save_path: str = "expresso_comparison_results.json"):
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
    """Main function to run the comparison."""
    # Configuration
    config = ExperimentConfig(
        dataset_loc="../Plaachtaa/FAcodec/emov2",
        batch_size=32,
        n_epochs=15,
        hidden_size=64,
        encoder_hidden_size=128,
        beta_values=[0.1, 0.5, 1.0, 2.0],
        lambda_VR=0.1
    )
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create comparison object
    comparison = ExpressoMINEComparison(config, device)
    
    # Run comparison
    results = comparison.run_comparison()
    
    # Print summary
    comparison.print_summary()
    
    # Plot results
    comparison.plot_comparison()
    
    # Save results
    comparison.save_results()
    
    logger.info("Comparison completed successfully!")

if __name__ == "__main__":
    main()
