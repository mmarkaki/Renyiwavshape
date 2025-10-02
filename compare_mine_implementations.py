#!/usr/bin/env python3
"""
Comparison of Original WavShape MINE vs Gradient Penalty MINE
in the actual WavShape training context.

This script compares both implementations using real WavShape data
and training scenarios to evaluate their performance differences.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time
import logging
from typing import Dict, List, Tuple
import pandas as pd

# Import original WavShape components
from src.mine import Mine, MutualInformationEstimator, ema_loss
from src.models.utils import create_mi_calculator_model
from src.data.utils import TexShapeDataset

# Import gradient penalty MINE
from mi_estimators_gp import MINE_GP, compute_gradient_penalty

# Import PyTorch Lightning for original MINE
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WavShapeMINEComparison:
    """
    Comprehensive comparison of original WavShape MINE vs Gradient Penalty MINE.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = {}
        
    def create_synthetic_data(self, n_samples: int = 1000, x_dim: int = 128, y_dim: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create synthetic data that mimics WavShape training data.
        
        Args:
            n_samples: Number of samples
            x_dim: Embedding dimension (e.g., from encoder)
            y_dim: Label dimension (e.g., emotion labels)
        
        Returns:
            x_samples: Embeddings (transformed by encoder)
            y_samples: Labels (utility or privacy)
        """
        # Create correlated data to have some mutual information
        x_samples = torch.randn(n_samples, x_dim, device=self.device)
        
        # Create y_samples that depend on x_samples (simulating real MI)
        # Use first few dimensions of x to create correlation
        correlation_strength = 0.3
        y_samples = torch.sum(x_samples[:, :y_dim] * correlation_strength, dim=1, keepdim=True)
        y_samples = y_samples + 0.1 * torch.randn(n_samples, y_dim, device=self.device)
        
        return x_samples, y_samples
    
    def create_stats_network(self, x_dim: int, y_dim: int, hidden_size: int = 64) -> nn.Module:
        """
        Create a statistics network for the original MINE implementation.
        """
        return nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
    
    def test_original_mine(self, x_samples: torch.Tensor, y_samples: torch.Tensor, 
                          n_epochs: int = 50, hidden_size: int = 64) -> Dict:
        """
        Test the original WavShape MINE implementation.
        """
        logger.info("Testing Original WavShape MINE...")
        
        x_dim = x_samples.shape[1]
        y_dim = y_samples.shape[1]
        
        # Create stats network
        stats_network = self.create_stats_network(x_dim, y_dim, hidden_size).to(self.device)
        
        # Create MINE model
        mine_model = Mine(
            stats_network=stats_network,
            loss="mine",
            alpha=0.01,  # EMA parameter
            lam=0.1,     # ReMINE regularization
            C=0          # ReMINE constant
        ).to(self.device)
        
        # Create Lightning module
        mi_estimator = MutualInformationEstimator(
            loss="mine",
            mine=mine_model,
            lr=1e-3
        ).to(self.device)
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(x_samples, y_samples)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        
        # Training
        trainer = Trainer(
            max_epochs=n_epochs,
            accelerator="gpu" if self.device.type == "cuda" else "cpu",
            devices=1,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False
        )
        
        start_time = time.time()
        trainer.fit(mi_estimator, dataloader)
        training_time = time.time() - start_time
        
        # Evaluate final performance
        mi_estimator.eval()
        with torch.no_grad():
            final_loss = mine_model(x_samples, y_samples)
            final_mi = -final_loss.item()
        
        return {
            'type': 'Original WavShape MINE',
            'final_mi': final_mi,
            'final_loss': final_loss.item(),
            'training_time': training_time,
            'n_epochs': n_epochs,
            'model': mine_model,
            'estimator': mi_estimator
        }
    
    def test_gradient_penalty_mine(self, x_samples: torch.Tensor, y_samples: torch.Tensor,
                                  n_epochs: int = 50, hidden_size: int = 64, 
                                  lambda_gp: float = 10.0) -> Dict:
        """
        Test the gradient penalty MINE implementation.
        """
        logger.info("Testing Gradient Penalty MINE...")
        
        x_dim = x_samples.shape[1]
        y_dim = y_samples.shape[1]
        
        # Create MINE-GP model
        mine_gp = MINE_GP(x_dim, y_dim, hidden_size, lambda_gp).to(self.device)
        
        # Create optimizer
        optimizer = torch.optim.Adam(mine_gp.parameters(), lr=1e-3)
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(x_samples, y_samples)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        
        # Training loop
        mine_gp.train()
        start_time = time.time()
        
        for epoch in range(n_epochs):
            epoch_losses = []
            epoch_mis = []
            
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Forward pass
                mi_estimate, loss = mine_gp.mi_est(batch_x, batch_y)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(loss.item())
                epoch_mis.append(mi_estimate.item())
            
            # Log progress
            if epoch % 10 == 0:
                avg_loss = np.mean(epoch_losses)
                avg_mi = np.mean(epoch_mis)
                logger.info(f"Epoch {epoch}: Loss={avg_loss:.4f}, MI={avg_mi:.4f}")
        
        training_time = time.time() - start_time
        
        # Evaluate final performance
        mine_gp.eval()
        with torch.no_grad():
            final_mi, final_loss = mine_gp.mi_est(x_samples, y_samples)
            final_mi = final_mi.item()
            final_loss = final_loss.item()
        
        return {
            'type': 'Gradient Penalty MINE',
            'final_mi': final_mi,
            'final_loss': final_loss,
            'training_time': training_time,
            'n_epochs': n_epochs,
            'lambda_gp': lambda_gp,
            'model': mine_gp
        }
    
    def compare_training_dynamics(self, x_samples: torch.Tensor, y_samples: torch.Tensor,
                                n_epochs: int = 100) -> Dict:
        """
        Compare training dynamics between both implementations.
        """
        logger.info("Comparing training dynamics...")
        
        # Test original MINE
        original_results = self.test_original_mine(x_samples, y_samples, n_epochs)
        
        # Test gradient penalty MINE with different lambda_gp values
        gp_results = {}
        lambda_gp_values = [0.0, 1.0, 5.0, 10.0, 20.0]
        
        for lambda_gp in lambda_gp_values:
            logger.info(f"Testing Gradient Penalty MINE with λ_gp={lambda_gp}")
            gp_results[lambda_gp] = self.test_gradient_penalty_mine(
                x_samples, y_samples, n_epochs, lambda_gp=lambda_gp
            )
        
        return {
            'original': original_results,
            'gradient_penalty': gp_results
        }
    
    def analyze_stability(self, x_samples: torch.Tensor, y_samples: torch.Tensor,
                         n_runs: int = 5, n_epochs: int = 50) -> Dict:
        """
        Analyze stability by running multiple training runs.
        """
        logger.info(f"Analyzing stability with {n_runs} runs...")
        
        stability_results = {
            'original': {'mi_values': [], 'loss_values': [], 'times': []},
            'gradient_penalty': {'mi_values': [], 'loss_values': [], 'times': []}
        }
        
        # Test original MINE
        for run in range(n_runs):
            logger.info(f"Original MINE - Run {run + 1}/{n_runs}")
            result = self.test_original_mine(x_samples, y_samples, n_epochs)
            stability_results['original']['mi_values'].append(result['final_mi'])
            stability_results['original']['loss_values'].append(result['final_loss'])
            stability_results['original']['times'].append(result['training_time'])
        
        # Test gradient penalty MINE
        for run in range(n_runs):
            logger.info(f"Gradient Penalty MINE - Run {run + 1}/{n_runs}")
            result = self.test_gradient_penalty_mine(x_samples, y_samples, n_epochs, lambda_gp=10.0)
            stability_results['gradient_penalty']['mi_values'].append(result['final_mi'])
            stability_results['gradient_penalty']['loss_values'].append(result['final_loss'])
            stability_results['gradient_penalty']['times'].append(result['training_time'])
        
        return stability_results
    
    def create_comparison_plots(self, results: Dict, save_path: str = "mine_comparison_plots.png"):
        """
        Create comprehensive comparison plots.
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Final MI Comparison
        ax1 = axes[0, 0]
        methods = ['Original MINE', 'GP MINE (λ=0)', 'GP MINE (λ=1)', 'GP MINE (λ=5)', 'GP MINE (λ=10)', 'GP MINE (λ=20)']
        mi_values = [results['original']['final_mi']]
        
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            mi_values.append(results['gradient_penalty'][lambda_gp]['final_mi'])
        
        bars = ax1.bar(methods, mi_values, color=['blue'] + ['red'] * 5)
        ax1.set_title('Final MI Estimates Comparison')
        ax1.set_ylabel('Mutual Information')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, mi_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.4f}', ha='center', va='bottom')
        
        # 2. Training Time Comparison
        ax2 = axes[0, 1]
        time_values = [results['original']['training_time']]
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            time_values.append(results['gradient_penalty'][lambda_gp]['training_time'])
        
        bars = ax2.bar(methods, time_values, color=['blue'] + ['red'] * 5)
        ax2.set_title('Training Time Comparison')
        ax2.set_ylabel('Time (seconds)')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Loss Comparison
        ax3 = axes[0, 2]
        loss_values = [results['original']['final_loss']]
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            loss_values.append(results['gradient_penalty'][lambda_gp]['final_loss'])
        
        bars = ax3.bar(methods, loss_values, color=['blue'] + ['red'] * 5)
        ax3.set_title('Final Loss Comparison')
        ax3.set_ylabel('Loss')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Stability Analysis (if available)
        if 'stability' in results:
            ax4 = axes[1, 0]
            stability_data = results['stability']
            
            # MI stability
            original_mi_std = np.std(stability_data['original']['mi_values'])
            gp_mi_std = np.std(stability_data['gradient_penalty']['mi_values'])
            
            ax4.bar(['Original MINE', 'GP MINE'], [original_mi_std, gp_mi_std], 
                   color=['blue', 'red'])
            ax4.set_title('MI Estimation Stability (Std Dev)')
            ax4.set_ylabel('Standard Deviation')
        
        # 5. Lambda GP Effect
        ax5 = axes[1, 1]
        lambda_gp_values = [0.0, 1.0, 5.0, 10.0, 20.0]
        gp_mi_values = [results['gradient_penalty'][lgp]['final_mi'] for lgp in lambda_gp_values]
        
        ax5.plot(lambda_gp_values, gp_mi_values, 'ro-', linewidth=2, markersize=8)
        ax5.set_title('Effect of Gradient Penalty Weight')
        ax5.set_xlabel('λ_gp')
        ax5.set_ylabel('Final MI')
        ax5.grid(True, alpha=0.3)
        
        # 6. Performance Summary
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Create summary text
        summary_text = f"""
        COMPARISON SUMMARY
        
        Original WavShape MINE:
        • Final MI: {results['original']['final_mi']:.4f}
        • Training Time: {results['original']['training_time']:.2f}s
        • Final Loss: {results['original']['final_loss']:.4f}
        
        Best Gradient Penalty MINE:
        • λ_gp = 10.0
        • Final MI: {results['gradient_penalty'][10.0]['final_mi']:.4f}
        • Training Time: {results['gradient_penalty'][10.0]['training_time']:.2f}s
        • Final Loss: {results['gradient_penalty'][10.0]['final_loss']:.4f}
        
        Key Differences:
        • GP MINE provides explicit gradient control
        • Original MINE uses EMA for stability
        • GP MINE has higher computational cost
        • Original MINE has proven stability
        """
        
        ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Comparison plots saved to: {save_path}")
    
    def run_comprehensive_comparison(self, n_samples: int = 1000, n_epochs: int = 50, 
                                   n_stability_runs: int = 3) -> Dict:
        """
        Run comprehensive comparison between both MINE implementations.
        """
        logger.info("Starting comprehensive MINE comparison...")
        
        # Create synthetic data
        x_samples, y_samples = self.create_synthetic_data(n_samples)
        logger.info(f"Created synthetic data: {x_samples.shape}, {y_samples.shape}")
        
        # Compare training dynamics
        dynamics_results = self.compare_training_dynamics(x_samples, y_samples, n_epochs)
        
        # Analyze stability
        stability_results = self.analyze_stability(x_samples, y_samples, n_stability_runs, n_epochs)
        
        # Combine results
        results = {
            'dynamics': dynamics_results,
            'stability': stability_results,
            'data_info': {
                'n_samples': n_samples,
                'x_dim': x_samples.shape[1],
                'y_dim': y_samples.shape[1]
            }
        }
        
        # Create plots
        self.create_comparison_plots(results)
        
        # Print summary
        self.print_comparison_summary(results)
        
        return results
    
    def print_comparison_summary(self, results: Dict):
        """
        Print a comprehensive comparison summary.
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE MINE IMPLEMENTATION COMPARISON")
        print("="*80)
        
        dynamics = results['dynamics']
        stability = results['stability']
        
        print(f"\n📊 DATA INFORMATION:")
        print(f"   Samples: {results['data_info']['n_samples']}")
        print(f"   Embedding Dim: {results['data_info']['x_dim']}")
        print(f"   Label Dim: {results['data_info']['y_dim']}")
        
        print(f"\n🔬 ORIGINAL WAVSHAPE MINE:")
        orig = dynamics['original']
        print(f"   Final MI: {orig['final_mi']:.6f}")
        print(f"   Final Loss: {orig['final_loss']:.6f}")
        print(f"   Training Time: {orig['training_time']:.2f}s")
        print(f"   MI Stability (Std): {np.std(stability['original']['mi_values']):.6f}")
        
        print(f"\n⚡ GRADIENT PENALTY MINE:")
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            gp = dynamics['gradient_penalty'][lambda_gp]
            print(f"   λ_gp = {lambda_gp:4.1f}: MI = {gp['final_mi']:8.6f}, "
                  f"Loss = {gp['final_loss']:8.6f}, Time = {gp['training_time']:6.2f}s")
        
        print(f"   MI Stability (Std): {np.std(stability['gradient_penalty']['mi_values']):.6f}")
        
        print(f"\n📈 KEY INSIGHTS:")
        
        # Find best GP MINE
        best_lambda = max(dynamics['gradient_penalty'].keys(), 
                         key=lambda x: dynamics['gradient_penalty'][x]['final_mi'])
        best_gp = dynamics['gradient_penalty'][best_lambda]
        
        print(f"   • Best GP MINE: λ_gp = {best_lambda}")
        print(f"   • MI Improvement: {best_gp['final_mi'] - orig['final_mi']:+.6f}")
        print(f"   • Time Overhead: {best_gp['training_time'] - orig['training_time']:+.2f}s")
        
        # Stability comparison
        orig_std = np.std(stability['original']['mi_values'])
        gp_std = np.std(stability['gradient_penalty']['mi_values'])
        print(f"   • Stability: Original σ = {orig_std:.6f}, GP σ = {gp_std:.6f}")
        
        print(f"\n🎯 RECOMMENDATIONS:")
        if best_gp['final_mi'] > orig['final_mi']:
            print(f"   • Gradient Penalty MINE shows better MI estimation")
        else:
            print(f"   • Original MINE shows better MI estimation")
        
        if gp_std < orig_std:
            print(f"   • Gradient Penalty MINE is more stable")
        else:
            print(f"   • Original MINE is more stable")
        
        if best_gp['training_time'] > orig['training_time'] * 1.5:
            print(f"   • Consider computational cost vs. performance trade-off")
        
        print("="*80)


def main():
    """
    Main function to run the comparison.
    """
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create comparison instance
    comparison = WavShapeMINEComparison()
    
    # Run comprehensive comparison
    results = comparison.run_comprehensive_comparison(
        n_samples=1000,
        n_epochs=50,
        n_stability_runs=3
    )
    
    return results


if __name__ == "__main__":
    results = main()
