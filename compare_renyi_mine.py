#!/usr/bin/env python3
"""
Compare different Rényi MINE estimators for WavShape

This script compares the performance of different Rényi MINE variants:
- R_MINE_VAR_v1: Basic Rényi MINE with variance reduction
- R_MINE_VAR_v2: Rényi MINE with external network
- R_MINE_VAR_v3: Rényi MINE with custom architecture

Usage:
    python compare_renyi_mine.py --dataset mnli --n_epochs 10
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import Rényi MINE estimators
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v3

# Import WavShape components
from src.models import models_to_train
from src.data.mnli import load_mnli, MNLICombinationType
from src.data.sst2 import load_sst2
from src.data.corona import load_corona
from src.data.expresso import load_expresso
from src.data.prosody import load_prosody
from src.data.timbre_opposite import load_timbre_opposite
from src.utils.config import MineParams, EncoderParams

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RenyiMINEComparison:
    """
    Compare different Rényi MINE estimators for WavShape.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = {}
        
    def create_test_data(self, n_samples: int = 1000, x_dim: int = 128, y_dim: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create synthetic test data for MI estimation."""
        # Create correlated data
        x = torch.randn(n_samples, x_dim).to(self.device)
        
        # Create y that has some correlation with x
        correlation_strength = 0.3
        y = correlation_strength * x[:, :y_dim] + (1 - correlation_strength) * torch.randn(n_samples, y_dim).to(self.device)
        
        return x, y
    
    def load_real_data(self, dataset_name: str, data_loc: str = "data/processed") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load real dataset for testing."""
        if dataset_name == "mnli":
            train_dataset, _ = load_mnli(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
                combination_type=MNLICombinationType.CONTRADICTION,
            )
        elif dataset_name == "sst2":
            train_dataset, _ = load_sst2(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
            )
        elif dataset_name == "corona":
            train_dataset, _ = load_corona(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
            )
        elif dataset_name == "expresso":
            train_dataset, _ = load_expresso(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
            )
        elif dataset_name == "prosody":
            train_dataset, _ = load_prosody(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
            )
        elif dataset_name == "timbre_opposite":
            train_dataset, _ = load_timbre_opposite(
                data_loc=Path(data_loc),
                st_model_name="sentence-transformers/all-MiniLM-L6-v2",
                device=self.device,
            )
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        return train_dataset.embeddings, train_dataset.label1, train_dataset.label2
    
    def test_renyi_mine_v1(self, x_samples: torch.Tensor, y_samples: torch.Tensor, 
                          n_epochs: int = 50, hidden_size: int = 64, 
                          beta_values: List[float] = [0.1, 0.5, 1.0]) -> Dict:
        """Test R_MINE_VAR_v1 estimator."""
        logger.info("Testing R_MINE_VAR_v1...")
        
        x_dim = x_samples.shape[1]
        y_dim = y_samples.shape[1] if len(y_samples.shape) > 1 else 1
        
        # Create model
        model = R_MINE_VAR_v1(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=32,
            beta_values=beta_values,
            var_flag=True
        ).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(x_samples, y_samples)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        
        start_time = time.time()
        mi_history = []
        
        for epoch in range(n_epochs):
            epoch_loss = 0
            epoch_mi = 0
            
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Create joint and marginal samples
                joint_samples = torch.cat([batch_x, batch_y], dim=-1)
                
                # Create marginal samples by shuffling
                batch_size = batch_y.shape[0]
                random_index = torch.randint(batch_size, (batch_size,)).long().to(self.device)
                y_shuffle = batch_y[random_index]
                marginal_samples = torch.cat([batch_x, y_shuffle], dim=-1)
                
                # Get MI estimate using mi_est method
                mi_estimate, loss = model.mi_est(batch_x, batch_y, lambda_VR=0.1)
                
                # Backward pass - only if loss is a tensor
                if isinstance(loss, torch.Tensor):
                    loss.backward()
                    optimizer.step()
                else:
                    logger.warning(f"Loss is not a tensor: {type(loss)}, value: {loss}")
                
                if isinstance(loss, torch.Tensor):
                    epoch_loss += loss.item()
                else:
                    epoch_loss += loss
                
                if isinstance(mi_estimate, torch.Tensor):
                    epoch_mi += mi_estimate.item()
                else:
                    epoch_mi += mi_estimate
            
            avg_mi = epoch_mi / len(dataloader)
            mi_history.append(avg_mi)
            
            if epoch % 10 == 0:
                if isinstance(epoch_loss, torch.Tensor):
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss:.6f}")
                else:
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss}")
        
        training_time = time.time() - start_time
        
        # Final evaluation
        model.eval()
        with torch.no_grad():
            final_mi = mi_history[-1] if mi_history else 0.0
        
        return {
            'type': 'R_MINE_VAR_v1',
            'final_mi': final_mi,
            'mi_history': mi_history,
            'training_time': training_time,
            'n_epochs': n_epochs,
            'beta_values': beta_values,
            'model': model
        }
    
    def test_renyi_mine_v2(self, x_samples: torch.Tensor, y_samples: torch.Tensor, 
                          n_epochs: int = 50, hidden_size: int = 64,
                          beta_values: List[float] = [0.1, 0.5, 1.0]) -> Dict:
        """Test R_MINE_VAR_v2 estimator."""
        logger.info("Testing R_MINE_VAR_v2...")
        
        x_dim = x_samples.shape[1]
        y_dim = y_samples.shape[1] if len(y_samples.shape) > 1 else 1
        
        # Create model
        model = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=32,
            beta_values=beta_values,
            var_flag=True
        ).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(x_samples, y_samples)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        
        start_time = time.time()
        mi_history = []
        
        for epoch in range(n_epochs):
            epoch_loss = 0
            epoch_mi = 0
            
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Create joint and marginal samples
                joint_samples = torch.cat([batch_x, batch_y], dim=-1)
                
                # Create marginal samples by shuffling
                batch_size = batch_y.shape[0]
                random_index = torch.randint(batch_size, (batch_size,)).long().to(self.device)
                y_shuffle = batch_y[random_index]
                marginal_samples = torch.cat([batch_x, y_shuffle], dim=-1)
                
                # Get MI estimate using mi_est method
                mi_estimate, loss = model.mi_est(batch_x, batch_y, lambda_VR=0.1)
                
                # Backward pass - only if loss is a tensor
                if isinstance(loss, torch.Tensor):
                    loss.backward()
                    optimizer.step()
                else:
                    logger.warning(f"Loss is not a tensor: {type(loss)}, value: {loss}")
                
                if isinstance(loss, torch.Tensor):
                    epoch_loss += loss.item()
                else:
                    epoch_loss += loss
                
                if isinstance(mi_estimate, torch.Tensor):
                    epoch_mi += mi_estimate.item()
                else:
                    epoch_mi += mi_estimate
            
            avg_mi = epoch_mi / len(dataloader)
            mi_history.append(avg_mi)
            
            if epoch % 10 == 0:
                if isinstance(epoch_loss, torch.Tensor):
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss:.6f}")
                else:
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss}")
        
        training_time = time.time() - start_time
        
        # Final evaluation
        model.eval()
        with torch.no_grad():
            final_mi = mi_history[-1] if mi_history else 0.0
        
        return {
            'type': 'R_MINE_VAR_v2',
            'final_mi': final_mi,
            'mi_history': mi_history,
            'training_time': training_time,
            'n_epochs': n_epochs,
            'beta_values': beta_values,
            'model': model
        }
    
    def test_renyi_mine_v3(self, x_samples: torch.Tensor, y_samples: torch.Tensor, 
                          n_epochs: int = 50, hidden_size: int = 64,
                          beta_values: List[float] = [0.1, 0.5, 1.0]) -> Dict:
        """Test R_MINE_VAR_v3 estimator."""
        logger.info("Testing R_MINE_VAR_v3...")
        
        x_dim = x_samples.shape[1]
        y_dim = y_samples.shape[1] if len(y_samples.shape) > 1 else 1
        
        # Create model
        model = R_MINE_VAR_v3(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=32,
            beta_values=beta_values,
            var_flag=True
        ).to(self.device)
        
        # Create data loader
        dataset = TensorDataset(x_samples, y_samples)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
        
        # Training
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        
        start_time = time.time()
        mi_history = []
        
        for epoch in range(n_epochs):
            epoch_loss = 0
            epoch_mi = 0
            
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Create joint and marginal samples
                joint_samples = torch.cat([batch_x, batch_y], dim=-1)
                
                # Create marginal samples by shuffling
                batch_size = batch_y.shape[0]
                random_index = torch.randint(batch_size, (batch_size,)).long().to(self.device)
                y_shuffle = batch_y[random_index]
                marginal_samples = torch.cat([batch_x, y_shuffle], dim=-1)
                
                # Get MI estimate using mi_est method
                mi_estimate, loss = model.mi_est(batch_x, batch_y, lambda_VR=0.1)
                
                # Backward pass - only if loss is a tensor
                if isinstance(loss, torch.Tensor):
                    loss.backward()
                    optimizer.step()
                else:
                    logger.warning(f"Loss is not a tensor: {type(loss)}, value: {loss}")
                
                if isinstance(loss, torch.Tensor):
                    epoch_loss += loss.item()
                else:
                    epoch_loss += loss
                
                if isinstance(mi_estimate, torch.Tensor):
                    epoch_mi += mi_estimate.item()
                else:
                    epoch_mi += mi_estimate
            
            avg_mi = epoch_mi / len(dataloader)
            mi_history.append(avg_mi)
            
            if epoch % 10 == 0:
                if isinstance(epoch_loss, torch.Tensor):
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss:.6f}")
                else:
                    logger.info(f"Epoch {epoch}: MI = {avg_mi:.6f}, Loss = {epoch_loss}")
        
        training_time = time.time() - start_time
        
        # Final evaluation
        model.eval()
        with torch.no_grad():
            final_mi = mi_history[-1] if mi_history else 0.0
        
        return {
            'type': 'R_MINE_VAR_v3',
            'final_mi': final_mi,
            'mi_history': mi_history,
            'training_time': training_time,
            'n_epochs': n_epochs,
            'beta_values': beta_values,
            'model': model
        }
    
    def compare_all(self, x_samples: torch.Tensor, y_samples: torch.Tensor, 
                   n_epochs: int = 50, hidden_size: int = 64,
                   beta_values: List[float] = [0.1, 0.5, 1.0]) -> Dict:
        """Compare all Rényi MINE variants."""
        logger.info("Starting comparison of all Rényi MINE variants...")
        
        results = {}
        
        # Test each variant
        results['v1'] = self.test_renyi_mine_v1(x_samples, y_samples, n_epochs, hidden_size, beta_values)
        results['v2'] = self.test_renyi_mine_v2(x_samples, y_samples, n_epochs, hidden_size, beta_values)
        results['v3'] = self.test_renyi_mine_v3(x_samples, y_samples, n_epochs, hidden_size, beta_values)
        
        self.results = results
        return results
    
    def plot_comparison(self, save_path: str = "renyi_mine_comparison.png"):
        """Plot comparison results."""
        if not self.results:
            logger.warning("No results to plot. Run compare_all() first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Final MI estimates
        types = [self.results[key]['type'] for key in self.results.keys()]
        final_mis = [self.results[key]['final_mi'] for key in self.results.keys()]
        
        axes[0, 0].bar(types, final_mis, color=['skyblue', 'lightgreen', 'lightcoral'])
        axes[0, 0].set_title('Final MI Estimates')
        axes[0, 0].set_ylabel('Mutual Information')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Training time
        training_times = [self.results[key]['training_time'] for key in self.results.keys()]
        
        axes[0, 1].bar(types, training_times, color=['skyblue', 'lightgreen', 'lightcoral'])
        axes[0, 1].set_title('Training Time')
        axes[0, 1].set_ylabel('Time (seconds)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: MI convergence curves
        for key, result in self.results.items():
            axes[1, 0].plot(result['mi_history'], label=result['type'], marker='o', markersize=3)
        axes[1, 0].set_title('MI Convergence Curves')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Mutual Information')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Summary statistics
        summary_data = []
        for key, result in self.results.items():
            summary_data.append({
                'Model': result['type'],
                'Final MI': result['final_mi'],
                'Training Time': result['training_time'],
                'Convergence': np.std(result['mi_history'][-10:]) if len(result['mi_history']) >= 10 else np.std(result['mi_history'])
            })
        
        # Create summary table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        table_data = []
        for data in summary_data:
            table_data.append([
                data['Model'],
                f"{data['Final MI']:.6f}",
                f"{data['Training Time']:.2f}s",
                f"{data['Convergence']:.6f}"
            ])
        
        table = axes[1, 1].table(
            cellText=table_data,
            colLabels=['Model', 'Final MI', 'Training Time', 'Convergence Std'],
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        axes[1, 1].set_title('Summary Statistics')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info(f"Comparison plot saved to: {save_path}")
    
    def print_summary(self):
        """Print summary of comparison results."""
        if not self.results:
            logger.warning("No results to summarize. Run compare_all() first.")
            return
        
        print("\n" + "="*80)
        print("RÉNYI MINE COMPARISON SUMMARY")
        print("="*80)
        
        for key, result in self.results.items():
            print(f"\n{result['type']}:")
            print(f"  Final MI: {result['final_mi']:.6f}")
            print(f"  Training Time: {result['training_time']:.2f} seconds")
            print(f"  Epochs: {result['n_epochs']}")
            print(f"  Beta Values: {result['beta_values']}")
            
            # Calculate convergence stability
            if len(result['mi_history']) >= 10:
                convergence_std = np.std(result['mi_history'][-10:])
                print(f"  Convergence Stability (last 10 epochs std): {convergence_std:.6f}")
        
        print("\n" + "="*80)


def main():
    """Main function to run the comparison."""
    parser = argparse.ArgumentParser(description="Compare Rényi MINE estimators")
    parser.add_argument("--dataset", type=str, default="synthetic", 
                       choices=["synthetic", "mnli", "sst2", "corona", "expresso", "prosody", "timbre_opposite"],
                       help="Dataset to use for testing")
    parser.add_argument("--n_epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--hidden_size", type=int, default=64, help="Hidden layer size")
    parser.add_argument("--beta_values", type=str, default="0.1,0.5,1.0", 
                       help="Comma-separated beta values for Rényi divergence")
    parser.add_argument("--data_loc", type=str, default="data/processed", 
                       help="Path to data directory")
    parser.add_argument("--save_plot", type=str, default="renyi_mine_comparison.png",
                       help="Path to save comparison plot")
    
    args = parser.parse_args()
    
    # Parse beta values
    beta_values = [float(x.strip()) for x in args.beta_values.split(',')]
    
    # Create comparison instance
    comparison = RenyiMINEComparison()
    
    # Load data
    if args.dataset == "synthetic":
        logger.info("Using synthetic data...")
        x_samples, y_samples = comparison.create_test_data(n_samples=1000, x_dim=128, y_dim=1)
    else:
        logger.info(f"Loading {args.dataset} dataset...")
        try:
            x_samples, y_samples, _ = comparison.load_real_data(args.dataset, args.data_loc)
            # Use only first 1000 samples for faster testing
            x_samples = x_samples[:1000]
            y_samples = y_samples[:1000]
        except Exception as e:
            logger.error(f"Failed to load dataset {args.dataset}: {e}")
            logger.info("Falling back to synthetic data...")
            x_samples, y_samples = comparison.create_test_data(n_samples=1000, x_dim=128, y_dim=1)
    
    logger.info(f"Data shape: X={x_samples.shape}, Y={y_samples.shape}")
    
    # Run comparison
    results = comparison.compare_all(
        x_samples, y_samples, 
        n_epochs=args.n_epochs, 
        hidden_size=args.hidden_size,
        beta_values=beta_values
    )
    
    # Print summary
    comparison.print_summary()
    
    # Plot results
    comparison.plot_comparison(args.save_plot)
    
    logger.info("Comparison completed!")


if __name__ == "__main__":
    main()
