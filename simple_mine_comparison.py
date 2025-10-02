#!/usr/bin/env python3
"""
Simple comparison of Original WavShape MINE vs Gradient Penalty MINE
using synthetic data that mimics WavShape training scenarios.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import math
from typing import Dict, List, Tuple

# Import gradient penalty MINE
from mi_estimators_gp import MINE_GP, compute_gradient_penalty


class SimpleMINE(nn.Module):
    """
    Simplified version of the original WavShape MINE for comparison.
    """
    def __init__(self, x_dim, y_dim, hidden_size, alpha=0.01, lam=0.1, C=0):
        super(SimpleMINE, self).__init__()
        self.F_func = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
        self.alpha = alpha
        self.lam = lam
        self.C = C
        self.running_mean = 0
    
    def ema_loss(self, x, running_mean, alpha):
        """Simplified EMA loss computation."""
        t_exp = torch.exp(torch.logsumexp(x, 0) - math.log(x.shape[0])).detach()
        if running_mean == 0:
            running_mean = t_exp
        else:
            running_mean = alpha * t_exp + (1.0 - alpha) * running_mean
        t_log = torch.log(t_exp)
        return t_log, running_mean
    
    def forward(self, x_samples, y_samples):
        """Forward pass with EMA regularization."""
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]
        
        # Joint samples
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # MINE computation
        T_joint = self.F_func(joint_samples)
        T_marginal = self.F_func(marginal_samples)
        
        # EMA-based second term
        second_term, self.running_mean = self.ema_loss(T_marginal, self.running_mean, self.alpha)
        
        # MINE loss with ReMINE regularization
        mi_estimate = T_joint.mean() - second_term
        mine_loss = -mi_estimate + self.lam * (second_term - self.C) ** 2
        
        return mine_loss, mi_estimate
    
    def mi_est(self, x_samples, y_samples, lambda_VR=0.0):
        """Estimate mutual information."""
        loss, mi_estimate = self.forward(x_samples, y_samples)
        return mi_estimate, loss


class MINEComparison:
    """
    Simple comparison between original WavShape MINE and Gradient Penalty MINE.
    """
    
    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
    
    def create_wavshape_like_data(self, n_samples=1000, x_dim=128, y_dim=3, correlation=0.3):
        """
        Create data that mimics WavShape training scenarios.
        """
        # Create embeddings (like from encoder)
        x_samples = torch.randn(n_samples, x_dim, device=self.device)
        
        # Create labels with some correlation to embeddings (simulating real MI)
        y_samples = torch.sum(x_samples[:, :y_dim] * correlation, dim=1, keepdim=True)
        y_samples = y_samples + 0.1 * torch.randn(n_samples, y_dim, device=self.device)
        
        return x_samples, y_samples
    
    def train_model(self, model, x_samples, y_samples, n_epochs=50, lr=1e-3):
        """Train a model and return training history."""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(x_samples, y_samples)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        
        history = {'loss': [], 'mi': [], 'time': []}
        start_time = time.time()
        
        model.train()
        for epoch in range(n_epochs):
            epoch_losses = []
            epoch_mis = []
            
            for batch_x, batch_y in dataloader:
                optimizer.zero_grad()
                
                if hasattr(model, 'mi_est'):
                    # For MINE_GP
                    mi_estimate, loss = model.mi_est(batch_x, batch_y)
                else:
                    # For SimpleMINE
                    loss, mi_estimate = model.forward(batch_x, batch_y)
                
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(loss.item())
                epoch_mis.append(mi_estimate.item())
            
            avg_loss = np.mean(epoch_losses)
            avg_mi = np.mean(epoch_mis)
            elapsed_time = time.time() - start_time
            
            history['loss'].append(avg_loss)
            history['mi'].append(avg_mi)
            history['time'].append(elapsed_time)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch:3d}: Loss={avg_loss:.6f}, MI={avg_mi:.6f}")
        
        return history
    
    def compare_implementations(self, n_samples=1000, n_epochs=50):
        """Compare both MINE implementations."""
        print("="*60)
        print("MINE IMPLEMENTATION COMPARISON")
        print("="*60)
        
        # Create data
        x_samples, y_samples = self.create_wavshape_like_data(n_samples)
        x_dim, y_dim = x_samples.shape[1], y_samples.shape[1]
        hidden_size = 64
        
        print(f"Data: {n_samples} samples, {x_dim}D embeddings, {y_dim}D labels")
        print(f"Training for {n_epochs} epochs")
        print()
        
        results = {}
        
        # Test Original WavShape MINE
        print("🔵 Testing Original WavShape MINE...")
        original_mine = SimpleMINE(x_dim, y_dim, hidden_size, alpha=0.01, lam=0.1, C=0).to(self.device)
        original_history = self.train_model(original_mine, x_samples, y_samples, n_epochs)
        
        results['original'] = {
            'model': original_mine,
            'history': original_history,
            'final_mi': original_history['mi'][-1],
            'final_loss': original_history['loss'][-1],
            'training_time': original_history['time'][-1]
        }
        
        print(f"   Final MI: {results['original']['final_mi']:.6f}")
        print(f"   Final Loss: {results['original']['final_loss']:.6f}")
        print(f"   Training Time: {results['original']['training_time']:.2f}s")
        print()
        
        # Test Gradient Penalty MINE with different lambda_gp values
        lambda_gp_values = [0.0, 1.0, 5.0, 10.0, 20.0]
        results['gradient_penalty'] = {}
        
        for lambda_gp in lambda_gp_values:
            print(f"🔴 Testing Gradient Penalty MINE (λ_gp={lambda_gp})...")
            gp_mine = MINE_GP(x_dim, y_dim, hidden_size, lambda_gp).to(self.device)
            gp_history = self.train_model(gp_mine, x_samples, y_samples, n_epochs)
            
            results['gradient_penalty'][lambda_gp] = {
                'model': gp_mine,
                'history': gp_history,
                'final_mi': gp_history['mi'][-1],
                'final_loss': gp_history['loss'][-1],
                'training_time': gp_history['time'][-1]
            }
            
            print(f"   Final MI: {results['gradient_penalty'][lambda_gp]['final_mi']:.6f}")
            print(f"   Final Loss: {results['gradient_penalty'][lambda_gp]['final_loss']:.6f}")
            print(f"   Training Time: {results['gradient_penalty'][lambda_gp]['training_time']:.2f}s")
            print()
        
        return results
    
    def create_comparison_plots(self, results, save_path="mine_comparison.png"):
        """Create comparison plots."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Training curves - MI
        ax1 = axes[0, 0]
        epochs = range(len(results['original']['history']['mi']))
        
        # Original MINE
        ax1.plot(epochs, results['original']['history']['mi'], 'b-', linewidth=2, label='Original MINE')
        
        # Gradient Penalty MINE
        colors = ['red', 'orange', 'green', 'purple', 'brown']
        for i, lambda_gp in enumerate([0.0, 1.0, 5.0, 10.0, 20.0]):
            gp_mi = results['gradient_penalty'][lambda_gp]['history']['mi']
            ax1.plot(epochs, gp_mi, '--', color=colors[i], linewidth=1.5, 
                    label=f'GP MINE (λ={lambda_gp})')
        
        ax1.set_title('MI Estimation During Training')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Mutual Information')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Training curves - Loss
        ax2 = axes[0, 1]
        ax2.plot(epochs, results['original']['history']['loss'], 'b-', linewidth=2, label='Original MINE')
        
        for i, lambda_gp in enumerate([0.0, 1.0, 5.0, 10.0, 20.0]):
            gp_loss = results['gradient_penalty'][lambda_gp]['history']['loss']
            ax2.plot(epochs, gp_loss, '--', color=colors[i], linewidth=1.5, 
                    label=f'GP MINE (λ={lambda_gp})')
        
        ax2.set_title('Loss During Training')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Final MI comparison
        ax3 = axes[1, 0]
        methods = ['Original', 'GP(0)', 'GP(1)', 'GP(5)', 'GP(10)', 'GP(20)']
        mi_values = [results['original']['final_mi']]
        
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            mi_values.append(results['gradient_penalty'][lambda_gp]['final_mi'])
        
        bars = ax3.bar(methods, mi_values, color=['blue'] + colors)
        ax3.set_title('Final MI Estimates')
        ax3.set_ylabel('Mutual Information')
        ax3.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars, mi_values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.4f}', ha='center', va='bottom', fontsize=8)
        
        # 4. Training time comparison
        ax4 = axes[1, 1]
        time_values = [results['original']['training_time']]
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            time_values.append(results['gradient_penalty'][lambda_gp]['training_time'])
        
        bars = ax4.bar(methods, time_values, color=['blue'] + colors)
        ax4.set_title('Training Time')
        ax4.set_ylabel('Time (seconds)')
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars, time_values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{value:.1f}s', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Comparison plots saved to: {save_path}")
    
    def print_summary(self, results):
        """Print comparison summary."""
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        
        print(f"\n📊 ORIGINAL WAVSHAPE MINE:")
        orig = results['original']
        print(f"   Final MI: {orig['final_mi']:.6f}")
        print(f"   Final Loss: {orig['final_loss']:.6f}")
        print(f"   Training Time: {orig['training_time']:.2f}s")
        
        print(f"\n⚡ GRADIENT PENALTY MINE:")
        for lambda_gp in [0.0, 1.0, 5.0, 10.0, 20.0]:
            gp = results['gradient_penalty'][lambda_gp]
            print(f"   λ_gp = {lambda_gp:4.1f}: MI = {gp['final_mi']:8.6f}, "
                  f"Loss = {gp['final_loss']:8.6f}, Time = {gp['training_time']:6.2f}s")
        
        # Find best GP MINE
        best_lambda = max(results['gradient_penalty'].keys(), 
                         key=lambda x: results['gradient_penalty'][x]['final_mi'])
        best_gp = results['gradient_penalty'][best_lambda]
        
        print(f"\n🎯 KEY FINDINGS:")
        print(f"   • Best GP MINE: λ_gp = {best_lambda}")
        print(f"   • MI Improvement: {best_gp['final_mi'] - orig['final_mi']:+.6f}")
        print(f"   • Time Overhead: {best_gp['training_time'] - orig['training_time']:+.2f}s")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        if best_gp['final_mi'] > orig['final_mi']:
            print(f"   • Gradient Penalty MINE shows better MI estimation")
            print(f"   • Consider using λ_gp = {best_lambda} for optimal performance")
        else:
            print(f"   • Original MINE shows better MI estimation")
            print(f"   • EMA regularization provides sufficient stability")
        
        if best_gp['training_time'] > orig['training_time'] * 1.5:
            print(f"   • Consider computational cost vs. performance trade-off")
            print(f"   • Gradient penalty adds significant training overhead")
        
        print("="*60)


def main():
    """Main function to run the comparison."""
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create comparison instance
    comparison = MINEComparison()
    
    # Run comparison
    results = comparison.compare_implementations(n_samples=1000, n_epochs=50)
    
    # Create plots
    comparison.create_comparison_plots(results)
    
    # Print summary
    comparison.print_summary(results)
    
    return results


if __name__ == "__main__":
    results = main()
