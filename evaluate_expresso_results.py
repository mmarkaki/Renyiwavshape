#!/usr/bin/env python3
"""
Evaluation script for Expresso dataset results from wavshape training.
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple


def parse_log_file(log_path: Path) -> Dict[str, List[float]]:
    """
    Parse the wavshape log file to extract training metrics.
    
    Args:
        log_path: Path to the wavshape.log file
        
    Returns:
        Dictionary containing lists of metrics for each epoch
    """
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Extract epoch numbers and metrics
    epoch_pattern = r'====> Epoch: (\d+) Utility MI I\(T\(x\); L\(x\)\): ([\d.]+)'
    privacy_pattern = r'====> Epoch: (\d+) Privacy MI I\(T\(x\); S\(x\)\): ([\d.]+)'
    loss_pattern = r'====> Epoch: (\d+) Loss: ([\d.-]+)'
    
    epochs = []
    utility_mi = []
    privacy_mi = []
    losses = []
    
    # Extract utility MI
    utility_matches = re.findall(epoch_pattern, content)
    for epoch, mi in utility_matches:
        epochs.append(int(epoch))
        utility_mi.append(float(mi))
    
    # Extract privacy MI
    privacy_matches = re.findall(privacy_pattern, content)
    for epoch, mi in privacy_matches:
        privacy_mi.append(float(mi))
    
    # Extract losses
    loss_matches = re.findall(loss_pattern, content)
    for epoch, loss in loss_matches:
        losses.append(float(loss))
    
    return {
        'epoch': epochs,
        'utility_mi': utility_mi,
        'privacy_mi': privacy_mi,
        'loss': losses
    }


def create_training_plots(results: Dict[str, List[float]], save_path: Path = None):
    """
    Create comprehensive training plots.
    
    Args:
        results: Dictionary containing training metrics
        save_path: Path to save the plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Expresso Dataset - Wavshape Training Results', fontsize=16, fontweight='bold')
    
    epochs = results['epoch']
    utility_mi = results['utility_mi']
    privacy_mi = results['privacy_mi']
    losses = results['loss']
    
    # Plot 1: Utility MI over epochs
    axes[0, 0].plot(epochs, utility_mi, 'b-', linewidth=2, label='Utility MI')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Mutual Information')
    axes[0, 0].set_title('Utility MI: I(T(x); L(x)) - Speaker Information')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Privacy MI over epochs
    axes[0, 1].plot(epochs, privacy_mi, 'r-', linewidth=2, label='Privacy MI')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Mutual Information')
    axes[0, 1].set_title('Privacy MI: I(T(x); S(x)) - Emotion Information')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot 3: Loss over epochs
    axes[1, 0].plot(epochs, losses, 'g-', linewidth=2, label='Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss Value')
    axes[1, 0].set_title('Training Loss: -Utility + β×Privacy')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Plot 4: Utility vs Privacy MI
    axes[1, 1].scatter(privacy_mi, utility_mi, c=epochs, cmap='viridis', alpha=0.7)
    axes[1, 1].set_xlabel('Privacy MI: I(T(x); S(x))')
    axes[1, 1].set_ylabel('Utility MI: I(T(x); L(x))')
    axes[1, 1].set_title('Utility vs Privacy MI Trade-off')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add colorbar for epochs
    scatter = axes[1, 1].scatter(privacy_mi, utility_mi, c=epochs, cmap='viridis', alpha=0.7)
    cbar = plt.colorbar(scatter, ax=axes[1, 1])
    cbar.set_label('Epoch')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training plots saved to: {save_path}")
    
    plt.show()


def calculate_statistics(results: Dict[str, List[float]]) -> Dict[str, float]:
    """
    Calculate summary statistics for the training results.
    
    Args:
        results: Dictionary containing training metrics
        
    Returns:
        Dictionary containing summary statistics
    """
    utility_mi = np.array(results['utility_mi'])
    privacy_mi = np.array(results['privacy_mi'])
    losses = np.array(results['loss'])
    
    # Find best epoch (highest utility MI)
    best_epoch_idx = np.argmax(utility_mi)
    best_epoch = results['epoch'][best_epoch_idx]
    
    # Find epoch with best privacy (lowest privacy MI)
    best_privacy_idx = np.argmin(privacy_mi)
    best_privacy_epoch = results['epoch'][best_privacy_idx]
    
    # Calculate trade-off ratio
    trade_off_ratio = utility_mi / (privacy_mi + 1e-8)  # Avoid division by zero
    
    stats = {
        'final_utility_mi': utility_mi[-1],
        'final_privacy_mi': privacy_mi[-1],
        'final_loss': losses[-1],
        'best_utility_mi': utility_mi[best_epoch_idx],
        'best_utility_epoch': best_epoch,
        'best_privacy_mi': privacy_mi[best_privacy_idx],
        'best_privacy_epoch': best_privacy_epoch,
        'mean_utility_mi': np.mean(utility_mi),
        'mean_privacy_mi': np.mean(privacy_mi),
        'std_utility_mi': np.std(utility_mi),
        'std_privacy_mi': np.std(privacy_mi),
        'max_trade_off_ratio': np.max(trade_off_ratio),
        'min_trade_off_ratio': np.min(trade_off_ratio),
        'mean_trade_off_ratio': np.mean(trade_off_ratio),
        'total_epochs': len(results['epoch'])
    }
    
    return stats


def print_summary_report(stats: Dict[str, float], results: Dict[str, List[float]]):
    """
    Print a comprehensive summary report.
    
    Args:
        stats: Summary statistics
        results: Training results
    """
    print("=" * 80)
    print("EXPRESSO DATASET - WAVSHAPE TRAINING RESULTS SUMMARY")
    print("=" * 80)
    print()
    
    print("DATASET CONFIGURATION:")
    print(f"  • Public Label (L): Speaker identity")
    print(f"  • Private Label (S): Emotion (confused, default, happy)")
    print(f"  • Total Training Epochs: {stats['total_epochs']}")
    print()
    
    print("FINAL RESULTS (Last Epoch):")
    print(f"  • Utility MI I(T(x); L(x)): {stats['final_utility_mi']:.4f}")
    print(f"  • Privacy MI I(T(x); S(x)): {stats['final_privacy_mi']:.4f}")
    print(f"  • Training Loss: {stats['final_loss']:.4f}")
    print()
    
    print("BEST PERFORMANCE:")
    print(f"  • Best Utility MI: {stats['best_utility_mi']:.4f} (Epoch {stats['best_utility_epoch']})")
    print(f"  • Best Privacy (Lowest MI): {stats['best_privacy_mi']:.4f} (Epoch {stats['best_privacy_epoch']})")
    print()
    
    print("STATISTICAL SUMMARY:")
    print(f"  • Mean Utility MI: {stats['mean_utility_mi']:.4f} ± {stats['std_utility_mi']:.4f}")
    print(f"  • Mean Privacy MI: {stats['mean_privacy_mi']:.4f} ± {stats['std_privacy_mi']:.4f}")
    print(f"  • Mean Trade-off Ratio (Utility/Privacy): {stats['mean_trade_off_ratio']:.4f}")
    print(f"  • Max Trade-off Ratio: {stats['max_trade_off_ratio']:.4f}")
    print(f"  • Min Trade-off Ratio: {stats['min_trade_off_ratio']:.4f}")
    print()
    
    print("INTERPRETATION:")
    print("  • Higher Utility MI = Better preservation of speaker identity")
    print("  • Lower Privacy MI = Better protection of emotion information")
    print("  • Higher Trade-off Ratio = Better utility-privacy balance")
    print()
    
    # Calculate improvement
    initial_utility = results['utility_mi'][0]
    final_utility = results['utility_mi'][-1]
    utility_improvement = ((final_utility - initial_utility) / initial_utility) * 100
    
    initial_privacy = results['privacy_mi'][0]
    final_privacy = results['privacy_mi'][-1]
    privacy_improvement = ((initial_privacy - final_privacy) / initial_privacy) * 100
    
    print("IMPROVEMENT OVER TRAINING:")
    print(f"  • Utility MI Improvement: {utility_improvement:.2f}%")
    print(f"  • Privacy Protection Improvement: {privacy_improvement:.2f}%")
    print("=" * 80)


def main():
    """Main evaluation function."""
    # Find the most recent experiment
    exp_dir = Path("exps/training")
    if not exp_dir.exists():
        print("No experiments found!")
        return
    
    # Get the most recent experiment directory
    exp_dirs = [d for d in exp_dir.iterdir() if d.is_dir()]
    if not exp_dirs:
        print("No experiment directories found!")
        return
    
    latest_exp = max(exp_dirs, key=lambda x: x.name)
    log_path = latest_exp / "wavshape.log"
    
    if not log_path.exists():
        print(f"Log file not found: {log_path}")
        return
    
    print(f"Evaluating results from: {latest_exp.name}")
    print(f"Log file: {log_path}")
    print()
    
    # Parse the log file
    results = parse_log_file(log_path)
    
    if not results['epoch']:
        print("No training data found in log file!")
        return
    
    # Calculate statistics
    stats = calculate_statistics(results)
    
    # Print summary report
    print_summary_report(stats, results)
    
    # Create plots
    plots_path = latest_exp / "training_analysis.png"
    create_training_plots(results, plots_path)
    
    # Save results to CSV
    df = pd.DataFrame(results)
    csv_path = latest_exp / "training_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Detailed results saved to: {csv_path}")
    
    # Save statistics to JSON
    import json
    stats_path = latest_exp / "training_statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to: {stats_path}")


if __name__ == "__main__":
    main() 