#!/usr/bin/env python3
"""
Simple comparison of MI values from training logs between MINE and Renyi MINE v3.
"""

import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
import argparse


def parse_mine_log(log_file: Path):
    """Parse MINE training log to extract MI values over epochs."""
    epochs = []
    utility_mi = []
    privacy_mi = []
    
    with open(log_file, 'r') as f:
        for line in f:
            # Look for utility MI lines
            if "Utility MI I(T(x); L(x)):" in line:
                # Extract epoch number
                epoch_match = re.search(r'Epoch: (\d+)', line)
                if epoch_match:
                    epoch = int(epoch_match.group(1))
                    # Extract MI value
                    mi_match = re.search(r'Utility MI I\(T\(x\); L\(x\)\): ([\d.-]+)', line)
                    if mi_match:
                        mi_value = float(mi_match.group(1))
                        epochs.append(epoch)
                        utility_mi.append(mi_value)
            
            # Look for privacy MI lines
            elif "Privacy MI I(T(x); S(x)):" in line:
                # Extract MI value
                mi_match = re.search(r'Privacy MI I\(T\(x\); S\(x\)\): ([\d.-]+)', line)
                if mi_match:
                    mi_value = float(mi_match.group(1))
                    privacy_mi.append(mi_value)
    
    # Ensure we have matching lengths
    min_len = min(len(epochs), len(utility_mi), len(privacy_mi))
    return epochs[:min_len], utility_mi[:min_len], privacy_mi[:min_len]


def parse_renyi_log(log_file: Path):
    """Parse Renyi MINE v3 training log to extract MI values over epochs."""
    epochs = []
    utility_mi = []
    privacy_mi = []
    
    with open(log_file, 'r') as f:
        for line in f:
            # Look for utility MI lines with format: ====> Epoch: X Utility MI I(T(x); L(x)): Y
            if "====> Epoch:" in line and "Utility MI I(T(x); L(x)):" in line:
                # Extract epoch number
                epoch_match = re.search(r'====> Epoch: (\d+)', line)
                if epoch_match:
                    epoch = int(epoch_match.group(1))
                    # Extract MI value
                    mi_match = re.search(r'Utility MI I\(T\(x\); L\(x\)\): ([\d.-]+)', line)
                    if mi_match:
                        mi_value = float(mi_match.group(1))
                        epochs.append(epoch)
                        utility_mi.append(mi_value)
            
            # Look for privacy MI lines with format: ====> Epoch: X Privacy MI I(T(x); S(x)): Y
            elif "====> Epoch:" in line and "Privacy MI I(T(x); S(x)):" in line:
                # Extract MI value
                mi_match = re.search(r'Privacy MI I\(T\(x\); S\(x\)\): ([\d.-]+)', line)
                if mi_match:
                    mi_value = float(mi_match.group(1))
                    privacy_mi.append(mi_value)
    
    # Ensure we have matching lengths
    min_len = min(len(epochs), len(utility_mi), len(privacy_mi))
    return epochs[:min_len], utility_mi[:min_len], privacy_mi[:min_len]


def plot_mi_comparison(mine_epochs, mine_utility, mine_privacy, 
                      renyi_epochs, renyi_utility, renyi_privacy, 
                      output_dir: Path):
    """Plot MI values over epochs for both approaches."""
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Utility MI comparison
    axes[0, 0].plot(mine_epochs, mine_utility, 'b-', linewidth=2, marker='o', 
                   markersize=4, label='MINE', alpha=0.8)
    axes[0, 0].plot(renyi_epochs, renyi_utility, 'r-', linewidth=2, marker='s', 
                   markersize=4, label='Renyi MINE v3', alpha=0.8)
    axes[0, 0].set_xlabel('Training Epoch')
    axes[0, 0].set_ylabel('Utility MI: I(T(x); L(x))')
    axes[0, 0].set_title('Utility MI: Gender Classification', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Add final values as annotations
    if mine_utility:
        axes[0, 0].annotate(f'MINE: {mine_utility[-1]:.4f}', 
                           xy=(mine_epochs[-1], mine_utility[-1]), 
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    if renyi_utility:
        axes[0, 0].annotate(f'Renyi: {renyi_utility[-1]:.4f}', 
                           xy=(renyi_epochs[-1], renyi_utility[-1]), 
                           xytext=(10, -20), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Plot 2: Privacy MI comparison
    axes[0, 1].plot(mine_epochs, mine_privacy, 'b-', linewidth=2, marker='o', 
                   markersize=4, label='MINE', alpha=0.8)
    axes[0, 1].plot(renyi_epochs, renyi_privacy, 'r-', linewidth=2, marker='s', 
                   markersize=4, label='Renyi MINE v3', alpha=0.8)
    axes[0, 1].set_xlabel('Training Epoch')
    axes[0, 1].set_ylabel('Privacy MI: I(T(x); S(x))')
    axes[0, 1].set_title('Privacy MI: Age & Accent Classification', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Add final values as annotations
    if mine_privacy:
        axes[0, 1].annotate(f'MINE: {mine_privacy[-1]:.4f}', 
                           xy=(mine_epochs[-1], mine_privacy[-1]), 
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    if renyi_privacy:
        axes[0, 1].annotate(f'Renyi: {renyi_privacy[-1]:.4f}', 
                           xy=(renyi_epochs[-1], renyi_privacy[-1]), 
                           xytext=(10, -20), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Plot 3: Privacy-Utility Trade-off over time
    if mine_utility and mine_privacy:
        mine_tradeoff = [p/u if u > 0 else 0 for p, u in zip(mine_privacy, mine_utility)]
        axes[1, 0].plot(mine_epochs, mine_tradeoff, 'b-', linewidth=2, marker='o', 
                       markersize=4, label='MINE', alpha=0.8)
    
    if renyi_utility and renyi_privacy:
        renyi_tradeoff = [p/u if u > 0 else 0 for p, u in zip(renyi_privacy, renyi_utility)]
        axes[1, 0].plot(renyi_epochs, renyi_tradeoff, 'r-', linewidth=2, marker='s', 
                       markersize=4, label='Renyi MINE v3', alpha=0.8)
    
    axes[1, 0].set_xlabel('Training Epoch')
    axes[1, 0].set_ylabel('Privacy-Utility Trade-off (Privacy MI / Utility MI)')
    axes[1, 0].set_title('Privacy-Utility Trade-off Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Plot 4: Final MI values comparison (bar chart)
    methods = ['MINE', 'Renyi MINE v3']
    utility_values = [mine_utility[-1] if mine_utility else 0, 
                     renyi_utility[-1] if renyi_utility else 0]
    privacy_values = [mine_privacy[-1] if mine_privacy else 0, 
                     renyi_privacy[-1] if renyi_privacy else 0]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = axes[1, 1].bar(x - width/2, utility_values, width, label='Utility MI', 
                          color='green', alpha=0.7)
    bars2 = axes[1, 1].bar(x + width/2, privacy_values, width, label='Privacy MI', 
                          color='red', alpha=0.7)
    
    axes[1, 1].set_ylabel('MI Value')
    axes[1, 1].set_title('Final MI Values Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(methods)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.001, 
                           f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "mi_epochs_comparison_corrected.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "mi_epochs_comparison_corrected.pdf", bbox_inches='tight')
    plt.show()
    
    print("MI epochs comparison plot saved!")
    
    # Print summary
    print("\n" + "="*80)
    print("MUTUAL INFORMATION COMPARISON (FROM TRAINING LOGS)")
    print("="*80)
    print(f"Utility MI (Gender Classification):")
    print(f"  MINE:            {mine_utility[-1]:.4f}")
    print(f"  Renyi MINE v3:   {renyi_utility[-1]:.4f}")
    print()
    print(f"Privacy MI (Age & Accent Classification):")
    print(f"  MINE:            {mine_privacy[-1]:.4f}")
    print(f"  Renyi MINE v3:   {renyi_privacy[-1]:.4f}")
    print()
    print(f"Privacy-Utility Trade-off (Privacy MI / Utility MI):")
    print(f"  MINE:            {mine_privacy[-1]/mine_utility[-1]:.4f}")
    print(f"  Renyi MINE v3:   {renyi_privacy[-1]/renyi_utility[-1]:.4f}")
    print("="*80)
    
    # Analysis
    print("\nANALYSIS:")
    print(f"• MINE achieves {mine_utility[-1]:.4f} utility MI vs Renyi's {renyi_utility[-1]:.4f}")
    print(f"• MINE achieves {mine_privacy[-1]:.4f} privacy MI vs Renyi's {renyi_privacy[-1]:.4f}")
    print(f"• Renyi MINE v3 utility MI is {mine_utility[-1]/renyi_utility[-1]:.1f}x smaller than MINE")
    print(f"• This suggests Renyi MINE v3 is not properly maximizing utility MI")
    print(f"• The Renyi approach may need different hyperparameters or training procedure")


def main():
    parser = argparse.ArgumentParser(description="Plot MI values over epochs for MINE vs Renyi MINE v3")
    parser.add_argument("--mine_log", type=str, 
                       default="exps/training/2025-09-22_16-56-10/train.log",
                       help="Path to MINE training log")
    parser.add_argument("--renyi_log", type=str, 
                       default="exps/training/2025-09-23_17-06-08/train_renyi_proper.log",
                       help="Path to Renyi MINE v3 training log")
    parser.add_argument("--output_dir", type=str, default="comparison_results",
                       help="Output directory for plots")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Parse logs
    print("Parsing MINE training log...")
    mine_epochs, mine_utility, mine_privacy = parse_mine_log(Path(args.mine_log))
    print(f"MINE: {len(mine_epochs)} epochs, Utility MI: {mine_utility[-1]:.4f}, Privacy MI: {mine_privacy[-1]:.4f}")
    
    print("Parsing Renyi MINE v3 training log...")
    renyi_epochs, renyi_utility, renyi_privacy = parse_renyi_log(Path(args.renyi_log))
    print(f"Renyi: {len(renyi_epochs)} epochs, Utility MI: {renyi_utility[-1]:.4f}, Privacy MI: {renyi_privacy[-1]:.4f}")
    
    # Generate plots
    print("Generating MI epochs comparison plots...")
    plot_mi_comparison(mine_epochs, mine_utility, mine_privacy,
                      renyi_epochs, renyi_utility, renyi_privacy,
                      output_dir)
    
    print(f"Plots saved to {output_dir}")


if __name__ == "__main__":
    main()
