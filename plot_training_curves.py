#!/usr/bin/env python3
"""
Script to plot utility MI and privacy MI curves during training.
This extracts data from TensorBoard logs and creates plots similar to the paper.
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import pandas as pd
from typing import Dict, List, Tuple, Optional

def extract_tensorboard_data(experiment_dir: Path) -> Dict[str, List[Tuple[int, float]]]:
    """
    Extract MI values from TensorBoard logs.
    
    Returns:
        Dictionary with 'utility_mi' and 'privacy_mi' lists of (step, value) tuples
    """
    print(f"📊 Extracting TensorBoard data from: {experiment_dir}")
    
    # Find MINE logs directory
    mine_logs_dir = experiment_dir / "MINE_logs"
    if not mine_logs_dir.exists():
        print(f"❌ MINE_logs directory not found: {mine_logs_dir}")
        return {}
    
    utility_mi_data = []
    privacy_mi_data = []
    
    # Process utility logs
    utility_logs = list(mine_logs_dir.glob("utility_*"))
    for log_dir in utility_logs:
        try:
            ea = EventAccumulator(str(log_dir))
            ea.Reload()
            
            if 'mi' in ea.Tags()['scalars']:
                mi_events = ea.Scalars('mi')
                for event in mi_events:
                    utility_mi_data.append((event.step, event.value))
        except Exception as e:
            print(f"⚠️  Error processing utility log {log_dir}: {e}")
    
    # Process privacy logs
    privacy_logs = list(mine_logs_dir.glob("privacy_*"))
    for log_dir in privacy_logs:
        try:
            ea = EventAccumulator(str(log_dir))
            ea.Reload()
            
            if 'mi' in ea.Tags()['scalars']:
                mi_events = ea.Scalars('mi')
                for event in mi_events:
                    privacy_mi_data.append((event.step, event.value))
        except Exception as e:
            print(f"⚠️  Error processing privacy log {log_dir}: {e}")
    
    # Sort by step
    utility_mi_data.sort(key=lambda x: x[0])
    privacy_mi_data.sort(key=lambda x: x[0])
    
    print(f"   Found {len(utility_mi_data)} utility MI points")
    print(f"   Found {len(privacy_mi_data)} privacy MI points")
    
    return {
        'utility_mi': utility_mi_data,
        'privacy_mi': privacy_mi_data
    }

def extract_epoch_mi_values(experiment_dir: Path) -> Dict[str, List[Tuple[int, float]]]:
    """
    Extract final MI values per epoch from training logs.
    This is more reliable than TensorBoard logs for epoch-level data.
    """
    print(f"📈 Extracting epoch MI values from training logs...")
    
    # Look for training log files
    log_files = list(experiment_dir.glob("*.log"))
    if not log_files:
        # Try to find logs in subdirectories
        log_files = list(experiment_dir.glob("**/*.log"))
    
    utility_mi_epochs = []
    privacy_mi_epochs = []
    
    for log_file in log_files:
        try:
            # Read the entire file as a single string to handle line wrapping
            with open(log_file, 'r') as f:
                content = f.read()
            
            # Use regex to find all epoch MI values
            import re
            
            # Pattern for utility MI: ====> Epoch: X Utility MI I(T(x); L(x)): Y
            utility_pattern = r'====> Epoch: (\d+) Utility MI I\(T\(x\); L\(x\)\): ([\d.]+)'
            utility_matches = re.findall(utility_pattern, content)
            
            # Pattern for privacy MI: ====> Epoch: X Privacy MI I(T(x); S(x)): Y
            privacy_pattern = r'====> Epoch: (\d+) Privacy MI I\(T\(x\); S\(x\)\): ([\d.]+)'
            privacy_matches = re.findall(privacy_pattern, content)
            
            # Convert matches to tuples
            for epoch_str, mi_str in utility_matches:
                try:
                    epoch = int(epoch_str)
                    mi_value = float(mi_str)
                    utility_mi_epochs.append((epoch, mi_value))
                except ValueError:
                    continue
            
            for epoch_str, mi_str in privacy_matches:
                try:
                    epoch = int(epoch_str)
                    mi_value = float(mi_str)
                    privacy_mi_epochs.append((epoch, mi_value))
                except ValueError:
                    continue
                        
        except Exception as e:
            print(f"⚠️  Error processing log file {log_file}: {e}")
    
    # Sort by epoch
    utility_mi_epochs.sort(key=lambda x: x[0])
    privacy_mi_epochs.sort(key=lambda x: x[0])
    
    print(f"   Found {len(utility_mi_epochs)} utility MI epochs")
    print(f"   Found {len(privacy_mi_epochs)} privacy MI epochs")
    
    return {
        'utility_mi_epochs': utility_mi_epochs,
        'privacy_mi_epochs': privacy_mi_epochs
    }

def create_training_curves_plot(data: Dict, save_path: Path, experiment_name: str = ""):
    """Create the training curves plot similar to the paper."""
    print("🎨 Creating training curves plot...")
    
    # Set up the plot style
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Epoch-level MI values (Final Estimates)
    if 'utility_mi_epochs' in data and 'privacy_mi_epochs' in data and data['utility_mi_epochs'] and data['privacy_mi_epochs']:
        epochs_utility = [x[0] for x in data['utility_mi_epochs']]
        mi_utility = [x[1] for x in data['utility_mi_epochs']]
        epochs_privacy = [x[0] for x in data['privacy_mi_epochs']]
        mi_privacy = [x[1] for x in data['privacy_mi_epochs']]
        
        ax1.plot(epochs_utility, mi_utility, color='#1f77b4', linewidth=2.5, 
                label='Utility MI (Final)', marker='o', markersize=4, 
                markeredgecolor='#1f77b4', markerfacecolor='white', markeredgewidth=1.5)
        ax1.plot(epochs_privacy, mi_privacy, color='#d62728', linewidth=2.5, 
                label='Privacy MI (Final)', marker='s', markersize=4,
                markeredgecolor='#d62728', markerfacecolor='white', markeredgewidth=1.5)
        ax1.set_xlabel('Encoder Epoch', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Mutual Information', fontsize=12, fontweight='bold')
        ax1.set_title('Final MI Estimates During Training', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Set axis limits for better visualization
        if mi_utility and mi_privacy:
            all_mi_values = mi_utility + mi_privacy
            y_min = max(0, min(all_mi_values) - 0.1)
            y_max = max(all_mi_values) + 0.1
            ax1.set_ylim(y_min, y_max)
        
        # Add experiment info
        if experiment_name:
            ax1.text(0.02, 0.98, f'Experiment: {experiment_name}', 
                    transform=ax1.transAxes, fontsize=10, 
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Plot 2: MINE Training Process (Step-level)
    if 'utility_mi' in data and 'privacy_mi' in data and data['utility_mi'] and data['privacy_mi']:
        steps_utility = [x[0] for x in data['utility_mi']]
        mi_utility_steps = [x[1] for x in data['utility_mi']]
        steps_privacy = [x[0] for x in data['privacy_mi']]
        mi_privacy_steps = [x[1] for x in data['privacy_mi']]
        
        # Sample data for better visualization (too many points)
        if len(steps_utility) > 1000:
            step_indices = np.linspace(0, len(steps_utility)-1, 1000, dtype=int)
            steps_utility_sampled = [steps_utility[i] for i in step_indices]
            mi_utility_sampled = [mi_utility_steps[i] for i in step_indices]
            steps_privacy_sampled = [steps_privacy[i] for i in step_indices]
            mi_privacy_sampled = [mi_privacy_steps[i] for i in step_indices]
        else:
            steps_utility_sampled = steps_utility
            mi_utility_sampled = mi_utility_steps
            steps_privacy_sampled = steps_privacy
            mi_privacy_sampled = mi_privacy_steps
        
        ax2.plot(steps_utility_sampled, mi_utility_sampled, color='#1f77b4', linewidth=1, 
                label='Utility MI (MINE Training)', alpha=0.6)
        ax2.plot(steps_privacy_sampled, mi_privacy_sampled, color='#d62728', linewidth=1, 
                label='Privacy MI (MINE Training)', alpha=0.6)
        ax2.set_xlabel('MINE Training Step', fontsize=12, fontweight='bold')
        ax2.set_ylabel('MINE Estimate', fontsize=12, fontweight='bold')
        ax2.set_title('MINE Training Process (All Epochs)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Add explanation
        ax2.text(0.02, 0.02, 'Note: Negative values at start are normal\nMINE converges to positive MI estimates', 
                transform=ax2.transAxes, fontsize=9, 
                verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   Plot saved to: {save_path}")
    
    return fig

def create_combined_plot(data: Dict, save_path: Path, experiment_name: str = ""):
    """Create a single combined plot showing both utility and privacy MI."""
    print("🎨 Creating combined MI plot...")
    
    # Set up the plot style for paper-quality figures
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Use epoch data if available, otherwise use step data
    if 'utility_mi_epochs' in data and 'privacy_mi_epochs' in data and data['utility_mi_epochs'] and data['privacy_mi_epochs']:
        epochs_utility = [x[0] for x in data['utility_mi_epochs']]
        mi_utility = [x[1] for x in data['utility_mi_epochs']]
        epochs_privacy = [x[0] for x in data['privacy_mi_epochs']]
        mi_privacy = [x[1] for x in data['privacy_mi_epochs']]
        x_label = 'Encoder Epoch'
        print(f"   Using epoch-level data: {len(epochs_utility)} epochs")
    elif 'utility_mi' in data and 'privacy_mi' in data and data['utility_mi'] and data['privacy_mi']:
        epochs_utility = [x[0] for x in data['utility_mi']]
        mi_utility = [x[1] for x in data['utility_mi']]
        epochs_privacy = [x[0] for x in data['privacy_mi']]
        mi_privacy = [x[1] for x in data['privacy_mi']]
        x_label = 'Training Step'
        print(f"   Using step-level data: {len(epochs_utility)} steps")
    else:
        print("❌ No MI data found!")
        return None
    
    # Plot the curves with better styling
    ax.plot(epochs_utility, mi_utility, color='#1f77b4', linewidth=2.5, 
            label='Utility MI I(T(x); L(x))', marker='o', markersize=4, 
            markeredgecolor='#1f77b4', markerfacecolor='white', markeredgewidth=1.5)
    ax.plot(epochs_privacy, mi_privacy, color='#d62728', linewidth=2.5, 
            label='Privacy MI I(T(x); S(x))', marker='s', markersize=4,
            markeredgecolor='#d62728', markerfacecolor='white', markeredgewidth=1.5)
    
    # Customize the plot
    ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
    ax.set_ylabel('Mutual Information', fontsize=12, fontweight='bold')
    ax.set_title('WavShape Training: Utility vs Privacy MI', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Set axis limits for better visualization
    if mi_utility and mi_privacy:
        all_mi_values = mi_utility + mi_privacy
        y_min = max(0, min(all_mi_values) - 0.1)
        y_max = max(all_mi_values) + 0.1
        ax.set_ylim(y_min, y_max)
    
    # Add experiment info
    if experiment_name:
        ax.text(0.02, 0.98, f'Experiment: {experiment_name}', 
                transform=ax.transAxes, fontsize=10, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Add final values annotation
    if mi_utility and mi_privacy:
        final_utility = mi_utility[-1]
        final_privacy = mi_privacy[-1]
        
        # Add text annotations
        ax.text(0.02, 0.85, f'Final Utility MI: {final_utility:.4f}', 
                transform=ax.transAxes, fontsize=10, color='#1f77b4', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.text(0.02, 0.75, f'Final Privacy MI: {final_privacy:.4f}', 
                transform=ax.transAxes, fontsize=10, color='#d62728', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   Combined plot saved to: {save_path}")
    
    return fig

def analyze_training_curves(data: Dict) -> Dict:
    """Analyze the training curves and provide insights."""
    print("📊 Analyzing training curves...")
    
    analysis = {}
    
    # Analyze epoch-level data
    if 'utility_mi_epochs' in data and 'privacy_mi_epochs' in data:
        utility_mi = [x[1] for x in data['utility_mi_epochs']]
        privacy_mi = [x[1] for x in data['privacy_mi_epochs']]
        
        analysis['epoch_level'] = {
            'final_utility_mi': utility_mi[-1] if utility_mi else None,
            'final_privacy_mi': privacy_mi[-1] if privacy_mi else None,
            'utility_trend': 'increasing' if len(utility_mi) > 1 and utility_mi[-1] > utility_mi[0] else 'decreasing',
            'privacy_trend': 'increasing' if len(privacy_mi) > 1 and privacy_mi[-1] > privacy_mi[0] else 'decreasing',
            'utility_range': (min(utility_mi), max(utility_mi)) if utility_mi else None,
            'privacy_range': (min(privacy_mi), max(privacy_mi)) if privacy_mi else None,
            'num_epochs': len(utility_mi)
        }
    
    # Analyze step-level data
    if 'utility_mi' in data and 'privacy_mi' in data:
        utility_mi_steps = [x[1] for x in data['utility_mi']]
        privacy_mi_steps = [x[1] for x in data['privacy_mi']]
        
        analysis['step_level'] = {
            'final_utility_mi': utility_mi_steps[-1] if utility_mi_steps else None,
            'final_privacy_mi': privacy_mi_steps[-1] if privacy_mi_steps else None,
            'num_steps': len(utility_mi_steps)
        }
    
    return analysis

def print_analysis(analysis: Dict, experiment_name: str = ""):
    """Print the analysis results."""
    print("\n" + "="*60)
    print("📊 TRAINING CURVES ANALYSIS")
    print("="*60)
    
    if experiment_name:
        print(f"Experiment: {experiment_name}")
    
    if 'epoch_level' in analysis:
        epoch_data = analysis['epoch_level']
        print(f"\n🎯 Epoch-Level Analysis (Final MI Estimates):")
        if epoch_data['final_utility_mi'] is not None:
            print(f"   Final Utility MI: {epoch_data['final_utility_mi']:.4f}")
        else:
            print(f"   Final Utility MI: Not available")
        if epoch_data['final_privacy_mi'] is not None:
            print(f"   Final Privacy MI: {epoch_data['final_privacy_mi']:.4f}")
        else:
            print(f"   Final Privacy MI: Not available")
        print(f"   Utility Trend: {epoch_data['utility_trend']}")
        print(f"   Privacy Trend: {epoch_data['privacy_trend']}")
        print(f"   Utility Range: {epoch_data['utility_range']}")
        print(f"   Privacy Range: {epoch_data['privacy_range']}")
        print(f"   Total Epochs: {epoch_data['num_epochs']}")
        
        # Interpretation
        print(f"\n📈 Final Estimates Interpretation:")
        if epoch_data['final_utility_mi'] is not None and epoch_data['final_privacy_mi'] is not None:
            if epoch_data['final_utility_mi'] > 0.3:
                print("   ✅ Good utility preservation")
            else:
                print("   ⚠️  Poor utility preservation")
            
            if epoch_data['final_privacy_mi'] < 0.2:
                print("   ✅ Good privacy protection")
            else:
                print("   ⚠️  Poor privacy protection")
        else:
            print("   📊 Using MINE training data for interpretation")
    
    if 'step_level' in analysis:
        step_data = analysis['step_level']
        print(f"\n🔄 MINE Training Process Analysis:")
        if step_data['final_utility_mi'] is not None:
            print(f"   Final MINE Utility Estimate: {step_data['final_utility_mi']:.4f}")
        else:
            print(f"   Final MINE Utility Estimate: Not available")
        if step_data['final_privacy_mi'] is not None:
            print(f"   Final MINE Privacy Estimate: {step_data['final_privacy_mi']:.4f}")
        else:
            print(f"   Final MINE Privacy Estimate: Not available")
        print(f"   Total MINE Training Steps: {step_data['num_steps']}")
        print(f"   Note: MINE starts with negative estimates and converges to positive values")
        
        # Step-level interpretation
        if step_data['final_utility_mi'] is not None and step_data['final_privacy_mi'] is not None:
            print(f"\n📈 MINE Training Interpretation:")
            if step_data['final_utility_mi'] > 0.3:
                print("   ✅ MINE converged to good utility estimate")
            else:
                print("   ⚠️  MINE may not have converged for utility")
            
            if step_data['final_privacy_mi'] < 0.2:
                print("   ✅ MINE converged to good privacy estimate")
            else:
                print("   ⚠️  MINE may not have converged for privacy")
    
    print("="*60)

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Plot WavShape training curves")
    parser.add_argument("--experiment_dir", type=str, required=True,
                       help="Path to experiment directory")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output directory for plots (default: experiment_dir)")
    parser.add_argument("--combined_only", action="store_true",
                       help="Only create combined plot")
    
    args = parser.parse_args()
    
    experiment_dir = Path(args.experiment_dir)
    if not experiment_dir.exists():
        print(f"❌ Experiment directory not found: {experiment_dir}")
        return
    
    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = experiment_dir
    output_dir.mkdir(exist_ok=True)
    
    # Extract data
    tb_data = extract_tensorboard_data(experiment_dir)
    epoch_data = extract_epoch_mi_values(experiment_dir)
    
    # Combine data
    all_data = {**tb_data, **epoch_data}
    
    if not all_data:
        print("❌ No training data found!")
        return
    
    # Analyze data
    analysis = analyze_training_curves(all_data)
    print_analysis(analysis, experiment_dir.name)
    
    # Create plots
    if not args.combined_only:
        # Create detailed plots
        detailed_plot_path = output_dir / "training_curves_detailed.png"
        create_training_curves_plot(all_data, detailed_plot_path, experiment_dir.name)
    
    # Create combined plot
    combined_plot_path = output_dir / "training_curves_combined.png"
    create_combined_plot(all_data, combined_plot_path, experiment_dir.name)
    
    # Save data for further analysis
    data_path = output_dir / "training_curves_data.pkl"
    import pickle
    with open(data_path, 'wb') as f:
        pickle.dump(all_data, f)
    
    print(f"\n💾 Data saved to: {data_path}")
    print(f"📊 Analysis complete! Check the plots in: {output_dir}")

if __name__ == "__main__":
    main() 