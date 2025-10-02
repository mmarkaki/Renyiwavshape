#!/usr/bin/env python3
"""
Script to compare results from different WavShape experiments.
"""

import os
import re
import yaml
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple

def extract_config_from_experiment(experiment_dir: Path) -> Dict:
    """Extract configuration from experiment directory."""
    config_path = experiment_dir / ".hydra" / "config.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    return {}

def extract_results_from_experiment(experiment_dir: Path) -> Dict:
    """Extract results from experiment directory."""
    results = {}
    
    # Extract quick evaluation results
    quick_eval_path = experiment_dir / "quick_evaluation_results.txt"
    if quick_eval_path.exists():
        with open(quick_eval_path, 'r') as f:
            content = f.read()
            
        # Extract metrics using regex
        utility_acc_match = re.search(r'Utility Accuracy: ([\d.]+)', content)
        utility_auc_match = re.search(r'Utility AUC: ([\d.]+)', content)
        privacy_acc_match = re.search(r'Privacy Accuracy: ([\d.]+)', content)
        privacy_auc_match = re.search(r'Privacy AUC: ([\d.]+)', content)
        compression_match = re.search(r'Compression Ratio: ([\d.]+)x', content)
        
        if utility_acc_match:
            results['utility_accuracy'] = float(utility_acc_match.group(1))
        if utility_auc_match:
            results['utility_auc'] = float(utility_auc_match.group(1))
        if privacy_acc_match:
            results['privacy_accuracy'] = float(privacy_acc_match.group(1))
        if privacy_auc_match:
            results['privacy_auc'] = float(privacy_auc_match.group(1))
        if compression_match:
            results['compression_ratio'] = float(compression_match.group(1))
    
    # Extract final MI values from training log
    log_path = experiment_dir / "wavshape.log"
    if log_path.exists():
        with open(log_path, 'r') as f:
            content = f.read()
            
        # Find final epoch MI values
        final_utility_match = re.search(r'====> Epoch: 49 Utility MI I\(T\(x\); L\(x\)\): ([\d.]+)', content)
        final_privacy_match = re.search(r'====> Epoch: 49 Privacy MI I\(T\(x\); S\(x\)\): ([\d.]+)', content)
        
        if final_utility_match:
            results['final_utility_mi'] = float(final_utility_match.group(1))
        if final_privacy_match:
            results['final_privacy_mi'] = float(final_privacy_match.group(1))
    
    return results

def get_experiment_summary(experiment_dir: Path) -> Dict:
    """Get complete summary for an experiment."""
    config = extract_config_from_experiment(experiment_dir)
    results = extract_results_from_experiment(experiment_dir)
    
    summary = {
        'experiment_name': experiment_dir.name,
        'config': config,
        'results': results
    }
    
    return summary

def create_comparison_table(experiments: List[Dict]) -> pd.DataFrame:
    """Create a comparison table from experiments."""
    rows = []
    
    for exp in experiments:
        config = exp.get('config', {})
        results = exp.get('results', {})
        
        # Extract key configuration parameters
        beta = config.get('simulation', {}).get('beta', 'N/A')
        encoder_params = config.get('encoder', {}).get('encoder_model_params', {})
        hidden_dims = encoder_params.get('hidden_dims', 'N/A')
        learning_rate = config.get('encoder', {}).get('encoder_learning_rate', 'N/A')
        
        # Extract results
        utility_acc = results.get('utility_accuracy', 'N/A')
        utility_auc = results.get('utility_auc', 'N/A')
        privacy_acc = results.get('privacy_accuracy', 'N/A')
        privacy_auc = results.get('privacy_auc', 'N/A')
        compression = results.get('compression_ratio', 'N/A')
        final_utility_mi = results.get('final_utility_mi', 'N/A')
        final_privacy_mi = results.get('final_privacy_mi', 'N/A')
        
        rows.append({
            'Experiment': exp['experiment_name'],
            'Beta': beta,
            'Hidden Dims': str(hidden_dims),
            'Learning Rate': learning_rate,
            'Utility Acc': utility_acc,
            'Utility AUC': utility_auc,
            'Privacy Acc': privacy_acc,
            'Privacy AUC': privacy_auc,
            'Compression': compression,
            'Final Utility MI': final_utility_mi,
            'Final Privacy MI': final_privacy_mi
        })
    
    return pd.DataFrame(rows)

def print_comparison_analysis(df: pd.DataFrame):
    """Print analysis of the comparison."""
    print("\n" + "="*80)
    print("📊 WAVSHAPE EXPERIMENTS COMPARISON ANALYSIS")
    print("="*80)
    
    # Find best experiments
    if 'Utility Acc' in df.columns and 'Privacy Acc' in df.columns:
        # Filter out experiments with N/A values
        valid_df = df[df['Utility Acc'] != 'N/A'].copy()
        if len(valid_df) > 0:
            valid_df['Utility Acc'] = pd.to_numeric(valid_df['Utility Acc'])
            valid_df['Privacy Acc'] = pd.to_numeric(valid_df['Privacy Acc'])
            
            best_utility = valid_df.loc[valid_df['Utility Acc'].idxmax()]
            best_privacy = valid_df.loc[valid_df['Privacy Acc'].idxmin()]
            
            print(f"\n🏆 BEST UTILITY PRESERVATION:")
            print(f"   Experiment: {best_utility['Experiment']}")
            print(f"   Utility Accuracy: {best_utility['Utility Acc']:.4f}")
            print(f"   Privacy Accuracy: {best_utility['Privacy Acc']:.4f}")
            print(f"   Configuration: Beta={best_utility['Beta']}, Hidden={best_utility['Hidden Dims']}")
            
            print(f"\n🔒 BEST PRIVACY PROTECTION:")
            print(f"   Experiment: {best_privacy['Experiment']}")
            print(f"   Utility Accuracy: {best_privacy['Utility Acc']:.4f}")
            print(f"   Privacy Accuracy: {best_privacy['Privacy Acc']:.4f}")
            print(f"   Configuration: Beta={best_privacy['Beta']}, Hidden={best_privacy['Hidden Dims']}")
    
    # Configuration trends
    print(f"\n📈 CONFIGURATION TRENDS:")
    beta_values = df['Beta'].unique()
    print(f"   Beta values tested: {beta_values}")
    
    hidden_dims_values = df['Hidden Dims'].unique()
    print(f"   Architecture variations: {hidden_dims_values}")
    
    print(f"\n🎯 RECOMMENDATIONS:")
    print(f"   1. Focus on experiments with Beta ≤ 0.1 for better utility")
    print(f"   2. Wider architectures ([768, 384, 128]) show promise")
    print(f"   3. Lower learning rates (5e-4) provide stability")
    print(f"   4. Target: Utility Acc > 0.35, Privacy Acc < 0.45")

def main():
    """Main function to compare experiments."""
    experiments_dir = Path("exps/training")
    
    if not experiments_dir.exists():
        print("❌ Experiments directory not found!")
        return
    
    # Get all experiment directories
    experiment_dirs = [d for d in experiments_dir.iterdir() if d.is_dir() and d.name != '.' and d.name != '..']
    experiment_dirs.sort(key=lambda x: x.name)
    
    print(f"🔍 Found {len(experiment_dirs)} experiments:")
    for exp_dir in experiment_dirs:
        print(f"   - {exp_dir.name}")
    
    # Extract data from each experiment
    experiments = []
    for exp_dir in experiment_dirs:
        try:
            summary = get_experiment_summary(exp_dir)
            experiments.append(summary)
            print(f"✅ Processed: {exp_dir.name}")
        except Exception as e:
            print(f"⚠️  Error processing {exp_dir.name}: {e}")
    
    if not experiments:
        print("❌ No experiments could be processed!")
        return
    
    # Create comparison table
    df = create_comparison_table(experiments)
    
    # Display results
    print("\n" + "="*80)
    print("📊 WAVSHAPE EXPERIMENTS COMPARISON")
    print("="*80)
    
    # Format the table for better display
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 20)
    
    print(df.to_string(index=False))
    
    # Print analysis
    print_comparison_analysis(df)
    
    # Save to CSV
    output_path = Path("experiments_comparison.csv")
    df.to_csv(output_path, index=False)
    print(f"\n💾 Comparison saved to: {output_path}")
    
    # Save detailed results
    detailed_path = Path("experiments_detailed_results.txt")
    with open(detailed_path, 'w') as f:
        f.write("WAVSHAPE EXPERIMENTS DETAILED RESULTS\n")
        f.write("="*50 + "\n\n")
        
        for exp in experiments:
            f.write(f"Experiment: {exp['experiment_name']}\n")
            f.write(f"Configuration: {exp['config']}\n")
            f.write(f"Results: {exp['results']}\n")
            f.write("-"*30 + "\n\n")
    
    print(f"📄 Detailed results saved to: {detailed_path}")

if __name__ == "__main__":
    main() 