#!/usr/bin/env python3
"""
Script to compare results between Expresso and MNLI datasets.
"""

import json
from pathlib import Path
import pandas as pd


def load_experiment_stats(exp_dir: Path) -> dict:
    """Load statistics from an experiment directory."""
    stats_path = exp_dir / "training_statistics.json"
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            return json.load(f)
    return None


def main():
    """Compare Expresso and MNLI results."""
    exp_dir = Path("exps/training")
    
    # Find experiment directories
    exp_dirs = [d for d in exp_dir.iterdir() if d.is_dir()]
    
    # Look for Expresso and MNLI experiments
    expresso_exps = []
    mnli_exps = []
    
    for exp in exp_dirs:
        log_path = exp / "wavshape.log"
        if log_path.exists():
            with open(log_path, 'r') as f:
                content = f.read()
                if "Loading Expresso dataset" in content:
                    expresso_exps.append(exp)
                elif "Loading MNLI dataset" in content:
                    mnli_exps.append(exp)
    
    print("=" * 80)
    print("DATASET COMPARISON: EXPRESSO vs MNLI")
    print("=" * 80)
    print()
    
    # Expresso results
    if expresso_exps:
        latest_expresso = max(expresso_exps, key=lambda x: x.name)
        expresso_stats = load_experiment_stats(latest_expresso)
        
        print("EXPRESSO DATASET RESULTS:")
        print(f"  Experiment: {latest_expresso.name}")
        if expresso_stats:
            print(f"  Final Utility MI: {expresso_stats['final_utility_mi']:.4f}")
            print(f"  Final Privacy MI: {expresso_stats['final_privacy_mi']:.4f}")
            print(f"  Best Utility MI: {expresso_stats['best_utility_mi']:.4f} (Epoch {expresso_stats['best_utility_epoch']})")
            print(f"  Best Privacy MI: {expresso_stats['best_privacy_mi']:.4f} (Epoch {expresso_stats['best_privacy_epoch']})")
            print(f"  Mean Trade-off Ratio: {expresso_stats['mean_trade_off_ratio']:.4f}")
        print()
    
    # MNLI results
    if mnli_exps:
        latest_mnli = max(mnli_exps, key=lambda x: x.name)
        mnli_stats = load_experiment_stats(latest_mnli)
        
        print("MNLI DATASET RESULTS:")
        print(f"  Experiment: {latest_mnli.name}")
        if mnli_stats:
            print(f"  Final Utility MI: {mnli_stats['final_utility_mi']:.4f}")
            print(f"  Final Privacy MI: {mnli_stats['final_privacy_mi']:.4f}")
            print(f"  Best Utility MI: {mnli_stats['best_utility_mi']:.4f} (Epoch {mnli_stats['best_utility_epoch']})")
            print(f"  Best Privacy MI: {mnli_stats['best_privacy_mi']:.4f} (Epoch {mnli_stats['best_privacy_epoch']})")
            print(f"  Mean Trade-off Ratio: {mnli_stats['mean_trade_off_ratio']:.4f}")
        print()
    
    # Comparison
    if expresso_stats and mnli_stats:
        print("COMPARISON:")
        print(f"  Expresso Utility MI: {expresso_stats['final_utility_mi']:.4f} vs MNLI: {mnli_stats['final_utility_mi']:.4f}")
        print(f"  Expresso Privacy MI: {expresso_stats['final_privacy_mi']:.4f} vs MNLI: {mnli_stats['final_privacy_mi']:.4f}")
        print(f"  Expresso Trade-off: {expresso_stats['mean_trade_off_ratio']:.4f} vs MNLI: {mnli_stats['mean_trade_off_ratio']:.4f}")
        
        # Calculate relative performance
        utility_ratio = expresso_stats['final_utility_mi'] / mnli_stats['final_utility_mi']
        privacy_ratio = expresso_stats['final_privacy_mi'] / mnli_stats['final_privacy_mi']
        trade_off_ratio = expresso_stats['mean_trade_off_ratio'] / mnli_stats['mean_trade_off_ratio']
        
        print()
        print("RELATIVE PERFORMANCE (Expresso/MNLI):")
        print(f"  Utility MI Ratio: {utility_ratio:.4f}")
        print(f"  Privacy MI Ratio: {privacy_ratio:.4f}")
        print(f"  Trade-off Ratio: {trade_off_ratio:.4f}")
        
        if utility_ratio > 1:
            print("  → Expresso has better utility preservation")
        else:
            print("  → MNLI has better utility preservation")
            
        if privacy_ratio < 1:
            print("  → Expresso has better privacy protection")
        else:
            print("  → MNLI has better privacy protection")
            
        if trade_off_ratio > 1:
            print("  → Expresso has better utility-privacy trade-off")
        else:
            print("  → MNLI has better utility-privacy trade-off")
    
    print("=" * 80)


if __name__ == "__main__":
    main() 