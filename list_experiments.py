#!/usr/bin/env python3
"""
Script to list available experiments for evaluation.
"""

from pathlib import Path
import json
from datetime import datetime

def list_experiments(experiments_dir: str = "exps/training"):
    """List all available experiments."""
    exp_dir = Path(experiments_dir)
    
    if not exp_dir.exists():
        print(f"❌ Experiments directory not found: {exp_dir}")
        return
    
    print(f"🔍 Scanning experiments in: {exp_dir}")
    print("="*60)
    
    experiments = []
    
    for exp_path in exp_dir.iterdir():
        if exp_path.is_dir() and exp_path.name != "__pycache__":
            # Check if it's a valid experiment directory
            encoder_weights_dir = exp_path / "encoder_weights"
            config_file = exp_path / ".hydra" / "config.yaml"
            
            if encoder_weights_dir.exists() and config_file.exists():
                # Count encoder weight files
                weight_files = list(encoder_weights_dir.glob("model_*.pt"))
                latest_epoch = None
                if weight_files:
                    latest_epoch = max([int(f.stem.split("_")[-1]) for f in weight_files])
                
                # Get experiment date
                try:
                    exp_date = datetime.strptime(exp_path.name, "%Y-%m-%d_%H-%M-%S")
                    date_str = exp_date.strftime("%Y-%m-%d %H:%M:%S")
                except:
                    date_str = exp_path.name
                
                experiments.append({
                    'path': exp_path,
                    'name': exp_path.name,
                    'date': date_str,
                    'epochs': latest_epoch,
                    'weight_count': len(weight_files)
                })
    
    if not experiments:
        print("❌ No valid experiments found!")
        return
    
    # Sort by date (newest first)
    experiments.sort(key=lambda x: x['date'], reverse=True)
    
    print(f"📊 Found {len(experiments)} experiments:\n")
    
    for i, exp in enumerate(experiments, 1):
        status = "✅" if exp['epochs'] else "⚠️"
        print(f"{i:2d}. {status} {exp['name']}")
        print(f"    📅 {exp['date']}")
        print(f"    🎯 Epochs: {exp['epochs'] or 'N/A'}")
        print(f"    💾 Weights: {exp['weight_count']} files")
        print(f"    📁 Path: {exp['path']}")
        print()
    
    print("="*60)
    print("💡 To evaluate an experiment, use:")
    print(f"   python quick_evaluate.py --experiment_dir exps/training/EXPERIMENT_NAME")
    print(f"   python evaluate_results.py --experiment_dir exps/training/EXPERIMENT_NAME")

def get_experiment_info(experiment_path: str):
    """Get detailed information about a specific experiment."""
    exp_path = Path(experiment_path)
    
    if not exp_path.exists():
        print(f"❌ Experiment not found: {exp_path}")
        return
    
    print(f"📋 Experiment Information: {exp_path.name}")
    print("="*50)
    
    # Check encoder weights
    encoder_weights_dir = exp_path / "encoder_weights"
    if encoder_weights_dir.exists():
        weight_files = list(encoder_weights_dir.glob("model_*.pt"))
        if weight_files:
            epochs = [int(f.stem.split("_")[-1]) for f in weight_files]
            print(f"🎯 Training completed: {len(weight_files)} epochs")
            print(f"   Latest epoch: {max(epochs)}")
            print(f"   Epochs: {min(epochs)} - {max(epochs)}")
        else:
            print("⚠️  No encoder weights found")
    else:
        print("❌ Encoder weights directory not found")
    
    # Check config
    config_file = exp_path / ".hydra" / "config.yaml"
    if config_file.exists():
        print(f"⚙️  Configuration: {config_file}")
    else:
        print("⚠️  Configuration file not found")
    
    # Check logs
    tb_logs = list(exp_path.glob("**/MINE_logs"))
    if tb_logs:
        print(f"📊 TensorBoard logs: {len(tb_logs)} directories")
    
    # Check evaluation results
    eval_results = exp_path / "quick_evaluation_results.txt"
    if eval_results.exists():
        print(f"📈 Evaluation results: {eval_results}")
    else:
        print("📈 No evaluation results found (run quick_evaluate.py)")

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="List WavShape experiments")
    parser.add_argument("--experiments_dir", type=str, default="exps/training",
                       help="Directory containing experiments")
    parser.add_argument("--experiment", type=str,
                       help="Get detailed info about specific experiment")
    
    args = parser.parse_args()
    
    if args.experiment:
        get_experiment_info(args.experiment)
    else:
        list_experiments(args.experiments_dir)

if __name__ == "__main__":
    main() 