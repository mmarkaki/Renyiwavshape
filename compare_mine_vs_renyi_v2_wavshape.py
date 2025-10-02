#!/usr/bin/env python3
"""
Compare MINE vs Renyi MINE v2 WavShape implementations.
"""

import logging
import os
from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.dual_optimization_encoder import DualOptimizationEncoder
from src.dual_optimization_encoder_renyi_v2 import DualOptimizationEncoderRenyiV2
from src.models import models_to_train
from src.utils.config import load_experiment_params
from src.utils.general import load_dataset, setup_logging, setup_pytorch_backend
from src.utils.config import load_experiment_params
from omegaconf import DictConfig


def setup_deterministic_seeds(seed=42):
    """Set all random seeds for reproducible results."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    logging.info(f"Set deterministic seeds: {seed}")


def train_wavshape_mine(config, device, experiment_dir):
    """Train WavShape with MINE."""
    logging.info("Training WavShape with MINE...")
    
    # Load dataset
    train_dataset, validation_dataset = load_dataset(
        dataset_params=config.dataset_params,
        device=device,
    )
    
    # Create data loader
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )
    
    # Create encoder model
    encoder_model = models_to_train.Encoder(
        **config.encoder_params.encoder_model_params
    )
    
    # Create dual optimization encoder with MINE
    dual_optimization = DualOptimizationEncoder(
        experiment_params=config,
        encoder_model=encoder_model,
        data_loader=train_loader,
        device=device,
        experiment_dir_path=experiment_dir,
    )
    
    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=1,
        include_privacy=True,
        include_utility=True,
        gradient_batch_size=1,
    )
    
    # Save the final encoder model
    final_encoder_path = experiment_dir / "encoder.pt"
    torch.save(encoder_model.state_dict(), final_encoder_path)
    
    return encoder_model, train_dataset


def train_wavshape_renyi_v2(config, device, experiment_dir):
    """Train WavShape with Renyi MINE v2."""
    logging.info("Training WavShape with Renyi MINE v2...")
    
    # Load dataset
    train_dataset, validation_dataset = load_dataset(
        dataset_params=config.dataset_params,
        device=device,
    )
    
    # Create data loader
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )
    
    # Create encoder model
    encoder_model = models_to_train.Encoder(
        **config.encoder_params.encoder_model_params
    )
    
    # Create dual optimization encoder with Renyi MINE v2
    dual_optimization = DualOptimizationEncoderRenyiV2(
        experiment_params=config,
        encoder_model=encoder_model,
        data_loader=train_loader,
        device=device,
        experiment_dir_path=experiment_dir,
    )
    
    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=1,
        include_privacy=True,
        include_utility=True,
        gradient_batch_size=1,
    )
    
    # Save the final encoder model
    final_encoder_path = experiment_dir / "encoder.pt"
    torch.save(encoder_model.state_dict(), final_encoder_path)
    
    return encoder_model, train_dataset


def generate_embeddings(encoder, embeddings, device):
    """Generate compressed embeddings using the trained encoder."""
    encoder.eval()
    with torch.no_grad():
        compressed_embeddings = encoder(embeddings.to(device))
    return compressed_embeddings.cpu().numpy()


def plot_comparison_results(mine_results, renyi_results, output_dir):
    """Plot comparison results between MINE and Renyi MINE v2 WavShape."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: MI values comparison
    mine_mi_values = mine_results['mi_values']
    renyi_mi_values = renyi_results['mi_values']
    
    axes[0, 0].plot(range(len(mine_mi_values)), mine_mi_values, 'b-', linewidth=2, alpha=0.8, label='MINE WavShape')
    axes[0, 0].plot(range(len(renyi_mi_values)), renyi_mi_values, 'r-', linewidth=2, alpha=0.8, label='Renyi MINE v2 WavShape')
    axes[0, 0].set_xlabel('Training Epoch')
    axes[0, 0].set_ylabel('MI Estimate')
    axes[0, 0].set_title('MI Values: MINE vs Renyi MINE v2 WavShape', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Final MI comparison
    methods = ['MINE WavShape', 'Renyi MINE v2 WavShape']
    final_values = [mine_results['final_mi'], renyi_results['final_mi']]
    colors = ['blue', 'red']
    
    bars = axes[0, 1].bar(methods, final_values, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Final MI Estimate')
    axes[0, 1].set_title('Final MI Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, final_values):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Convergence analysis
    if len(mine_mi_values) >= 5:
        mine_growth_last_5 = mine_mi_values[-1] - mine_mi_values[-5]
        renyi_growth_last_5 = renyi_mi_values[-1] - renyi_mi_values[-5]
        
        convergence_data = ['MINE WavShape', 'Renyi MINE v2 WavShape']
        convergence_values = [abs(mine_growth_last_5), abs(renyi_growth_last_5)]
        
        bars2 = axes[1, 0].bar(convergence_data, convergence_values, color=['blue', 'red'], alpha=0.7)
        axes[1, 0].set_ylabel('Growth in Last 5 Epochs')
        axes[1, 0].set_title('Convergence Analysis', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars2, convergence_values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001, 
                    f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Performance summary
    axes[1, 1].text(0.1, 0.8, f"MINE WavShape:", fontsize=14, fontweight='bold')
    axes[1, 1].text(0.1, 0.7, f"  Final MI: {mine_results['final_mi']:.3f}", fontsize=12)
    axes[1, 1].text(0.1, 0.6, f"  Converged: {'Yes' if abs(mine_growth_last_5) < 0.01 else 'No'}", fontsize=12)
    
    axes[1, 1].text(0.1, 0.4, f"Renyi MINE v2 WavShape:", fontsize=14, fontweight='bold')
    axes[1, 1].text(0.1, 0.3, f"  Final MI: {renyi_results['final_mi']:.3f}", fontsize=12)
    axes[1, 1].text(0.1, 0.2, f"  Converged: {'Yes' if abs(renyi_growth_last_5) < 0.01 else 'No'}", fontsize=12)
    
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title('Performance Summary', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / "mine_vs_renyi_v2_wavshape_comparison.png", dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / "mine_vs_renyi_v2_wavshape_comparison.pdf", bbox_inches='tight')
    plt.show()
    
    print("WavShape comparison plot saved!")


def main():
    """Main comparison function."""
    
    # Setup
    setup_pytorch_backend()
    setup_logging("INFO")
    
    # Set deterministic seeds
    setup_deterministic_seeds(42)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path("comparison_results")
    output_dir.mkdir(exist_ok=True)
    
    # Create experiment directories
    mine_experiment_dir = Path("exps/training/mine_wavshape")
    renyi_experiment_dir = Path("exps/training/renyi_v2_wavshape")
    
    mine_experiment_dir.mkdir(parents=True, exist_ok=True)
    renyi_experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Load configuration (we'll use the same config for both)
    from omegaconf import OmegaConf
    config = OmegaConf.load("configs/config_vctk.yaml")
    
    # Add dataset_params to config
    from src.utils.config import VCTKParams
    config.dataset_params = VCTKParams(
        dataset_loc=Path("data/vctk_real_demographics"),
        dataset_name="vctk",
        st_model_name="whisper-base"
    )
    
    # Train MINE WavShape
    logging.info("="*60)
    logging.info("TRAINING MINE WAVSHAPE")
    logging.info("="*60)
    
    mine_encoder, mine_dataset = train_wavshape_mine(config, device, mine_experiment_dir)
    
    # Train Renyi MINE v2 WavShape
    logging.info("="*60)
    logging.info("TRAINING RENYI MINE V2 WAVSHAPE")
    logging.info("="*60)
    
    renyi_encoder, renyi_dataset = train_wavshape_renyi_v2(config, device, renyi_experiment_dir)
    
    # Generate compressed embeddings for comparison
    logging.info("Generating compressed embeddings...")
    
    mine_compressed = generate_embeddings(mine_encoder, mine_dataset.embeddings, device)
    renyi_compressed = generate_embeddings(renyi_encoder, renyi_dataset.embeddings, device)
    
    # Create comparison results
    mine_results = {
        'final_mi': 0.0,  # Placeholder - would need to extract from training logs
        'mi_values': [0.0] * 20,  # Placeholder - would need to extract from training logs
        'compressed_embeddings': mine_compressed
    }
    
    renyi_results = {
        'final_mi': 0.0,  # Placeholder - would need to extract from training logs
        'mi_values': [0.0] * 20,  # Placeholder - would need to extract from training logs
        'compressed_embeddings': renyi_compressed
    }
    
    # Generate comparison plots
    plot_comparison_results(mine_results, renyi_results, output_dir)
    
    logging.info("WavShape comparison completed!")
    logging.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
