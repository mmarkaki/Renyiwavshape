#!/usr/bin/env python3
"""
Training script for WavShape with Rényi MINE v3 (proper implementation).
This follows the same sophisticated training process as the original MINE.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Any

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_experiment_params
from src.utils.general import load_dataset, configure_torch_backend
from src.models import models_to_train
from src.dual_optimization_encoder_renyi_proper import DualOptimizationEncoderRenyi


def setup_logging(experiment_dir: Path) -> None:
    """Set up logging for the experiment."""
    log_file = experiment_dir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )


@hydra.main(version_base=None, config_path="configs", config_name="config_vctk_renyi")
def main(config: DictConfig) -> None:
    """Main training function."""
    # Create experiment directory
    experiment_dir = Path("exps/training") / Path.cwd().name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    setup_logging(experiment_dir)
    
    # Configure backend
    configure_torch_backend()
    
    # Load experiment parameters
    experiment_params = load_experiment_params(config)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    # Load dataset
    train_dataset, validation_dataset = load_dataset(
        dataset_params=experiment_params.dataset_params,
        device=device,
    )
    
    logging.info(f"Loaded dataset with {len(train_dataset)} training samples")
    logging.info(f"Embedding dimension: {train_dataset.embeddings.shape[1]}")
    logging.info(f"Utility labels shape: {train_dataset.label1.shape}")
    logging.info(f"Privacy labels shape: {train_dataset.label2.shape}")
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=len(train_dataset),  # Use full dataset for MINE
        shuffle=True,
        num_workers=0,
    )
    
    # Create encoder model
    encoder_params = experiment_params.encoder_params.encoder_model_params
    encoder_model = models_to_train.DenseEncoder(
        in_dim=encoder_params['in_dim'],
        hidden_dims=encoder_params['hidden_dims'],
        out_dim=encoder_params['out_dim'],
    )
    
    logging.info(f"Created encoder: {encoder_model}")
    
    # Create dual optimization encoder with Rényi MINE v3
    dual_optimization = DualOptimizationEncoderRenyi(
        experiment_params=experiment_params,
        encoder_model=encoder_model,
        data_loader=train_loader,
        device=device,
        experiment_dir_path=experiment_dir,
    )
    
    # Training parameters
    num_batches_final_mi = 100
    include_privacy = True
    include_utility = True
    gradient_batch_size = 1
    
    logging.info("Starting training with Rényi MINE v3 (proper implementation)...")
    logging.info(f"Number of encoder epochs: {experiment_params.encoder_params.num_enc_epochs}")
    logging.info(f"Beta (privacy weight): {experiment_params.beta}")
    logging.info(f"Number of batches for final MI: {num_batches_final_mi}")
    
    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=num_batches_final_mi,
        include_privacy=include_privacy,
        include_utility=include_utility,
        gradient_batch_size=gradient_batch_size,
    )
    
    # Save the final encoder model
    final_encoder_path = experiment_dir / "encoder.pt"
    torch.save(encoder_model.state_dict(), final_encoder_path)
    logging.info(f"Final encoder saved to {final_encoder_path}")
    
    # Save configuration
    config_path = experiment_dir / "config.yaml"
    with open(config_path, 'w') as f:
        OmegaConf.save(config, f)
    logging.info(f"Configuration saved to {config_path}")
    
    logging.info("Training completed successfully!")


if __name__ == "__main__":
    main()
