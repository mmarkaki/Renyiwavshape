#!/usr/bin/env python3
"""
Train WavShape with Renyi MINE v2 (β=0.1) on VCTK dataset.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import hydra
import torch
from omegaconf import DictConfig

from src.dual_optimization_encoder_renyi_v2 import DualOptimizationEncoderRenyiV2
from src.models.utils import create_encoder_model
from src.utils.config import load_experiment_params
from src.utils.general import load_dataset, set_seed, configure_torch_backend
from src.data.utils import configure_dataset_for_experiment_type
from src.utils.config import set_include_privacy


@hydra.main(version_base=None, config_path="configs", config_name="config_vctk_renyi_v2")
def main(config: DictConfig) -> None:
    """Main training function for Renyi MINE v2 WavShape."""
    
    # Setup
    configure_torch_backend()
    logging.basicConfig(level=logging.INFO)
    
    # Set deterministic seeds for reproducibility
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    logging.info("Starting WavShape training with Renyi MINE v2 (β=0.1)")
    logging.info(f"Configuration: {config}")
    
    # Load experiment parameters
    experiment_params = load_experiment_params(config)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    # Load dataset
    dataset, _ = load_dataset(
        dataset_params=experiment_params.dataset_params,
        device=device,
    )
    
    # Configure the dataset according to the experiment type
    dataset = configure_dataset_for_experiment_type(
        dataset, experiment_params.experiment_type
    )
    
    # Set if privacy goal is included
    include_privacy: bool = set_include_privacy(experiment_params.experiment_type)
    
    # Set the mine batch size
    if experiment_params.mine_params.mine_batch_size == -1:
        mine_batch_size = len(dataset)
    
    logging.info(f"Loaded dataset: {len(dataset)} samples")
    logging.info(f"Mine Batch Size: {mine_batch_size}")
    
    # Create data loader
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )
    
    # Create encoder model
    encoder_model = create_encoder_model(
        model_name=experiment_params.encoder_params.encoder_model_name,
        model_params=experiment_params.encoder_params.encoder_model_params,
    )
    encoder_model.to(device)
    
    logging.info(f"Created encoder model: {encoder_model}")
    
    # Create experiment directory
    experiment_dir_path = Path("exps/training/renyi_v2")
    experiment_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create dual optimization encoder with Renyi MINE v2
    dual_optimization = DualOptimizationEncoderRenyiV2(
        experiment_params=experiment_params,
        encoder_model=encoder_model,
        data_loader=train_loader,
        device=device,
        experiment_dir_path=experiment_dir_path,
    )
    
    logging.info("Created dual optimization encoder with Renyi MINE v2")
    
    # Training parameters
    num_batches_final_mi = 1
    include_privacy = True
    include_utility = True
    gradient_batch_size = 1
    
    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=num_batches_final_mi,
        include_privacy=include_privacy,
        include_utility=include_utility,
        gradient_batch_size=gradient_batch_size,
    )
    
    # Save the final encoder model
    final_encoder_path = experiment_dir_path / "encoder.pt"
    torch.save(encoder_model.state_dict(), final_encoder_path)
    logging.info(f"Final encoder saved to {final_encoder_path}")
    
    # Save configuration
    config_path = experiment_dir_path / "config.yaml"
    with open(config_path, 'w') as f:
        f.write(str(config))
    logging.info(f"Configuration saved to {config_path}")
    
    logging.info("WavShape training with Renyi MINE v2 completed!")


if __name__ == "__main__":
    main()
