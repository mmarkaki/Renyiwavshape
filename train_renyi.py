"""
Train the encoder model using dual optimization with Rényi MINE v3.
Author: H. Kaan Kale (modified for Rényi MINE v3)
Email: hkaankale1@gmail.com
"""

# Standard library imports
import math
import logging
from pathlib import Path

# Third party imports
import torch
from torch.utils.data import DataLoader
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

# Local imports
from src.models.models_to_train import Encoder
from src.models.utils import create_encoder_model
from src.utils.general import set_seed, configure_torch_backend, load_dataset
from src.utils.config import (
    set_include_privacy,
    load_experiment_params,
    ExperimentParams,
)
from src.data.utils import configure_dataset_for_experiment_type
from src.dual_optimization_encoder_renyi import DualOptimizationEncoderRenyi


@hydra.main(config_path="configs", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig) -> None:
    """Main function to train the encoder model using dual optimization with Rényi MINE v3."""
    logging.basicConfig(level=logging.INFO)

    # Set random seed for reproducibility
    seed = 42
    set_seed(seed)
    configure_torch_backend()
    logging.info("Seed: %s", seed)

    device_idx: int = config.device_idx
    device = torch.device(f"cuda:{device_idx}" if torch.cuda.is_available() else "cpu")
    experiment_params: ExperimentParams = load_experiment_params(config)

    # Get the experiment directory path
    experiment_dir_path: Path = Path(HydraConfig.get().runtime.output_dir)
    logging.info("Experiment Directory Path: %s", experiment_dir_path)
    logging.info(experiment_params)

    # Load dataset
    train_dataset, validation_dataset = load_dataset(
        dataset_params=experiment_params.dataset_params,
        device=device,
    )

    # Configure dataset for experiment type
    train_dataset = configure_dataset_for_experiment_type(
        dataset=train_dataset, experiment_type=experiment_params.experiment_type
    )
    validation_dataset = configure_dataset_for_experiment_type(
        dataset=validation_dataset, experiment_type=experiment_params.experiment_type
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,  # Default batch size
        shuffle=True,
        num_workers=0,
    )

    # Create encoder model
    encoder_model = create_encoder_model(
        model_name=experiment_params.encoder_params.encoder_model_name,
        model_params=experiment_params.encoder_params.encoder_model_params,
    )

    # Create dual optimization encoder with Rényi MINE v3
    dual_optimization = DualOptimizationEncoderRenyi(
        experiment_params=experiment_params,
        encoder_model=encoder_model,
        data_loader=train_loader,
        device=device,
        experiment_dir_path=experiment_dir_path,
        device_idx=device_idx,
    )

    # Set include privacy based on experiment type
    include_privacy = set_include_privacy(experiment_params.experiment_type)

    # Get number of batches for final MI estimation
    num_batches_final_mi = math.ceil(
        len(train_dataset) / 32  # Use default batch size
    )

    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=num_batches_final_mi,
        include_privacy=include_privacy,
        include_utility=True,
        gradient_batch_size=1,
    )
    
    # Save the final encoder model
    final_encoder_path = experiment_dir_path / "encoder.pt"
    torch.save(encoder_model.state_dict(), final_encoder_path)
    logging.info(f"Final encoder saved to {final_encoder_path}")


if __name__ == "__main__":
    main()
