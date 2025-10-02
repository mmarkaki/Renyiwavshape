#!/usr/bin/env python3
"""
WavShape with Rényi Mutual Information Estimators

This script extends WavShape to support different Rényi MINE estimators:
- R_MINE_VAR_v1: Basic Rényi MINE with variance reduction
- R_MINE_VAR_v2: Rényi MINE with external network
- R_MINE_VAR_v2: Rényi MINE with custom architecture

Usage:
    python wavshape_renyi.py --mine_type r_mine_var_v1 --beta_values 0.1,0.5,1.0
    python wavshape_renyi.py --mine_type r_mine_var_v2 --beta_values 0.1,0.5,1.0
    python wavshape_renyi.py --mine_type r_mine_var_v3 --beta_values 0.1,0.5,1.0
"""

import math
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import hydra
from omegaconf import DictConfig
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

# Import existing modules
from src.models import models_to_train
from src.data.mnli import load_mnli, MNLICombinationType
from src.data.sst2 import load_sst2
from src.data.corona import load_corona
from src.data.expresso import load_expresso
from src.data.prosody import load_prosody
from src.data.timbre_opposite import load_timbre_opposite
from src.utils.config import MineParams, EncoderParams
from src.mine import MutualInformationEstimator

# Import Rényi MINE estimators
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RenyiMINEWrapper(nn.Module):
    """
    Wrapper class to make Rényi MINE estimators compatible with WavShape's training loop.
    """
    def __init__(self, renyi_mine: nn.Module, mine_type: str):
        super().__init__()
        self.renyi_mine = renyi_mine
        self.mine_type = mine_type
        
    def forward(self, x_samples: torch.Tensor, y_samples: torch.Tensor) -> torch.Tensor:
        """
        Forward pass that returns the negative MI estimate (for minimization).
        
        Args:
            x_samples: Samples from X (embeddings)
            y_samples: Samples from Y (labels)
            
        Returns:
            Negative MI estimate (to be minimized)
        """
        # Create joint and marginal samples
        joint_samples = torch.cat([x_samples, y_samples], dim=-1)
        
        # Create marginal samples by shuffling y_samples
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long().to(y_samples.device)
        y_shuffle = y_samples[random_index]
        marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
        
        # Get MI estimate from Rényi MINE
        if self.mine_type in ['r_mine_var_v1', 'r_mine_var_v2', 'r_mine_var_v3']:
            # For Rényi MINE, we need to call measure_mi method
            mi_estimate, _ = self.renyi_mine.measure_mi(joint_samples, marginal_samples, lambda_VR=0.1)
            return -mi_estimate  # Return negative for minimization
        else:
            raise ValueError(f"Unsupported mine_type: {self.mine_type}")


class RenyiMutualInformationEstimator(MutualInformationEstimator):
    """
    Extended MutualInformationEstimator that supports Rényi MINE estimators.
    """
    def __init__(self, mine_type: str, renyi_mine: nn.Module, **kwargs):
        super().__init__(**kwargs)
        self.mine_type = mine_type
        self.renyi_mine = renyi_mine
        self.renyi_wrapper = RenyiMINEWrapper(renyi_mine, mine_type)
        
    def training_step(self, batch, batch_idx):
        """Training step for Rényi MINE estimators."""
        x_samples, y_samples = batch
        
        if self.mine_type in ['r_mine_var_v1', 'r_mine_var_v2', 'r_mine_var_v3']:
            # Use Rényi MINE wrapper
            loss = self.renyi_wrapper(x_samples, y_samples)
            mi_estimate = -loss  # Convert back to positive MI estimate
            
            self.log('mi', mi_estimate, prog_bar=True)
            self.log('loss', loss, prog_bar=True)
            
            return loss
        else:
            # Fall back to standard MINE
            return super().training_step(batch, batch_idx)


class RenyiDualOptimizationEncoder(nn.Module):
    """
    Dual optimization encoder that supports Rényi MINE estimators.
    """
    def __init__(
        self,
        *,
        encoder_model: models_to_train.Encoder,
        data_loader: DataLoader,
        device: torch.device,
        experiment_dir_path: Path,
        mine_params: MineParams,
        encoder_params: EncoderParams,
        beta: float,
        mine_type: str = "r_mine_var_v1",
        beta_values: List[float] = [0.1, 0.5, 1.0],
        hidden_size: int = 64,
        hidden_size_ext: int = 32,
        var_flag: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        
        self.encoder_model = encoder_model
        self.data_loader = data_loader
        self.device = device
        self.experiment_dir_path = experiment_dir_path
        self.mine_params = mine_params
        self.encoder_params = encoder_params
        self.beta = beta
        self.mine_type = mine_type
        self.beta_values = beta_values
        self.hidden_size = hidden_size
        self.hidden_size_ext = hidden_size_ext
        self.var_flag = var_flag
        
        # Get dataset from data_loader
        self.dataset = next(iter(data_loader))
        
        # Get device index for training
        self.device_idx = device.index if device.type == 'cuda' else 0
        self.num_workers = 0  # Set to 0 to avoid multiprocessing issues
        
        self.epoch = 0

    def create_renyi_mine(self, x_dim: int, y_dim: int) -> nn.Module:
        """Create a Rényi MINE estimator based on the specified type."""
        if self.mine_type == "r_mine_var_v1":
            return R_MINE_VAR_v1(
                x_dim=x_dim,
                y_dim=y_dim,
                hidden_size=self.hidden_size,
                hidden_size_ext=self.hidden_size_ext,
                beta_values=self.beta_values,
                var_flag=self.var_flag
            ).to(self.device)
        elif self.mine_type == "r_mine_var_v2":
            return R_MINE_VAR_v2(
                x_dim=x_dim,
                y_dim=y_dim,
                hidden_size=self.hidden_size,
                hidden_size_ext=self.hidden_size_ext,
                beta_values=self.beta_values,
                var_flag=self.var_flag
            ).to(self.device)
        elif self.mine_type == "r_mine_var_v3":
            return R_MINE_VAR_v2(
                x_dim=x_dim,
                y_dim=y_dim,
                hidden_size=self.hidden_size,
                hidden_size_ext=self.hidden_size_ext,
                beta_values=self.beta_values,
                var_flag=self.var_flag
            ).to(self.device)
        else:
            raise ValueError(f"Unsupported mine_type: {self.mine_type}")

    def get_RenyiMINE(
        self,
        *,
        x_dim: int,
        y_dim: int,
        device: torch.device,
    ) -> RenyiMutualInformationEstimator:
        """Create a Rényi MINE estimator."""
        # Create Rényi MINE model
        renyi_mine = self.create_renyi_mine(x_dim, y_dim)
        
        # Create wrapper for compatibility
        kwargs = {
            "mine_type": self.mine_type,
            "renyi_mine": renyi_mine,
            "lr": 1e-3,
            "alpha": 0.1,  # Used as the ema weight in MINE
        }

        model = RenyiMutualInformationEstimator(**kwargs).to(device)
        return model

    def get_transformed_data_and_loaders(
        self,
    ) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
        """Get transformed data and create data loaders."""
        # Get encoder transformed data
        transformed_embeddings: torch.Tensor = self.encoder_model(
            self.dataset.embeddings.float().to(self.device)
        )

        labels_public = self.dataset.label1.float()
        labels_private = self.dataset.label2.float()

        # Define datasets for MINE
        # Public Label (Utility)
        z_train_utility_detached = TensorDataset(
            transformed_embeddings.detach().cpu(),
            labels_public.detach(),
        )

        # Private Label (Privacy)
        z_train_privacy_detached = TensorDataset(
            transformed_embeddings.detach().cpu(),
            labels_private.detach(),
        )

        # Define dataloaders for MINE
        z_train_loader_utility_detached = DataLoader(
            z_train_utility_detached,
            self.mine_params.mine_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        z_train_loader_privacy_detached = DataLoader(
            z_train_privacy_detached,
            self.mine_params.mine_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        return z_train_loader_utility_detached, z_train_loader_privacy_detached, transformed_embeddings

    def train_encoder(
        self,
        *,
        num_batches_final_MI: int,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Train the encoder using Rényi MINE estimators."""
        logger.info(f"Training encoder with {self.mine_type}...")
        
        # Get transformed data and loaders
        utility_loader, privacy_loader, transformed_embeddings = self.get_transformed_data_and_loaders()
        
        # Get dimensions
        x_dim = transformed_embeddings.shape[1]
        y_dim_utility = self.dataset.label1.shape[1] if len(self.dataset.label1.shape) > 1 else 1
        y_dim_privacy = self.dataset.label2.shape[1] if len(self.dataset.label2.shape) > 1 else 1
        
        # Create MINE models
        model_MINE_utility = None
        model_MINE_privacy = None
        
        if include_utility:
            logger.info("Creating utility MINE model...")
            model_MINE_utility = self.get_RenyiMINE(
                x_dim=x_dim,
                y_dim=y_dim_utility,
                device=self.device
            )
        
        if include_privacy:
            logger.info("Creating privacy MINE model...")
            model_MINE_privacy = self.get_RenyiMINE(
                x_dim=x_dim,
                y_dim=y_dim_privacy,
                device=self.device
            )

        # Train MINE models
        if include_utility and model_MINE_utility is not None:
            logger.info("Training utility MINE...")
            self._train_mine_model(
                model_MINE_utility, 
                utility_loader, 
                "utility", 
                num_batches_final_MI
            )

        if include_privacy and model_MINE_privacy is not None:
            logger.info("Training privacy MINE...")
            self._train_mine_model(
                model_MINE_privacy, 
                privacy_loader, 
                "privacy", 
                num_batches_final_MI
            )

        return transformed_embeddings, []

    def _train_mine_model(
        self, 
        model: RenyiMutualInformationEstimator, 
        dataloader: DataLoader, 
        label_type: str,
        num_batches_final_MI: int
    ):
        """Train a single MINE model."""
        # Set up early stopping
        early_stop_callback = EarlyStopping(
            monitor="mi",
            patience=self.mine_params.mine_trainer_patience,
            mode="max",
        )

        # Set up logger
        logger_tb = TensorBoardLogger(
            str(self.experiment_dir_path),
            name="MINE_logs",
            version=f"{label_type}_{self.epoch}",
        )

        # Create trainer
        trainer = Trainer(
            max_epochs=self.mine_params.mine_epochs_privacy if label_type == "privacy" else self.mine_params.mine_epochs_utility,
            logger=logger_tb,
            log_every_n_steps=1,
            accelerator="gpu" if self.device.type == "cuda" else "cpu",
            devices=[self.device_idx],
            accumulate_grad_batches=1,
            callbacks=[early_stop_callback],
        )

        # Train the model
        trainer.fit(
            model=model,
            train_dataloaders=dataloader,
        )

        # Calculate final MI estimate
        model.eval()
        with torch.no_grad():
            sum_MI = 0
            data_iter = iter(dataloader)
            for _ in range(min(num_batches_final_MI, len(dataloader))):
                try:
                    batch = next(data_iter)
                    x_samples, y_samples = batch
                    mi_estimate = -model.renyi_wrapper(x_samples.to(self.device), y_samples.to(self.device))
                    sum_MI += mi_estimate.item()
                except StopIteration:
                    break
            
            avg_MI = sum_MI / min(num_batches_final_MI, len(dataloader))
            logger.info(f"====> Epoch: {self.epoch} {label_type.capitalize()} MI: {avg_MI:.8f}")


@hydra.main(config_path="configs", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig) -> None:
    """Main function to train the encoder model using Rényi MINE estimators."""
    # Parse configuration
    experiment_params = config.experiment_params
    dataset_name = experiment_params.dataset_params.dataset_name
    experiment_dir_path = Path(experiment_params.experiment_dir_path)
    
    # Create experiment directory
    experiment_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load dataset
    if dataset_name == "mnli":
        train_dataset, validation_dataset = load_mnli(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
            combination_type=MNLICombinationType(experiment_params.dataset_params.combination_type),
        )
    elif dataset_name == "sst2":
        train_dataset, validation_dataset = load_sst2(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
        )
    elif dataset_name == "corona":
        train_dataset, validation_dataset = load_corona(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
        )
    elif dataset_name == "expresso":
        train_dataset, validation_dataset = load_expresso(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
        )
    elif dataset_name == "prosody":
        train_dataset, validation_dataset = load_prosody(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
        )
    elif dataset_name == "timbre_opposite":
        train_dataset, validation_dataset = load_timbre_opposite(
            data_loc=Path(experiment_params.dataset_params.dataset_loc),
            st_model_name=experiment_params.dataset_params.st_model_name,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    # Use training dataset
    _dataset = train_dataset
    logger.info(
        f"Dataset loaded: {_dataset.embeddings.shape}, "
        f"label1: {_dataset.label1.shape}, "
        f"label2: {_dataset.label2.shape}"
    )

    # Create encoder model
    encoder_model = models_to_train.DenseEncoder(
        in_dim=experiment_params.encoder_params.encoder_model_params.in_dim,
        hidden_dims=experiment_params.encoder_params.encoder_model_params.hidden_dims,
        out_dim=experiment_params.encoder_params.encoder_model_params.out_dim,
        dropout_rate=experiment_params.encoder_params.encoder_model_params.dropout_rate,
    ).to(device)

    # Set the mine batch size
    if experiment_params.mine_params.mine_batch_size == -1:
        mine_batch_size = len(_dataset)

    # Create a dataloader
    data_loader = DataLoader(
        _dataset,
        batch_size=mine_batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
        pin_memory=True,
    )

    # Get Rényi MINE parameters from config or use defaults
    mine_type = getattr(experiment_params, 'mine_type', 'r_mine_var_v1')
    beta_values = getattr(experiment_params, 'beta_values', [0.1, 0.5, 1.0])
    hidden_size = getattr(experiment_params, 'hidden_size', 64)
    hidden_size_ext = getattr(experiment_params, 'hidden_size_ext', 32)
    var_flag = getattr(experiment_params, 'var_flag', True)

    # Create dual optimization encoder with Rényi MINE
    dual_optimization = RenyiDualOptimizationEncoder(
        encoder_model=encoder_model,
        data_loader=data_loader,
        device=device,
        experiment_dir_path=Path(experiment_dir_path),
        mine_params=experiment_params.mine_params,
        encoder_params=experiment_params.encoder_params,
        beta=experiment_params.beta,
        mine_type=mine_type,
        beta_values=beta_values,
        hidden_size=hidden_size,
        hidden_size_ext=hidden_size_ext,
        var_flag=var_flag,
    )

    num_batches_final_mi = math.ceil(int(len(_dataset) / mine_batch_size))
    logger.info("Num batches Final MI: %s", num_batches_final_mi)

    # Train the encoder
    dual_optimization.train_encoder(
        num_batches_final_MI=num_batches_final_mi,
        include_privacy=True,
        include_utility=True,
        gradient_batch_size=1,
    )

    # Save encoder weights
    encoder_save_path = experiment_dir_path / "encoder_weights"
    encoder_save_path.mkdir(parents=True, exist_ok=True)
    torch.save(encoder_model.state_dict(), encoder_save_path / f"model_{mine_type}.pt")
    
    logger.info(f"Training completed with {mine_type}!")
    logger.info(f"Encoder weights saved to: {encoder_save_path / f'model_{mine_type}.pt'}")


if __name__ == "__main__":
    main()
