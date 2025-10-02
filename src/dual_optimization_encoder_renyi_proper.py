import math
from typing import Tuple
from pathlib import Path
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_lightning import Trainer, LightningModule
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping

from src.models import models_to_train
from src.models.models_to_train import MI_CalculatorModel
from src.models.utils import create_mi_calculator_model
from src.utils.config import (
    ExperimentParams,
    MineParams,
    EncoderParams,
)
from src.mine import MutualInformationEstimator, Mine
from src.data.utils import TexShapeDataset

# Import Rényi MINE estimators
from mi_estimators_new import R_MINE_VAR_v2


class RenyiMINEEstimator(LightningModule):
    """Wrapper for Renyi MINE v3 to work with PyTorch Lightning."""
    
    def __init__(self, x_dim: int, y_dim: int, hidden_size: int = 128, 
                 hidden_size_ext: int = 64, beta_values: list = [0.5, 1.0, 2.0], 
                 var_flag: bool = True):
        super().__init__()
        self.renyi_mine = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext,
            beta_values=beta_values,
            var_flag=var_flag
        )
        
    def forward(self, x, y):
        """Forward pass for MI estimation."""
        mi_est, loss = self.renyi_mine.mi_est(x, y, lambda_VR=0.1)
        return mi_est, loss
    
    def training_step(self, batch, batch_idx):
        """Training step for PyTorch Lightning."""
        x, y = batch
        # Ensure y is 2D for multi-dimensional privacy labels
        if len(y.shape) == 1:
            y = y.unsqueeze(1)
        mi_est, loss = self.forward(x, y)
        # Maximize MI (minimize negative MI)
        loss = -mi_est
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('mi_estimate', mi_est, on_step=True, on_epoch=True, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer for PyTorch Lightning."""
        return torch.optim.Adam(self.renyi_mine.parameters(), lr=1e-3)


class DualOptimizationEncoderRenyi(nn.Module):
    """
    Dual Optimization Encoder Model with Rényi MINE v3. 
    This follows the same sophisticated training process as the original MINE implementation.
    """

    def __init__(
        self,
        *,
        experiment_params: ExperimentParams,
        encoder_model: models_to_train.Encoder,
        data_loader: DataLoader,
        device: torch.device,
        experiment_dir_path: Path,
        **kwargs,
    ) -> None:
        super().__init__()
        self.encoder_model = encoder_model.to(device)

        self.data_loader: DataLoader = data_loader
        self.dataset: TexShapeDataset = data_loader.dataset

        self.experiment_params: ExperimentParams = experiment_params
        self.mine_params: MineParams = experiment_params.mine_params

        # Set the mine batch size if -1 passed
        if self.mine_params.mine_batch_size == -1:
            self.mine_params.mine_batch_size = len(self.dataset)

        self.encoder_params: EncoderParams = experiment_params.encoder_params
        self.experiment_dir_path: Path = experiment_dir_path

        self.encoder_learning_rate = (
            experiment_params.encoder_params.encoder_learning_rate
        )

        self.encoder_optimizer = torch.optim.Adam(
            self.encoder_model.parameters(),
            lr=self.encoder_learning_rate,
        )
        self.beta: float = experiment_params.beta
        # Define the device
        self.device: torch.device = device

        if kwargs.get("device_idx", None) is not None:
            self.device_idx: int = kwargs.get("device_idx", None)
        else:
            self.device_idx: int = 0

        self.num_workers: int = 0  # experiment_params.num_workers

        logging.info("Device: %s", self.device)

        self.epoch = 0

    def _get_utility_stats_network(self) -> nn.Module:
        """Get utility statistics network."""
        # Use MINE_Model for the base network, then wrap with Renyi MINE
        return create_mi_calculator_model(
            model_name="MINE_Model",
            model_params=self.mine_params.utility_stats_network_model.model_params,
        )

    def _get_privacy_stats_network(self) -> nn.Module:
        """Get privacy statistics network."""
        # Use MINE_Model for the base network, then wrap with Renyi MINE
        return create_mi_calculator_model(
            model_name="MINE_Model",
            model_params=self.mine_params.privacy_stats_network_model.model_params,
        )

    def get_Renyi_MINE(
        self,
        *,
        stats_network: nn.Module,
        device: torch.device,
        x_dim: int = 64,
        y_dim: int = 1,
    ) -> RenyiMINEEstimator:
        """Create Rényi MINE v3 model for MI estimation."""
        renyi_mine = RenyiMINEEstimator(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(device)
        return renyi_mine

    def get_transformed_data_and_loaders(
        self,
    ) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
        # Get encoder transformed data
        transformed_embeddings: torch.Tensor = self.encoder_model(
            self.dataset.embeddings.float().to(self.device)
        )

        # Create data loaders for utility and privacy tasks
        utility_dataset = TensorDataset(
            transformed_embeddings.detach(),  # Detached for MINE training
            self.dataset.label1.to(self.device),
        )
        privacy_dataset = TensorDataset(
            transformed_embeddings.detach(),  # Detached for MINE training
            self.dataset.label2.to(self.device),
        )

        utility_loader = DataLoader(
            utility_dataset,
            batch_size=self.mine_params.mine_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        privacy_loader = DataLoader(
            privacy_dataset,
            batch_size=self.mine_params.mine_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        return utility_loader, privacy_loader, transformed_embeddings

    def forward(
        self,
        *,
        num_batches_final_MI: int,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the dual optimization model with Rényi MINE v3.
        This follows the same sophisticated pattern as the original MINE implementation.
        """
        transformed_embeddings: torch.Tensor

        (
            z_train_loader_utility_detached,
            z_train_loader_privacy_detached,
            transformed_embeddings,
        ) = self.get_transformed_data_and_loaders()

        # Get MINE models
        model_MINE_utility: RenyiMINEEstimator
        model_MINE_privacy: RenyiMINEEstimator

        MINE_utility_stats_network: nn.Module = self._get_utility_stats_network()
        MINE_privacy_stats_network: nn.Module = self._get_privacy_stats_network()

        model_MINE_utility = self.get_Renyi_MINE(
            stats_network=MINE_utility_stats_network,
            device=self.device,
            x_dim=64,  # Encoder output dimension
            y_dim=1,   # Gender labels (single dimension)
        )

        model_MINE_privacy = self.get_Renyi_MINE(
            stats_network=MINE_privacy_stats_network,
            device=self.device,
            x_dim=64,  # Encoder output dimension
            y_dim=13,  # Privacy labels (age + accent = 1 + 12 = 13)
        )

        # Optimize MINE estimate, "train" MINE
        last_mi_utility = torch.tensor(0.0, device=self.device)
        last_mi_privacy = torch.tensor(0.0, device=self.device)
        
        if include_utility:
            early_stop_callback = EarlyStopping(
                monitor="train_loss",
                patience=self.mine_params.mine_trainer_patience,
                mode="min",
            )

            logger_utility = TensorBoardLogger(
                str(self.experiment_dir_path),
                name="MINE_logs",
                version=f"utility_{self.epoch}",
            )

            trainer_utility = Trainer(
                max_epochs=self.mine_params.mine_epochs_utility,
                logger=logger_utility,
                log_every_n_steps=1,
                accelerator="gpu",
                devices=[self.device_idx],
                accumulate_grad_batches=gradient_batch_size,
                callbacks=[early_stop_callback],
            )

            trainer_utility.fit(
                model=model_MINE_utility,
                train_dataloaders=z_train_loader_utility_detached,
            )

            # Calculate I(T(x); L(x)) estimate after MINE training
            # Use non-detached embeddings so gradients are retained
            labels_public = self.dataset.label1.float()
            z_train_utility = TensorDataset(
                transformed_embeddings, labels_public.float()
            )

            z_train_loader_utility = DataLoader(
                z_train_utility,
                batch_size=self.mine_params.mine_batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )
            
            model_MINE_utility.renyi_mine.to(self.device)
            sum_MI_utility = 0

            logging.info(
                "Num batches final MI: %s, \tLen dataset: %s, \tK: %s, \tLen dataset / K: %s",
                num_batches_final_MI,
                len(z_train_loader_utility.dataset),
                self.mine_params.mine_batch_size,
                len(z_train_loader_utility.dataset) / self.mine_params.mine_batch_size,
            )

            max_batches = math.ceil(
                len(z_train_loader_utility.dataset)
                / self.mine_params.mine_batch_size
            )
            actual_batches = min(num_batches_final_MI, max_batches)
            logging.info(f"Using {actual_batches} batches for final MI estimation (requested: {num_batches_final_MI}, available: {max_batches})")
            utility_it = iter(z_train_loader_utility)
            for _ in range(actual_batches):
                Tx, Lx = next(utility_it)
                Tx, Lx = Tx.to(self.device), Lx.to(self.device)
                # Ensure labels are 2D for multi-dimensional privacy
                if len(Lx.shape) == 1:
                    Lx = Lx.unsqueeze(1)
                mi_est, _ = model_MINE_utility.renyi_mine.mi_est(Tx, Lx, lambda_VR=0.1)
                sum_MI_utility += mi_est

            # MINE loss = -1 * MI estimate since we are maximizing using gradient descent
            last_mi_utility: torch.Tensor = sum_MI_utility / actual_batches

        if include_privacy:
            early_stop_callback = EarlyStopping(
                monitor="train_loss",
                patience=self.mine_params.mine_trainer_patience,
                mode="min",
            )

            logger_privacy = TensorBoardLogger(
                str(self.experiment_dir_path),
                name="MINE_logs",
                version=f"privacy_{self.epoch}",
            )

            trainer = Trainer(
                max_epochs=self.mine_params.mine_epochs_privacy,
                logger=logger_privacy,
                log_every_n_steps=1,
                accelerator="gpu",
                devices=[self.device_idx],
                accumulate_grad_batches=gradient_batch_size,
                callbacks=[early_stop_callback],
            )

            trainer.fit(
                model=model_MINE_privacy,
                train_dataloaders=z_train_loader_privacy_detached,
            )

            # Calculate I(T(x); S(x)) estimate after MINE training
            labels_private = self.dataset.label2.float()
            z_train_privacy = TensorDataset(transformed_embeddings, labels_private)
            z_train_loader_privacy = DataLoader(
                z_train_privacy,
                self.mine_params.mine_batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )

            model_MINE_privacy.renyi_mine.to(self.device)
            sum_MI_privacy = 0

            privacy_it = iter(z_train_loader_privacy)
            for _ in range(actual_batches):
                Tx, Sx = next(privacy_it)
                Tx, Sx = Tx.to(self.device), Sx.to(self.device)
                # Ensure labels are 2D for multi-dimensional privacy
                if len(Sx.shape) == 1:
                    Sx = Sx.unsqueeze(1)
                mi_est, _ = model_MINE_privacy.renyi_mine.mi_est(Tx, Sx, lambda_VR=0.1)
                sum_MI_privacy += mi_est

            last_mi_privacy: torch.Tensor = sum_MI_privacy / actual_batches

        return last_mi_utility, last_mi_privacy

    def train_encoder(
        self,
        *,
        num_batches_final_MI: int = 100,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> None:
        """
        Training function for the encoder model with Rényi MINE v3.
        This follows the same sophisticated pattern as the original MINE implementation.
        """
        # Encoder's training params
        mi_utility: torch.Tensor
        mi_privacy: torch.Tensor
        self.encoder_model.train()

        for epoch in range(self.encoder_params.num_enc_epochs):
            self.epoch = epoch
            (
                mi_utility,
                mi_privacy,
            ) = self.forward(
                num_batches_final_MI=num_batches_final_MI,
                include_privacy=include_privacy,
                include_utility=include_utility,
                gradient_batch_size=gradient_batch_size,
            )
            self.encoder_optimizer.zero_grad()

            # Calculate the score
            loss: torch.Tensor = -mi_utility + self.beta * mi_privacy
            loss.backward()
            self.encoder_optimizer.step()

            # Log progress
            logging.info(f"====> Epoch: {epoch} Utility MI I(T(x); L(x)): {mi_utility.item():.8f}")
            logging.info(f"====> Epoch: {epoch} Privacy MI I(T(x); S(x)): {mi_privacy.item():.8f}")
            logging.info(f"====> Epoch: {epoch} Loss: {loss.item():.8f}")

            # Save encoder weights periodically
            enc_save_dir = self.experiment_dir_path / "encoder_weights"
            if not enc_save_dir.exists():
                enc_save_dir.mkdir(parents=True, exist_ok=True)

            torch.save(
                self.encoder_model.state_dict(),
                enc_save_dir / f"model_{epoch}.pt",
            )

        # Final MI estimation
        logging.info("Performing final MI estimation...")
        self.encoder_model.eval()
        with torch.no_grad():
            final_embeddings = self.encoder_model(self.dataset.embeddings.float().to(self.device))
            
            if include_utility:
                utility_labels = self.dataset.label1.to(self.device)
                if len(utility_labels.shape) == 1:
                    utility_labels = utility_labels.unsqueeze(1)
                # Create a simple Renyi MINE for final estimation
                final_utility_mine = self.get_Renyi_MINE(
                    stats_network=self._get_utility_stats_network(),
                    device=self.device,
                    x_dim=64,
                    y_dim=1,
                )
                final_utility_mi, _ = final_utility_mine.renyi_mine.mi_est(
                    final_embeddings, utility_labels, lambda_VR=0.1
                )
                logging.info(f"Final Utility MI I(T(x); L(x)): {final_utility_mi.item():.8f}")
            
            if include_privacy:
                privacy_labels = self.dataset.label2.to(self.device)
                if len(privacy_labels.shape) == 1:
                    privacy_labels = privacy_labels.unsqueeze(1)
                # Create a simple Renyi MINE for final estimation
                final_privacy_mine = self.get_Renyi_MINE(
                    stats_network=self._get_privacy_stats_network(),
                    device=self.device,
                    x_dim=64,
                    y_dim=13,
                )
                final_privacy_mi, _ = final_privacy_mine.renyi_mine.mi_est(
                    final_embeddings, privacy_labels, lambda_VR=0.1
                )
                logging.info(f"Final Privacy MI I(T(x); S(x)): {final_privacy_mi.item():.8f}")

        logging.info("Dual optimization with Rényi MINE v3 completed!")
