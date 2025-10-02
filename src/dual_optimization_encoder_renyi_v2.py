import math
from typing import Tuple
from pathlib import Path
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_lightning import Trainer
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

# Import Rényi MINE v2 estimator
from mi_estimators_new import R_MINE_VAR_v2


def compute_gradient_penalty_fixed(D, real_samples, fake_samples):
    """Compute gradient penalty for regularized mutual information estimation."""
    alpha = torch.rand(real_samples.size(0), 1).to(real_samples.device)
    if len(real_samples.shape) > 2:
        for _ in range(len(real_samples.shape) - 2):
            alpha = alpha.unsqueeze(-1)
    
    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)
    fake = torch.ones(d_interpolates.size(), requires_grad=False).to(real_samples.device)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    
    return gradient_penalty


# We'll use the original R_MINE_VAR_v2 class directly


class DualOptimizationEncoderRenyiV2(nn.Module):
    """
    Dual Optimization Encoder Model with Rényi MINE v2. This model trains the encoder using dual optimization.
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

    def get_Renyi_MINE_v2(self, x_dim: int, y_dim: int) -> R_MINE_VAR_v2:
        """Create Rényi MINE v2 model for MI estimation."""
        renyi_mine = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.1],  # Use beta=0.1 (optimal from our analysis)
            var_flag=True
        ).to(self.device)
        return renyi_mine

    def get_transformed_data_and_loaders(
        self,
    ) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
        # Get encoder transformed data
        transformed_embeddings: torch.Tensor = self.encoder_model(
            self.dataset.embeddings.float().to(self.device)
        )

        # Get labels
        utility_labels = self.dataset.label1.to(self.device)
        privacy_labels = self.dataset.label2.to(self.device)

        # Create TensorDatasets
        utility_dataset = TensorDataset(transformed_embeddings, utility_labels)
        privacy_dataset = TensorDataset(transformed_embeddings, privacy_labels)

        # Create DataLoaders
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

    def train_encoder(
        self,
        *,
        num_batches_final_MI: int = 1,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> None:
        """
        Train the encoder using dual optimization with Rényi MINE v2.
        This follows the same rigorous training process as the original MINE implementation.
        
        Args:
            num_batches_final_MI: Number of batches for final MI estimation
            include_privacy: Whether to include privacy loss
            include_utility: Whether to include utility loss
            gradient_batch_size: Batch size for gradient updates
        """
        logging.info("Starting dual optimization with Rényi MINE v2...")
        
        # Get dimensions
        embedding_dim = 64  # Output dimension of encoder
        utility_dim = self.dataset.label1.shape[1] if len(self.dataset.label1.shape) > 1 else 1
        privacy_dim = self.dataset.label2.shape[1] if len(self.dataset.label2.shape) > 1 else 1
        
        # Create Rényi MINE v2 models
        utility_mine = self.get_Renyi_MINE_v2(embedding_dim, utility_dim)
        privacy_mine = self.get_Renyi_MINE_v2(embedding_dim, privacy_dim)
        
        # Optimizers for MINE models
        utility_mine_optimizer = torch.optim.Adam(utility_mine.parameters(), lr=1e-4)
        privacy_mine_optimizer = torch.optim.Adam(privacy_mine.parameters(), lr=1e-4)
        
        # Training parameters
        lambda_gp = 10.0
        lambda_VR = 0.01
        
        # Training loop - follow the same pattern as original MINE
        num_epochs = 20
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Get current transformed embeddings
            with torch.no_grad():
                current_embeddings = self.encoder_model(self.dataset.embeddings.float().to(self.device))
            
            # Train utility MINE for multiple iterations (like original MINE)
            if include_utility:
                utility_mine.train()
                utility_labels = self.dataset.label1.to(self.device)
                if len(utility_labels.shape) == 1:
                    utility_labels = utility_labels.unsqueeze(1)
                
                # Multiple iterations for MINE training (like original)
                for _ in range(10):  # Multiple MINE iterations per epoch
                    utility_mine_optimizer.zero_grad()
                    
                    # Calculate MI
                    mi_est, loss = utility_mine.mi_est(current_embeddings, utility_labels, lambda_VR)
                    
                    # Maximize MI (minimize negative MI)
                    total_loss = -mi_est
                    total_loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(utility_mine.parameters(), max_norm=1.0)
                    
                    utility_mine_optimizer.step()
            
            # Train privacy MINE for multiple iterations
            if include_privacy:
                privacy_mine.train()
                privacy_labels = self.dataset.label2.to(self.device)
                if len(privacy_labels.shape) == 1:
                    privacy_labels = privacy_labels.unsqueeze(1)
                
                # Multiple iterations for MINE training
                for _ in range(10):  # Multiple MINE iterations per epoch
                    privacy_mine_optimizer.zero_grad()
                    
                    # Calculate MI
                    mi_est, loss = privacy_mine.mi_est(current_embeddings, privacy_labels, lambda_VR)
                    
                    # Maximize MI (minimize negative MI)
                    total_loss = -mi_est
                    total_loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(privacy_mine.parameters(), max_norm=1.0)
                    
                    privacy_mine_optimizer.step()
            
            # Update encoder
            self.encoder_model.train()
            self.encoder_optimizer.zero_grad()
            
            # Get current transformed embeddings for encoder update
            current_embeddings = self.encoder_model(self.dataset.embeddings.float().to(self.device))
            
            # Calculate losses
            total_loss = 0
            
            if include_utility:
                # Utility loss: maximize MI between embeddings and utility labels
                utility_labels = self.dataset.label1.to(self.device)
                if len(utility_labels.shape) == 1:
                    utility_labels = utility_labels.unsqueeze(1)
                
                utility_mi, _ = utility_mine.mi_est(current_embeddings, utility_labels, lambda_VR)
                utility_loss = -utility_mi  # Maximize utility MI
                total_loss += utility_loss
                
                logging.info(f"Epoch {epoch}: Utility MI I(T(x); L(x)): {utility_mi.item():.4f}")
            
            if include_privacy:
                # Privacy loss: minimize MI between embeddings and privacy labels
                privacy_labels = self.dataset.label2.to(self.device)
                if len(privacy_labels.shape) == 1:
                    privacy_labels = privacy_labels.unsqueeze(1)
                
                privacy_mi, _ = privacy_mine.mi_est(current_embeddings, privacy_labels, lambda_VR)
                privacy_loss = self.beta * privacy_mi  # Minimize privacy MI
                total_loss += privacy_loss
                
                logging.info(f"Epoch {epoch}: Privacy MI I(T(x); S(x)): {privacy_mi.item():.4f}")
            
            # Backward pass
            total_loss.backward()
            self.encoder_optimizer.step()
            
            # Log progress
            logging.info(f"Epoch {epoch}: Total Loss: {total_loss.item():.4f}")
            
            # Save encoder weights periodically
            if epoch % 5 == 0:
                encoder_path = self.experiment_dir_path / f"encoder_weights/model_{epoch}.pt"
                encoder_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.encoder_model.state_dict(), encoder_path)
        
        # Final MI estimation
        logging.info("Performing final MI estimation...")
        self.encoder_model.eval()
        with torch.no_grad():
            final_embeddings = self.encoder_model(self.dataset.embeddings.float().to(self.device))
            
            if include_utility:
                utility_labels = self.dataset.label1.to(self.device)
                if len(utility_labels.shape) == 1:
                    utility_labels = utility_labels.unsqueeze(1)
                final_utility_mi, _ = utility_mine.mi_est(final_embeddings, utility_labels, lambda_VR)
                logging.info(f"Final Utility MI I(T(x); L(x)): {final_utility_mi.item():.4f}")
            
            if include_privacy:
                privacy_labels = self.dataset.label2.to(self.device)
                if len(privacy_labels.shape) == 1:
                    privacy_labels = privacy_labels.unsqueeze(1)
                final_privacy_mi, _ = privacy_mine.mi_est(final_embeddings, privacy_labels, lambda_VR)
                logging.info(f"Final Privacy MI I(T(x); S(x)): {final_privacy_mi.item():.4f}")
        
        logging.info("Dual optimization with Rényi MINE v2 completed!")
