import logging
import math
from pathlib import Path
from typing import Tuple, List

import hydra
import numpy as np

# Third party imports
import torch
import torch.nn as nn
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, TensorDataset

from src.data.utils import TexShapeDataset
from src.dual_optimization_encoder import DualOptimizationEncoder
from src.mine import Mine, MutualInformationEstimator
from src.models import models_to_train

# Local imports
from src.models.models_to_train import Encoder, MI_CalculatorModel
from src.models.utils import create_encoder_model, create_mi_calculator_model
from src.utils.config import (
    EncoderParams,
    ExperimentParams,
    MineParams,
    load_experiment_params,
)
from src.utils.general import configure_torch_backend, set_seed


class MultiPrivacyDataset(TexShapeDataset):
    """Dataset class for multi-privacy setup with multiple private labels."""
    
    def __init__(
        self,
        embeddings: torch.Tensor,
        private_labels: List[torch.Tensor],  # List of private label tensors
    ):
        super().__init__(
            embeddings=embeddings,
            label1=torch.zeros_like(private_labels[0]),  # Dummy public labels
            label2=private_labels[0],  # Use first private label for compatibility
        )
        self.private_labels = private_labels
        self.num_private_labels = len(private_labels)


@hydra.main(config_path="configs", config_name="config.yaml", version_base="1.2")
def main(config: DictConfig) -> None:
    """Main function to train the encoder model using dual optimization with multi-privacy."""
    logging.basicConfig(level=logging.INFO)
    # Set random seed for reproducibility
    seed = config.seed
    set_seed(seed)
    configure_torch_backend()
    logging.info("Seed: %s", seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_params: ExperimentParams = load_experiment_params(config)

    # Initialize encoder model
    encoder_model: Encoder = create_encoder_model(
        model_name=experiment_params.encoder_params.encoder_model_name,
        model_params=experiment_params.encoder_params.encoder_model_params,
    )
    experiment_dir_path: Path = Path(HydraConfig.get().runtime.output_dir)
    print(str(experiment_dir_path))
    encoder_model.to(device)
    print(encoder_model)

    # Load the dataset using the proper data loading mechanism
    dataset_name = config.dataset.dataset_name
    
    if dataset_name == "content_multi_privacy":
        print("Loading Content dataset (multi-privacy setup)...")
        embeddings_path = Path(config.dataset.dataset_loc) / "facodec_content_embeddings.npy"
        emotion_labels_path = Path(config.dataset.dataset_loc) / "emotion_labels.npy"
        speaker_labels_path = Path(config.dataset.dataset_loc) / "speaker_labels.npy"
        
        # Load embeddings and both private labels
        embeddings = np.load(embeddings_path)
        emotion_labels = np.load(emotion_labels_path)
        speaker_labels = np.load(speaker_labels_path)
        
        # Convert to tensors
        embeddings = torch.tensor(embeddings, dtype=torch.float32)
        emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
        speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
        
        # Create multi-privacy dataset
        train_dataset = MultiPrivacyDataset(
            embeddings=embeddings,
            private_labels=[emotion_labels, speaker_labels],  # Both as private
        )
        validation_dataset = train_dataset  # Use same dataset for validation
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    # Use training dataset for now
    _dataset = train_dataset
    print(
        f"Dataset loaded: {_dataset.embeddings.shape}, "
        f"num_private_labels: {_dataset.num_private_labels}"
    )

    # Set the mine batch size
    if experiment_params.mine_params.mine_batch_size == -1:
        mine_batch_size = len(_dataset)

    # Create a dataloader
    data_loader = DataLoader(
        _dataset,
        batch_size=mine_batch_size,
        shuffle=True,
        num_workers=32,
        pin_memory=True,
    )

    dual_optimization = MultiPrivacyDualOptimizationEncoder(
        encoder_model=encoder_model,
        data_loader=data_loader,
        device=device,
        experiment_dir_path=Path(experiment_dir_path),
        mine_params=experiment_params.mine_params,
        encoder_params=experiment_params.encoder_params,
        beta=experiment_params.beta,
    )

    num_batches_final_mi = math.ceil(int(len(_dataset) / mine_batch_size))
    logging.info("Num batches Final MI: %s", num_batches_final_mi)

    # Train the encoder (multi-privacy setup)
    dual_optimization.train_encoder(
        num_batches_final_MI=num_batches_final_mi,
        include_privacy=True,
        include_utility=False,  # No utility loss - only minimize privacy
        gradient_batch_size=1,
    )

    # Save encoder weights
    encoder_save_path = experiment_dir_path / "encoder_weights"
    encoder_save_path.mkdir(parents=True, exist_ok=True)


class MultiPrivacyDualOptimizationEncoder(nn.Module):
    """
    Multi-Privacy Dual Optimization Encoder Model. 
    This model trains the encoder to minimize MI with multiple private labels.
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
        **kwargs,
    ) -> None:
        super().__init__()
        self.encoder_model = encoder_model

        self.data_loader: DataLoader = data_loader
        self.dataset: MultiPrivacyDataset = data_loader.dataset

        self.mine_params: MineParams = mine_params

        # Set the mine batch size if -1 passed
        if self.mine_params.mine_batch_size == -1:
            self.mine_params.mine_batch_size = len(self.dataset)

        self.encoder_params: EncoderParams = encoder_params
        self.experiment_dir_path: Path = experiment_dir_path

        self.encoder_learning_rate = encoder_params.encoder_learning_rate

        self.encoder_optimizer = torch.optim.Adam(
            self.encoder_model.parameters(),
            lr=self.encoder_learning_rate,
        )
        self.beta: float = beta
        # Define the device
        self.device: torch.device = device

        if kwargs.get("device_idx", None) is not None:
            self.device_idx: int = kwargs.get("device_idx", None)
        else:
            self.device_idx: int = 0

        self.num_workers: int = 0  # experiment_params.num_workers

        logging.info("Device: %s", self.device)

        self.epoch = 0

    def get_MINE(
        self,
        *,
        stats_network: nn.Module,
        device: torch.device,
    ) -> MutualInformationEstimator:
        # Define Mine model
        mi_estimator = Mine(stats_network, loss="mine").to(self.device)

        kwargs = {
            "mine": mi_estimator,
            "lr": 1e-3,
            "alpha": 0.1,  # Used as the ema weight in MINE
            # Determines how many mini batches (MINE iters) of gradients get accumulated before optimizer step gets applied
            # Meant to stabilize the MINE curve for [hopefully] better encoder training performance
        }

        model = MutualInformationEstimator(
            loss="mine",
            **kwargs,
        ).to(device)
        return model

    def get_transformed_data_and_loaders(
        self,
    ) -> Tuple[List[DataLoader], torch.Tensor]:
        # Get encoder transformed data
        transformed_embeddings: torch.Tensor = self.encoder_model(
            self.dataset.embeddings.float().to(self.device)
        )

        # Create dataloaders for each private label
        privacy_loaders = []
        for i, private_label in enumerate(self.dataset.private_labels):
            z_train_privacy_detached = TensorDataset(
                transformed_embeddings.detach().cpu(),
                private_label.detach(),
            )
            
            z_train_loader_privacy_detached = DataLoader(
                z_train_privacy_detached,
                self.mine_params.mine_batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )
            privacy_loaders.append(z_train_loader_privacy_detached)

        return privacy_loaders, transformed_embeddings

    def forward(
        self,
        *,
        num_batches_final_MI: int,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass for the multi-privacy dual optimization model

        Args:
            num_batches_final_MI (int): Number of batches to calculate the final MI estimate
            include_privacy (bool, optional): Include privacy in the training. Defaults to True.
            include_utility (bool, optional): Include utility in the training. Defaults to True.
            gradient_batch_size (int, optional): . Defaults to 1.

        Returns:
            Tuple[torch.Tensor, List[torch.Tensor]]: MI estimates for utility and privacy (list)
        """

        transformed_embeddings: torch.Tensor

        (
            privacy_loaders,
            transformed_embeddings,
        ) = self.get_transformed_data_and_loaders()

        # TODO: Fix this part
        # Get MINE model (sitting in Pytorch lightning module)
        model_MINE_utility: MutualInformationEstimator
        model_MINE_privacy_list: List[MutualInformationEstimator] = []

        MINE_utility_stats_network: nn.Module = self._get_utility_stats_network()
        MINE_privacy_stats_networks: List[nn.Module] = self._get_privacy_stats_networks()

        model_MINE_utility = self.get_MINE(
            stats_network=MINE_utility_stats_network,
            device=self.device,
        )

        # Create MINE models for each private label
        for i, stats_network in enumerate(MINE_privacy_stats_networks):
            model_MINE_privacy = self.get_MINE(
                stats_network=stats_network,
                device=self.device,
            )
            model_MINE_privacy_list.append(model_MINE_privacy)

        # Optimize MINE estimate, "train" MINE
        # pylint: disable=no-member
        last_mi_utility = torch.tensor(0)
        last_mi_privacy_list = []
        
        if include_utility:
            early_stop_callback = EarlyStopping(
                monitor="mi",
                patience=self.mine_params.mine_trainer_patience,
                mode="max",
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

            # Note: For multi-privacy setup, we might not use utility
            # This is kept for compatibility but won't be used

        if include_privacy:
            # Train MINE for each private label
            for i, (model_MINE_privacy, privacy_loader) in enumerate(zip(model_MINE_privacy_list, privacy_loaders)):
                early_stop_callback = EarlyStopping(
                    monitor="mi",
                    patience=self.mine_params.mine_trainer_patience,
                    mode="max",
                )

                logger_privacy = TensorBoardLogger(
                    str(self.experiment_dir_path),
                    name="MINE_logs",
                    version=f"privacy_{i}_{self.epoch}",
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
                    train_dataloaders=privacy_loader,
                )

                # Calculate MI for this private label
                private_label = self.dataset.private_labels[i]
                z_train_privacy = TensorDataset(transformed_embeddings, private_label)
                z_train_loader_privacy = DataLoader(
                    z_train_privacy,
                    self.mine_params.mine_batch_size,
                    shuffle=True,
                    num_workers=self.num_workers,
                )
                model_MINE_privacy.energy_loss.to(self.device)

                assert num_batches_final_MI <= math.ceil(
                    len(z_train_loader_privacy.dataset) / self.mine_params.mine_batch_size
                )
                sum_MI_privacy = 0
                privacy_it = iter(z_train_loader_privacy)
                for _ in range(num_batches_final_MI):
                    Tx: torch.Tensor
                    Sx: torch.Tensor
                    Tx, Sx = next(privacy_it)
                    Tx, Sx = Tx.to(self.device), Sx.to(self.device)
                    sum_MI_privacy += model_MINE_privacy.energy_loss(Tx, Sx)

                last_mi_privacy: torch.Tensor = -1 * sum_MI_privacy / num_batches_final_MI
                last_mi_privacy_list.append(last_mi_privacy)

        logging.info(
            "Final MI values: utility: %s, privacy: %s",
            last_mi_utility.item(),
            [mi.item() for mi in last_mi_privacy_list],
        )
        return last_mi_utility, last_mi_privacy_list

    def train_encoder(
        self,
        *,
        num_batches_final_MI: int = 100,
        include_privacy: bool = True,
        include_utility: bool = True,
        gradient_batch_size: int = 1,
    ) -> None:
        """
        Training function for the encoder model with multi-privacy.

        Args:
            num_batches_final_MI (int, optional): Number of batches to calculate the final MI estimate. Defaults to 100.
            include_privacy (bool, optional): Include privacy in the training. Defaults to True.
            include_utility (bool, optional): Include utility in the training. Defaults to True.
            gradient_batch_size (int, optional): . Defaults to 1.

        Returns:
            None
        """
        """K = MINE_BATCH_SIZE"""
        # Encoder's training params
        mi_utility: torch.Tensor
        mi_privacy_list: List[torch.Tensor]
        self.encoder_model.train()

        for epoch in range(self.encoder_params.num_enc_epochs):
            (
                mi_utility,
                mi_privacy_list,
            ) = self.forward(
                num_batches_final_MI=num_batches_final_MI,
                include_privacy=include_privacy,
                include_utility=include_utility,
                gradient_batch_size=gradient_batch_size,
            )
            self.encoder_optimizer.zero_grad()

            # Calculate the score (multi-privacy setup)
            if include_utility:
                loss: torch.Tensor = -mi_utility + self.beta * sum(mi_privacy_list)
            else:
                # Only minimize privacy loss (sum of all private labels)
                loss: torch.Tensor = sum(mi_privacy_list)
            
            loss.backward()
            self.encoder_optimizer.step()

            enc_save_dir = self.experiment_dir_path / "encoder_weights"

            if not enc_save_dir.exists():
                enc_save_dir.mkdir(parents=True, exist_ok=True)

            enc_save_path = enc_save_dir / f"model_{epoch}.pt"
            self._save_encoder_weights(enc_save_path)

            if include_utility:
                logging.info(
                    "====> Epoch: %s Utility MI I(T(x); L(x)): %s",
                    epoch,
                    round(mi_utility.item(), 8),
                )
            
            # Log privacy MI for each private label
            for i, mi_privacy in enumerate(mi_privacy_list):
                label_name = ["emotion", "speaker"][i] if i < 2 else f"private_{i}"
                logging.info(
                    "====> Epoch: %s Privacy MI I(T(x); %s(x)): %s",
                    epoch,
                    label_name,
                    round(mi_privacy.item(), 8),
                )
            
            logging.info("====> Epoch: %s Loss: %s", epoch, round(loss.item(), 8))

            self.epoch += 1

    def _get_utility_stats_network(self) -> MI_CalculatorModel:
        stats_network = create_mi_calculator_model(
            model_name=self.mine_params.utility_stats_network_model.model_name,
            model_params=self.mine_params.utility_stats_network_model.model_params,
        )
        return stats_network

    def _get_privacy_stats_networks(self) -> List[MI_CalculatorModel]:
        """Get stats networks for each private label."""
        stats_networks = []
        for i in range(self.dataset.num_private_labels):
            stats_network = create_mi_calculator_model(
                model_name=self.mine_params.privacy_stats_network_model.model_name,
                model_params=self.mine_params.privacy_stats_network_model.model_params,
            )
            stats_networks.append(stats_network)
        return stats_networks

    def _save_encoder_weights(self, model_path: Path) -> None:
        # Don't save the state dict since that doesn't include the model parameters + their gradients
        # Options were to save entire model or optimizer's state dict:
        # https://discuss.pytorch.org/t/how-to-save-the-requires-grad-state-of-the-weights/52906/6

        # Get the name of the parent dir of the model_path
        save_dir = model_path.parent

        logging.debug("Saving weights to %s", save_dir)

        # Save the state dict of the model
        torch.save(
            self.encoder_model.state_dict(),
            model_path,
        )

    def save_mi_scores(self, epoch: int) -> None:
        raise NotImplementedError


if __name__ == "__main__":
    main() 