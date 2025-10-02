#!/usr/bin/env python3
"""
Test the fixed WavShape training to see if MI values are now positive.
"""

import torch
import numpy as np
from pathlib import Path
import sys
import logging

# Add current directory to path
sys.path.append('.')

from src.dual_optimization_encoder_renyi import DualOptimizationEncoderRenyi
from src.models.encoder import Encoder
from src.data.utils import TexShapeDataset
from src.utils.config import ExperimentParams, MineParams, EncoderParams

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_data():
    """Create simple test data."""
    torch.manual_seed(42)
    n_samples = 100
    embedding_dim = 10
    n_utility_classes = 2
    n_privacy_classes = 3
    
    # Create correlated data
    embeddings = torch.randn(n_samples, embedding_dim)
    utility_labels = torch.randint(0, n_utility_classes, (n_samples,))
    privacy_labels = torch.randint(0, n_privacy_classes, (n_samples,))
    
    # Make utility labels correlated with embeddings
    utility_labels = (embeddings[:, 0] > 0).long()
    
    # Make privacy labels correlated with embeddings
    privacy_labels = (embeddings[:, 1] > 0).long()
    
    dataset = TexShapeDataset(
        embeddings=embeddings,
        label1=utility_labels,
        label2=privacy_labels
    )
    
    return dataset

def test_fixed_training():
    """Test the fixed training loop."""
    print("Testing fixed WavShape training...")
    
    # Create test data
    dataset = create_test_data()
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Create encoder
    encoder = Encoder(
        input_dim=10,
        hidden_dims=[64, 32],
        out_dim=5
    )
    
    # Create experiment params
    mine_params = MineParams(
        utility_stats_network_model_name="MINE_Model",
        utility_stats_network_model_params={"in_dim": 5, "hidden_dims": [32, 16]},
        privacy_stats_network_model_name="MINE_Model", 
        privacy_stats_network_model_params={"in_dim": 5, "hidden_dims": [32, 16]},
        use_prev_epochs_mi_model=False,
        mine_batch_size=32,
        mine_epochs_privacy=5,
        mine_epochs_utility=5,
        mine_trainer_patience=10
    )
    
    encoder_params = EncoderParams(
        encoder_model_name="DenseEncoder",
        encoder_model_params={"in_dim": 10, "hidden_dims": [64, 32], "out_dim": 5},
        num_enc_epochs=5,
        encoder_learning_rate=0.001
    )
    
    experiment_params = ExperimentParams(
        experiment_type="utility+privacy",
        mine_params=mine_params,
        encoder_params=encoder_params,
        beta=1.0
    )
    
    # Create dual optimization model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualOptimizationEncoderRenyi(
        experiment_params=experiment_params,
        encoder_model=encoder,
        data_loader=data_loader,
        device=device,
        experiment_dir_path=Path("test_experiment")
    )
    
    # Run training
    print("Starting training...")
    model.train_encoder(
        num_batches_final_MI=1,
        include_privacy=True,
        include_utility=True,
        gradient_batch_size=1
    )
    
    print("Training completed!")

if __name__ == "__main__":
    test_fixed_training()
