#!/usr/bin/env python3
"""
Test script to verify that all components of the wavshape project are working.
"""

import torch
import numpy as np
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import hydra
        from omegaconf import DictConfig
        from pytorch_lightning import Trainer
        from src.data.utils import TexShapeDataset
        from src.dual_optimization_encoder import DualOptimizationEncoder
        from src.mine import Mine, MutualInformationEstimator
        from src.models import models_to_train
        from src.models.models_to_train import Encoder, MI_CalculatorModel
        from src.models.utils import create_encoder_model, create_mi_calculator_model
        from src.utils.config import (
            EncoderParams,
            ExperimentParams,
            MineParams,
            load_experiment_params,
        )
        from src.utils.general import configure_torch_backend, set_seed
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_data_loading():
    """Test that the sample data can be loaded."""
    print("\nTesting data loading...")
    
    try:
        # Load the sample data
        embeddings = np.load("data/processed/mnli_train_embeddings.npy")
        label1 = np.load("data/processed/mnli_train_label1.npy")
        label2 = np.load("data/processed/mnli_train_label2.npy")
        
        print(f"✅ Data loaded successfully:")
        print(f"   - Embeddings shape: {embeddings.shape}")
        print(f"   - Label1 shape: {label1.shape}")
        print(f"   - Label2 shape: {label2.shape}")
        
        # Test creating the dataset
        embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
        label1_tensor = torch.tensor(label1, dtype=torch.float32)
        label2_tensor = torch.tensor(label2, dtype=torch.float32)
        
        dataset = TexShapeDataset(embeddings=embeddings_tensor, label1=label1_tensor, label2=label2_tensor)
        print(f"✅ Dataset created successfully with {len(dataset)} samples")
        
        return True
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        return False

def test_model_creation():
    """Test that models can be created."""
    print("\nTesting model creation...")
    
    try:
        # Test encoder model creation
        encoder_model = create_encoder_model(
            model_name="DenseEncoder",
            model_params={"in_dim": 512, "hidden_dims": [256, 128], "out_dim": 64}
        )
        print("✅ Encoder model created successfully")
        
        # Test MI calculator model creation
        mi_model = create_mi_calculator_model(
            model_name="MINE_Model",
            model_params={"in_dim": 65, "hidden_dims": [64, 32]}
        )
        print("✅ MI calculator model created successfully")
        
        return True
    except Exception as e:
        print(f"❌ Model creation error: {e}")
        return False

def test_configuration():
    """Test that configuration can be loaded."""
    print("\nTesting configuration...")
    
    try:
        import hydra
        from omegaconf import DictConfig
        
        # Test basic config loading
        with hydra.initialize_config_dir(version_base="1.2", config_dir="configs"):
            config = hydra.compose(config_name="config.yaml")
        
        print("✅ Configuration loaded successfully")
        print(f"   - Seed: {config.seed}")
        print(f"   - Dataset: {config.dataset.dataset_name}")
        print(f"   - Encoder: {config.encoder.encoder_model_name}")
        
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing wavshape project setup...\n")
    
    tests = [
        test_imports,
        test_data_loading,
        test_model_creation,
        test_configuration
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print(f"\n📊 Test Results: {sum(results)}/{len(results)} tests passed")
    
    if all(results):
        print("🎉 All tests passed! The project is ready to use.")
        print("\nTo run the project:")
        print("  ./run.sh                    # Run with default settings")
        print("  ./run.sh --help             # Show all options")
        print("  ./run.sh dataset=corona     # Use different dataset")
    else:
        print("❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main() 