#!/usr/bin/env python3
"""
Test script to verify that the data loading works correctly.
"""

import torch
from pathlib import Path
from src.data.mnli import load_mnli
from src.utils.config import MNLICombinationType

def test_data_loading():
    """Test that the MNLI data loading works correctly."""
    
    print("🧪 Testing MNLI data loading...")
    
    try:
        # Test data loading
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        train_dataset, validation_dataset = load_mnli(
            data_loc=Path("./data/processed"),
            st_model_name="all-MiniLM-L12-v2",
            device=device,
            combination_type=MNLICombinationType.CONCAT,
        )
        
        print("✅ Data loading successful!")
        print(f"   - Training dataset: {train_dataset.embeddings.shape}")
        print(f"   - Training labels: {train_dataset.label1.shape}, {train_dataset.label2.shape}")
        print(f"   - Validation dataset: {validation_dataset.embeddings.shape}")
        print(f"   - Validation labels: {validation_dataset.label1.shape}, {validation_dataset.label2.shape}")
        
        # Test a few samples
        print(f"\n📊 Sample data:")
        for i in range(3):
            embedding, label1, label2 = train_dataset[i]
            print(f"   Sample {i}: embedding shape {embedding.shape}, label1={label1}, label2={label2}")
        
        return True
        
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_data_loading() 