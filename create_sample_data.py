#!/usr/bin/env python3
"""
Script to create sample data for testing the wavshape project.
"""

import numpy as np
import os

def create_sample_data():
    """Create sample embeddings and labels for testing."""
    
    # Create data directory if it doesn't exist
    os.makedirs("data/processed", exist_ok=True)
    
    # Generate sample data
    num_samples = 1000
    embedding_dim = 512
    
    # Create random embeddings
    embeddings = np.random.randn(num_samples, embedding_dim).astype(np.float32)
    
    # Create random labels (binary classification)
    label1 = np.random.randint(0, 2, num_samples).astype(np.float32)
    label2 = np.random.randint(0, 2, num_samples).astype(np.float32)
    
    # Save the data
    np.save("data/processed/mnli_train_embeddings.npy", embeddings)
    np.save("data/processed/mnli_train_label1.npy", label1)
    np.save("data/processed/mnli_train_label2.npy", label2)
    
    print(f"Created sample data:")
    print(f"  - {num_samples} samples")
    print(f"  - {embedding_dim} dimensional embeddings")
    print(f"  - Binary labels (0 or 1)")
    print(f"  - Saved to data/processed/")

if __name__ == "__main__":
    create_sample_data() 