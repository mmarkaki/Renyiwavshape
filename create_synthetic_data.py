#!/usr/bin/env python3
"""
Script to create synthetic data in the correct format for the wavshape project.
This creates data that matches the MNLI structure but with synthetic embeddings.
"""

import torch
import numpy as np
from pathlib import Path

def create_synthetic_mnli_data():
    """Create synthetic MNLI data in the correct format."""
    
    print("🚀 Creating synthetic MNLI data...")
    
    # Configuration
    st_model_name = "all-MiniLM-L12-v2"
    data_loc = Path("./data/processed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create data directory structure
    mnli_data_path = data_loc / "mnli" / st_model_name
    train_data_path = mnli_data_path / "train"
    validation_data_path = mnli_data_path / "validation"
    
    train_data_path.mkdir(parents=True, exist_ok=True)
    validation_data_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Created directory structure: {mnli_data_path}")
    
    # Generate synthetic data
    # MNLI has 3 labels: 0 (entailment), 1 (neutral), 2 (contradiction)
    # We'll use genres: 0 (government), 1 (telephone)
    
    # Training data
    num_train_samples = 5000
    embedding_dim = 384  # all-MiniLM-L12-v2 produces 384-dimensional embeddings
    
    print(f"🏋️  Generating training data ({num_train_samples} samples)...")
    
    # Generate synthetic embeddings (premise and hypothesis)
    train_premise_embeddings = torch.randn(num_train_samples, embedding_dim, dtype=torch.float32)
    train_hypothesis_embeddings = torch.randn(num_train_samples, embedding_dim, dtype=torch.float32)
    
    # Generate labels
    train_label1 = torch.randint(0, 3, (num_train_samples,), dtype=torch.long)  # MNLI labels
    train_label2 = torch.randint(0, 2, (num_train_samples,), dtype=torch.long)  # Genre labels
    
    # Validation data
    num_val_samples = 1000
    print(f"✅ Generating validation data ({num_val_samples} samples)...")
    
    validation_premise_embeddings = torch.randn(num_val_samples, embedding_dim, dtype=torch.float32)
    validation_hypothesis_embeddings = torch.randn(num_val_samples, embedding_dim, dtype=torch.float32)
    
    validation_label1 = torch.randint(0, 3, (num_val_samples,), dtype=torch.long)
    validation_label2 = torch.randint(0, 2, (num_val_samples,), dtype=torch.long)
    
    # Save Training Data
    print("💾 Saving training data...")
    torch.save(train_premise_embeddings, train_data_path / "premise_embeddings.pt")
    torch.save(train_hypothesis_embeddings, train_data_path / "hypothesis_embeddings.pt")
    torch.save(train_label1, train_data_path / "label.pt")
    torch.save(train_label2, train_data_path / "genre_label.pt")
    
    # Save Validation Data
    print("💾 Saving validation data...")
    torch.save(validation_premise_embeddings, validation_data_path / "premise_embeddings.pt")
    torch.save(validation_hypothesis_embeddings, validation_data_path / "hypothesis_embeddings.pt")
    torch.save(validation_label1, validation_data_path / "label.pt")
    torch.save(validation_label2, validation_data_path / "genre_label.pt")
    
    # Create combined embeddings for different combination types
    print("🔗 Creating combined embeddings...")
    
    # CONCAT combination (premise + hypothesis concatenated)
    train_concat = torch.cat((train_premise_embeddings, train_hypothesis_embeddings), dim=-1)
    validation_concat = torch.cat((validation_premise_embeddings, validation_hypothesis_embeddings), dim=-1)
    
    # Save combined embeddings
    torch.save(train_concat, train_data_path / "embeddings_concat.pt")
    torch.save(validation_concat, validation_data_path / "embeddings_concat.pt")
    
    # PREMISE_ONLY combination
    torch.save(train_premise_embeddings, train_data_path / "embeddings_premise_only.pt")
    torch.save(validation_premise_embeddings, validation_data_path / "embeddings_premise_only.pt")
    
    print("✅ Synthetic data creation completed!")
    print(f"\n📊 Summary:")
    print(f"   - Training samples: {num_train_samples}")
    print(f"   - Validation samples: {num_val_samples}")
    print(f"   - Embedding dimension: {embedding_dim}")
    print(f"   - Concatenated embedding dimension: {train_concat.shape[-1]}")
    print(f"   - Data saved to: {mnli_data_path}")
    
    return mnli_data_path

if __name__ == "__main__":
    create_synthetic_mnli_data() 