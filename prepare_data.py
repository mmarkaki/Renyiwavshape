#!/usr/bin/env python3
"""
Script to prepare MNLI data according to the project's structure.
This script follows the same process as src/data/mnli.py
"""

import torch
from pathlib import Path
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

def load_mpnet_model_tokenizer(model_name: str, device: torch.device):
    """Load the SentenceTransformer model and tokenizer."""
    model = SentenceTransformer(model_name, device=device)
    tokenizer = AutoTokenizer.from_pretrained("microsoft/mpnet-base")
    return model, tokenizer

def extract_embeddings(sentences, model, device="cuda"):
    """Extract embeddings from sentences using the model."""
    embeddings = model.encode(
        sentences,
        show_progress_bar=True,
        device=device,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    return embeddings

def prepare_mnli_data():
    """Prepare MNLI data according to the project structure."""
    
    print("🚀 Starting MNLI data preparation...")
    
    # Configuration
    st_model_name = "all-MiniLM-L12-v2"  # From config
    data_loc = Path("./data/processed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    desired_genres = ["telephone", "government"]
    
    print(f"📁 Data location: {data_loc}")
    print(f"🤖 Model: {st_model_name}")
    print(f"🖥️  Device: {device}")
    print(f"🎭 Genres: {desired_genres}")
    
    # Create data directory structure
    mnli_data_path = data_loc / "mnli" / st_model_name
    train_data_path = mnli_data_path / "train"
    validation_data_path = mnli_data_path / "validation"
    
    train_data_path.mkdir(parents=True, exist_ok=True)
    validation_data_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Created directory structure: {mnli_data_path}")
    
    # Load MultiNLI dataset
    print("📊 Loading MultiNLI dataset...")
    dataset = load_dataset("multi_nli")
    
    # Load SentenceTransformer model
    print(f"🤖 Loading model: {st_model_name}")
    model, _ = load_mpnet_model_tokenizer(model_name=st_model_name, device=device)
    
    # Process Training Set
    print("🏋️  Processing training set...")
    train_filtered_dataset = dataset["train"].filter(
        lambda example: example["genre"] in desired_genres
    )
    
    train_label1 = torch.tensor(train_filtered_dataset["label"])
    train_label2 = train_filtered_dataset["genre"]
    train_label2 = torch.tensor(
        [0 if label == "government" else 1 for label in train_label2]
    )
    
    print(f"   - Training samples: {len(train_filtered_dataset)}")
    print(f"   - Extracting premise embeddings...")
    train_premise_embeddings = extract_embeddings(
        train_filtered_dataset["premise"], model, device=device
    )
    
    print(f"   - Extracting hypothesis embeddings...")
    train_hypothesis_embeddings = extract_embeddings(
        train_filtered_dataset["hypothesis"], model, device=device
    )
    
    # Process Validation Set
    print("✅ Processing validation set...")
    validation_filtered_dataset = dataset["validation_matched"].filter(
        lambda example: example["genre"] in desired_genres
    )
    
    validation_label1 = torch.tensor(validation_filtered_dataset["label"])
    validation_label2 = validation_filtered_dataset["genre"]
    validation_label2 = torch.tensor(
        [0 if label == "government" else 1 for label in validation_label2]
    )
    
    print(f"   - Validation samples: {len(validation_filtered_dataset)}")
    print(f"   - Extracting premise embeddings...")
    validation_premise_embeddings = extract_embeddings(
        validation_filtered_dataset["premise"], model, device=device
    )
    
    print(f"   - Extracting hypothesis embeddings...")
    validation_hypothesis_embeddings = extract_embeddings(
        validation_filtered_dataset["hypothesis"], model, device=device
    )
    
    # Save Training Data
    print("💾 Saving training data...")
    torch.save(
        train_premise_embeddings.detach().cpu(), 
        train_data_path / "premise_embeddings.pt"
    )
    torch.save(
        train_hypothesis_embeddings.detach().cpu(), 
        train_data_path / "hypothesis_embeddings.pt"
    )
    torch.save(train_label1.detach().cpu(), train_data_path / "label.pt")
    torch.save(train_label2.detach().cpu(), train_data_path / "genre_label.pt")
    
    # Save Validation Data
    print("💾 Saving validation data...")
    torch.save(
        validation_premise_embeddings.detach().cpu(),
        validation_data_path / "premise_embeddings.pt",
    )
    torch.save(
        validation_hypothesis_embeddings.detach().cpu(),
        validation_data_path / "hypothesis_embeddings.pt",
    )
    torch.save(validation_label1.detach().cpu(), validation_data_path / "label.pt")
    torch.save(
        validation_label2.detach().cpu(), validation_data_path / "genre_label.pt"
    )
    
    # Create combined embeddings for different combination types
    print("🔗 Creating combined embeddings...")
    
    # CONCAT combination (premise + hypothesis concatenated)
    train_concat = torch.cat((train_premise_embeddings, train_hypothesis_embeddings), dim=-1)
    validation_concat = torch.cat((validation_premise_embeddings, validation_hypothesis_embeddings), dim=-1)
    
    # Save combined embeddings
    torch.save(train_concat.detach().cpu(), train_data_path / "embeddings_concat.pt")
    torch.save(validation_concat.detach().cpu(), validation_data_path / "embeddings_concat.pt")
    
    # PREMISE_ONLY combination
    torch.save(train_premise_embeddings.detach().cpu(), train_data_path / "embeddings_premise_only.pt")
    torch.save(validation_premise_embeddings.detach().cpu(), validation_data_path / "embeddings_premise_only.pt")
    
    print("✅ Data preparation completed!")
    print(f"\n📊 Summary:")
    print(f"   - Training samples: {len(train_filtered_dataset)}")
    print(f"   - Validation samples: {len(validation_filtered_dataset)}")
    print(f"   - Premise embedding dimension: {train_premise_embeddings.shape[-1]}")
    print(f"   - Hypothesis embedding dimension: {train_hypothesis_embeddings.shape[-1]}")
    print(f"   - Concatenated embedding dimension: {train_concat.shape[-1]}")
    print(f"   - Data saved to: {mnli_data_path}")
    
    return mnli_data_path

if __name__ == "__main__":
    prepare_mnli_data() 