#!/usr/bin/env python3
"""
Test MI estimation with VCTK data to validate our methods work correctly.
This uses the already processed VCTK data with real demographics.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleMINE(nn.Module):
    """Simple MINE implementation for testing."""
    def __init__(self, x_dim, y_dim, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + y_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.running_mean = 0.0
        self.alpha = 0.01  # EMA decay rate

    def forward(self, x_samples, y_samples):
        h = torch.relu(self.fc1(torch.cat([x_samples, y_samples], dim=-1)))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)

    def mi_est(self, x_samples, y_samples):
        # Joint samples
        T_joint = self.forward(x_samples, y_samples)

        # Marginal samples (shuffled y)
        sample_size = y_samples.shape[0]
        random_index = torch.randperm(sample_size).long()
        y_shuffle = y_samples[random_index]
        T_marginal = self.forward(x_samples, y_shuffle)

        # MINE objective with numerical stability
        T_joint = torch.clamp(T_joint, min=-50, max=50)
        T_marginal = torch.clamp(T_marginal, min=-50, max=50)
        
        # Compute MI estimate
        mi_estimate = T_joint.mean() - torch.log(torch.exp(T_marginal).mean() + 1e-8)

        # Update running mean for bias correction (EMA)
        with torch.no_grad():
            current_mean = torch.exp(T_marginal).mean()
            if self.running_mean == 0:
                self.running_mean = current_mean
            else:
                self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * current_mean
        
        # Bias correction for the second term
        second_term_biased = torch.log(self.running_mean + 1e-8)
        mi_estimate_biased = T_joint.mean() - second_term_biased

        # Clamp final result to prevent inf
        mi_estimate_biased = torch.clamp(mi_estimate_biased, min=-10, max=10)

        return mi_estimate_biased, mi_estimate

def load_vctk_data():
    """Load VCTK data with real demographics."""
    logger.info("Loading VCTK data...")
    
    data_dir = Path("/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main/data/vctk_real_demographics")
    
    embeddings = np.load(data_dir / "embeddings.npy")
    age_labels = np.load(data_dir / "age_labels.npy")
    gender_labels = np.load(data_dir / "gender_labels.npy")
    accent_labels = np.load(data_dir / "accent_labels.npy")
    speaker_labels = np.load(data_dir / "speaker_labels.npy")
    
    logger.info(f"Loaded {len(embeddings)} VCTK samples")
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"Age labels: {np.unique(age_labels)}")
    logger.info(f"Gender labels: {np.unique(gender_labels)}")
    logger.info(f"Accent labels: {np.unique(accent_labels)}")
    logger.info(f"Speaker labels: {len(np.unique(speaker_labels))} unique speakers")
    
    return embeddings, age_labels, gender_labels, accent_labels, speaker_labels

def test_mi_estimation(embeddings, labels, label_name, device, epochs=100):
    """Test MI estimation with a specific label."""
    logger.info(f"Testing MI estimation with {label_name}...")
    
    # Convert labels to numeric if they're strings
    if labels.dtype.kind in ['U', 'S']:  # Unicode or byte string
        unique_labels = np.unique(labels)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        labels_numeric = np.array([label_map[label] for label in labels])
    else:
        labels_numeric = labels
    
    # Convert to torch tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    labels_tensor = torch.tensor(labels_numeric, dtype=torch.float32).unsqueeze(1).to(device)
    
    # Create MINE model
    mine = SimpleMINE(embeddings.shape[1], 1).to(device)
    optimizer = torch.optim.Adam(mine.parameters(), lr=1e-3)
    
    # Training loop
    mi_history = []
    
    for epoch in range(epochs):
        mine.train()
        optimizer.zero_grad()
        
        mi_est, _ = mine.mi_est(embeddings_tensor, labels_tensor)
        loss = -mi_est  # Maximize MI
        
        loss.backward()
        optimizer.step()
        
        mi_history.append(mi_est.item())
        
        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch}: MI = {mi_est.item():.4f}")
    
    return mi_history

def test_classification(embeddings, labels, label_name):
    """Test classification performance."""
    logger.info(f"Testing {label_name} classification...")
    
    # Convert labels to numeric if they're strings
    if labels.dtype.kind in ['U', 'S']:  # Unicode or byte string
        unique_labels = np.unique(labels)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        labels_numeric = np.array([label_map[label] for label in labels])
    else:
        labels_numeric = labels
    
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels_numeric, test_size=0.3, random_state=42
    )
    
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    
    logger.info(f"{label_name} classification accuracy: {accuracy:.3f}")
    return accuracy

def test_correlations(embeddings, labels, label_name):
    """Test correlations between embeddings and labels."""
    logger.info(f"Testing {label_name} correlations...")
    
    # Convert labels to numeric if they're strings
    if labels.dtype.kind in ['U', 'S']:  # Unicode or byte string
        unique_labels = np.unique(labels)
        label_map = {label: i for i, label in enumerate(unique_labels)}
        labels_numeric = np.array([label_map[label] for label in labels])
    else:
        labels_numeric = labels
    
    correlations = []
    for i in range(min(20, embeddings.shape[1])):
        corr, _ = pearsonr(embeddings[:, i], labels_numeric)
        correlations.append(abs(corr))
    
    avg_corr = np.mean(correlations)
    max_corr = np.max(correlations)
    
    logger.info(f"{label_name} - Average correlation: {avg_corr:.4f}")
    logger.info(f"{label_name} - Max correlation: {max_corr:.4f}")
    
    return avg_corr, max_corr

def main():
    """Main function to test VCTK MI estimation."""
    print("=== VCTK MI ESTIMATION VALIDATION ===")
    print("Testing MI estimation with VCTK data to validate our methods")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load VCTK data
    embeddings, age_labels, gender_labels, accent_labels, speaker_labels = load_vctk_data()
    
    # Test different label types
    label_tests = [
        (gender_labels, "Gender"),
        (age_labels, "Age"),
        (accent_labels, "Accent"),
        (speaker_labels, "Speaker")
    ]
    
    results = {}
    
    for labels, label_name in label_tests:
        print(f"\n=== TESTING {label_name.upper()} ===")
        
        # Test correlations
        avg_corr, max_corr = test_correlations(embeddings, labels, label_name)
        
        # Test classification
        accuracy = test_classification(embeddings, labels, label_name)
        
        # Test MI estimation
        mi_history = test_mi_estimation(embeddings, labels, label_name, device, epochs=50)
        
        results[label_name] = {
            'avg_correlation': avg_corr,
            'max_correlation': max_corr,
            'classification_accuracy': accuracy,
            'final_mi': mi_history[-1],
            'mi_history': mi_history
        }
        
        print(f"Final MI for {label_name}: {mi_history[-1]:.4f}")
    
    # Summary
    print("\n=== SUMMARY ===")
    print("Label\t\tAvg Corr\tMax Corr\tAccuracy\tFinal MI")
    print("-" * 70)
    
    for label_name, result in results.items():
        print(f"{label_name:8}\t{result['avg_correlation']:.4f}\t\t{result['max_correlation']:.4f}\t\t{result['classification_accuracy']:.3f}\t\t{result['final_mi']:.4f}")
    
    # Check if MI values are positive
    print(f"\n=== MI VALUE CHECK ===")
    positive_mi_count = 0
    for label_name, result in results.items():
        if result['final_mi'] > 0:
            print(f"✓ {label_name} MI is positive: {result['final_mi']:.4f}")
            positive_mi_count += 1
        else:
            print(f"✗ {label_name} MI is negative: {result['final_mi']:.4f}")
    
    print(f"\nPositive MI values: {positive_mi_count}/{len(results)}")
    
    if positive_mi_count > 0:
        print("✓ MI estimation is working correctly with VCTK data!")
        print("The issue with prosody features might be data-specific.")
    else:
        print("✗ MI estimation is not working correctly even with VCTK data.")
        print("There might be a fundamental issue with our MINE implementation.")
    
    # Plot MI convergence
    plt.figure(figsize=(12, 8))
    for i, (label_name, result) in enumerate(results.items()):
        plt.subplot(2, 2, i+1)
        plt.plot(result['mi_history'])
        plt.title(f'{label_name} MI Convergence')
        plt.xlabel('Epoch')
        plt.ylabel('MI Value')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('vctk_mi_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()
