#!/usr/bin/env python3
"""
Robust WavShape training with scaled prosody features.
Uses lower learning rates and regularization to prevent over-compression.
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

class RobustEncoder(nn.Module):
    """Robust encoder with regularization to prevent over-compression."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)  # Add dropout for regularization
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class RobustMINE(nn.Module):
    """Robust MINE with better numerical stability."""
    def __init__(self, x_dim, y_dim, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(x_dim + y_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.running_mean = 0.0
        self.alpha = 0.01
        self.epsilon = 1e-8

    def forward(self, x_samples, y_samples):
        h = torch.relu(self.fc1(torch.cat([x_samples, y_samples], dim=-1)))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)

    def mi_est(self, x_samples, y_samples):
        T_joint = self.forward(x_samples, y_samples)
        
        sample_size = y_samples.shape[0]
        random_index = torch.randperm(sample_size).long()
        y_shuffle = y_samples[random_index]
        T_marginal = self.forward(x_samples, y_shuffle)

        # More conservative clamping
        T_joint = torch.clamp(T_joint, min=-20, max=20)
        T_marginal = torch.clamp(T_marginal, min=-20, max=20)
        
        # More stable MI calculation
        exp_marginal = torch.exp(T_marginal)
        exp_marginal_mean = exp_marginal.mean()
        
        # Update running mean for bias correction
        with torch.no_grad():
            if self.running_mean == 0:
                self.running_mean = exp_marginal_mean
            else:
                self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * exp_marginal_mean
        
        # Use running mean for stability
        mi_estimate = T_joint.mean() - torch.log(self.running_mean + self.epsilon)
        
        # Clamp final result more conservatively
        mi_estimate = torch.clamp(mi_estimate, min=-5, max=5)

        return mi_estimate, mi_estimate

def load_and_scale_prosody_data():
    """Load and scale prosody data to match VCTK characteristics."""
    logger.info("Loading and scaling prosody data...")
    
    # Load VCTK data for reference scaling
    vctk_dir = Path("/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main/data/vctk_real_demographics")
    vctk_embeddings = np.load(vctk_dir / "embeddings.npy")
    
    # Load prosody data
    prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    emotion_labels = np.load("extracted_prosody_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_prosody_embeddings/speaker_labels.npy")
    
    # Calculate scaling factor
    vctk_std = np.std(vctk_embeddings)
    prosody_std = np.std(prosody_embeddings)
    scale_factor = vctk_std / prosody_std
    
    # Scale prosody features
    scaled_prosody_embeddings = prosody_embeddings * scale_factor
    
    logger.info(f"Scale factor: {scale_factor:.4f}")
    logger.info(f"Scaled prosody std: {np.std(scaled_prosody_embeddings):.4f}")
    logger.info(f"Loaded {len(scaled_prosody_embeddings)} samples")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    logger.info(f"Speaker labels: {len(np.unique(speaker_labels))} unique speakers")
    
    return scaled_prosody_embeddings, emotion_labels, speaker_labels

def train_robust_wavshape(embeddings, emotion_labels, speaker_labels, device, epochs=100):
    """Train robust WavShape model with better stability."""
    logger.info("Training robust WavShape model...")
    
    # Create robust encoder
    encoder = RobustEncoder(
        input_dim=1024,  # prosody embedding dimension
        hidden_dim=256,
        output_dim=64
    ).to(device)
    
    # Create robust MINE models
    utility_mine = RobustMINE(64, 1).to(device)
    privacy_mine = RobustMINE(64, 1).to(device)
    
    # Use lower learning rates for stability
    encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=5e-4)  # Lower LR
    utility_mine_optimizer = torch.optim.Adam(utility_mine.parameters(), lr=5e-4)
    privacy_mine_optimizer = torch.optim.Adam(privacy_mine.parameters(), lr=5e-4)
    
    # Training loop with better stability
    utility_mi_history = []
    privacy_mi_history = []
    
    for epoch in range(epochs):
        # Get current embeddings
        with torch.no_grad():
            current_embeddings = encoder(embeddings.to(device))
        
        # Train utility MINE (maximize MI with emotion)
        utility_mine.train()
        for _ in range(5):  # Multiple iterations for stability
            utility_mine_optimizer.zero_grad()
            
            emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
            mi_est, _ = utility_mine.mi_est(current_embeddings, emotion_labels_float)
            utility_loss = -mi_est  # Maximize MI
            
            utility_loss.backward()
            torch.nn.utils.clip_grad_norm_(utility_mine.parameters(), max_norm=1.0)  # Gradient clipping
            utility_mine_optimizer.step()
        
        # Train privacy MINE (maximize MI with speaker)
        privacy_mine.train()
        for _ in range(5):  # Multiple iterations for stability
            privacy_mine_optimizer.zero_grad()
            
            speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
            mi_est, _ = privacy_mine.mi_est(current_embeddings, speaker_labels_float)
            privacy_loss = -mi_est  # Maximize MI
            
            privacy_loss.backward()
            torch.nn.utils.clip_grad_norm_(privacy_mine.parameters(), max_norm=1.0)  # Gradient clipping
            privacy_mine_optimizer.step()
        
        # Update encoder (minimize privacy MI, maximize utility MI)
        encoder.train()
        encoder_optimizer.zero_grad()
        
        current_embeddings = encoder(embeddings.to(device))
        
        # Get MI estimates
        emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
        speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
        
        utility_mi, _ = utility_mine.mi_est(current_embeddings, emotion_labels_float)
        privacy_mi, _ = privacy_mine.mi_est(current_embeddings, speaker_labels_float)
        
        # Encoder loss with regularization
        encoder_loss = -utility_mi + privacy_mi  # Maximize utility, minimize privacy
        
        # Add L2 regularization to prevent over-compression
        l2_reg = 0.01 * sum(p.pow(2.0).sum() for p in encoder.parameters())
        encoder_loss += l2_reg
        
        encoder_loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)  # Gradient clipping
        encoder_optimizer.step()
        
        # Store MI values
        utility_mi_history.append(utility_mi.item())
        privacy_mi_history.append(privacy_mi.item())
        
        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch}: Utility MI = {utility_mi.item():.4f}, Privacy MI = {privacy_mi.item():.4f}")
    
    return encoder, utility_mi_history, privacy_mi_history

def evaluate_performance(original_embeddings, refined_embeddings, emotion_labels, speaker_labels):
    """Evaluate classification performance."""
    logger.info("Evaluating performance...")
    
    # Convert to numpy
    orig_emb = original_embeddings.cpu().numpy()
    ref_emb = refined_embeddings.cpu().numpy()
    emotion_labels_np = emotion_labels.numpy()
    speaker_labels_np = speaker_labels.numpy()
    
    # Emotion classification (utility)
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    emotion_clf_orig.fit(X_train, y_train)
    emotion_acc_orig = emotion_clf_orig.score(X_test, y_test)
    
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_ref = LogisticRegression(random_state=42, max_iter=1000)
    emotion_clf_ref.fit(X_train, y_train)
    emotion_acc_ref = emotion_clf_ref.score(X_test, y_test)
    
    # Speaker classification (privacy)
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
    speaker_clf_orig.fit(X_train, y_train)
    speaker_acc_orig = speaker_clf_orig.score(X_test, y_test)
    
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_ref = LogisticRegression(random_state=42, max_iter=1000)
    speaker_clf_ref.fit(X_train, y_train)
    speaker_acc_ref = speaker_clf_ref.score(X_test, y_test)
    
    # MI estimates using correlation
    def estimate_mi_simple(embeddings, labels):
        correlations = []
        for i in range(min(20, embeddings.shape[1])):
            if isinstance(embeddings, torch.Tensor):
                emb_i = embeddings[:, i].numpy()
            else:
                emb_i = embeddings[:, i]
            if isinstance(labels, torch.Tensor):
                lab = labels.numpy()
            else:
                lab = labels
            corr, _ = pearsonr(emb_i, lab)
            correlations.append(abs(corr))
        return np.mean(correlations)
    
    mi_utility_orig = estimate_mi_simple(orig_emb, emotion_labels_np)
    mi_utility_ref = estimate_mi_simple(ref_emb, emotion_labels_np)
    mi_privacy_orig = estimate_mi_simple(orig_emb, speaker_labels_np)
    mi_privacy_ref = estimate_mi_simple(ref_emb, speaker_labels_np)
    
    results = {
        'emotion_accuracy_original': emotion_acc_orig,
        'emotion_accuracy_refined': emotion_acc_ref,
        'speaker_accuracy_original': speaker_acc_orig,
        'speaker_accuracy_refined': speaker_acc_ref,
        'mi_utility_original': mi_utility_orig,
        'mi_utility_refined': mi_utility_ref,
        'mi_privacy_original': mi_privacy_orig,
        'mi_privacy_refined': mi_privacy_ref,
    }
    
    return results

def plot_results(utility_mi_history, privacy_mi_history, results):
    """Plot the results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # MI over time
    axes[0, 0].plot(utility_mi_history, label='Utility MI (Emotion)', color='blue', linewidth=2)
    axes[0, 0].plot(privacy_mi_history, label='Privacy MI (Speaker)', color='red', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MI Value')
    axes[0, 0].set_title('MI Values Over Training (Robust Scaled Prosody)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Classification accuracy
    methods = ['Original', 'Refined']
    emotion_acc = [results['emotion_accuracy_original'], results['emotion_accuracy_refined']]
    speaker_acc = [results['speaker_accuracy_original'], results['speaker_accuracy_refined']]
    
    x = np.arange(len(methods))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, emotion_acc, width, label='Emotion (Utility)', alpha=0.7, color='blue')
    axes[0, 1].bar(x + width/2, speaker_acc, width, label='Speaker (Privacy)', alpha=0.7, color='red')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Classification Accuracy')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(methods)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # MI values
    mi_utility = [results['mi_utility_original'], results['mi_utility_refined']]
    mi_privacy = [results['mi_privacy_original'], results['mi_privacy_refined']]
    
    axes[1, 0].bar(x - width/2, mi_utility, width, label='Utility MI (Emotion)', alpha=0.7, color='blue')
    axes[1, 0].bar(x + width/2, mi_privacy, width, label='Privacy MI (Speaker)', alpha=0.7, color='red')
    axes[1, 0].set_ylabel('MI Value')
    axes[1, 0].set_title('MI Values')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(methods)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Summary metrics
    utility_preservation = results['emotion_accuracy_refined'] / results['emotion_accuracy_original']
    privacy_protection = 1 - (results['speaker_accuracy_refined'] / results['speaker_accuracy_original'])
    
    metrics = ['Utility\nPreservation', 'Privacy\nProtection']
    values = [utility_preservation, privacy_protection]
    
    bars = axes[1, 1].bar(metrics, values, alpha=0.7, color=['blue', 'red'])
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('WavShape Performance')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('robust_scaled_prosody_wavshape_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function."""
    print("=== ROBUST SCALED PROSODY WAVSHAPE ===")
    print("Task: Emotion (Utility) vs Speaker (Privacy)")
    print("Features: Scaled FACodec Prosody Embeddings with Robust Training")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load and scale data
    embeddings, emotion_labels, speaker_labels = load_and_scale_prosody_data()
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    
    # Train robust WavShape
    encoder, utility_mi_history, privacy_mi_history = train_robust_wavshape(
        embeddings, emotion_labels, speaker_labels, device, epochs=100
    )
    
    # Get refined embeddings
    with torch.no_grad():
        refined_embeddings = encoder(embeddings.to(device))
    
    # Evaluate performance
    results = evaluate_performance(embeddings, refined_embeddings, emotion_labels, speaker_labels)
    
    # Print results
    print("\n=== RESULTS ===")
    print(f"Emotion Accuracy: {results['emotion_accuracy_original']:.3f} → {results['emotion_accuracy_refined']:.3f}")
    print(f"Speaker Accuracy: {results['speaker_accuracy_original']:.3f} → {results['speaker_accuracy_refined']:.3f}")
    print(f"Utility MI: {results['mi_utility_original']:.3f} → {results['mi_utility_refined']:.3f}")
    print(f"Privacy MI: {results['mi_privacy_original']:.3f} → {results['mi_privacy_refined']:.3f}")
    
    utility_preservation = results['emotion_accuracy_refined'] / results['emotion_accuracy_original']
    privacy_protection = 1 - (results['speaker_accuracy_refined'] / results['speaker_accuracy_original'])
    
    print(f"\nUtility Preservation: {utility_preservation:.3f}")
    print(f"Privacy Protection: {privacy_protection:.3f}")
    
    # Check if MI values are positive
    print(f"\n=== MI VALUE CHECK ===")
    print(f"Final Utility MI: {utility_mi_history[-1]:.4f}")
    print(f"Final Privacy MI: {privacy_mi_history[-1]:.4f}")
    
    if utility_mi_history[-1] > 0:
        print("✓ Utility MI is positive!")
    else:
        print("✗ Utility MI is still negative")
        
    if privacy_mi_history[-1] > 0:
        print("✓ Privacy MI is positive!")
    else:
        print("✗ Privacy MI is still negative")
    
    # Plot results
    plot_results(utility_mi_history, privacy_mi_history, results)
    
    print("\n=== CONCLUSION ===")
    if utility_mi_history[-1] > 0 and privacy_mi_history[-1] > 0:
        print("✓ SUCCESS: Robust training with scaled prosody features works!")
        print("The combination of scaling and robust training resolves the issues.")
    else:
        print("The MI values are still problematic. May need different approach.")

if __name__ == "__main__":
    main()
