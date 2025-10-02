#!/usr/bin/env python3
"""
Fixed Epoch Analysis for Timbre WavShape with proper data scaling and convergence.
This repeats the previous analysis but with the convergence issues fixed.
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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
        self.dropout = nn.Dropout(0.1)
        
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

        # Conservative clamping for timbre features
        T_joint = torch.clamp(T_joint, min=-20, max=20)
        T_marginal = torch.clamp(T_marginal, min=-20, max=20)
        
        # Stable MI calculation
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
        
        # Conservative clamping
        mi_estimate = torch.clamp(mi_estimate, min=-5, max=5)

        return mi_estimate, mi_estimate

def load_timbre_data():
    """Load timbre features and labels."""
    logger.info("Loading timbre data...")
    
    timbre_embeddings = np.load("extracted_timbre_embeddings/facodec_embeddings.npy")
    emotion_labels = np.load("extracted_timbre_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_timbre_embeddings/speaker_labels.npy")
    
    logger.info(f"Loaded {len(timbre_embeddings)} samples")
    logger.info(f"Embeddings shape: {timbre_embeddings.shape}")
    logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    
    return timbre_embeddings, speaker_labels, emotion_labels

def evaluate_at_epoch_fixed(encoder, embeddings, speaker_labels, emotion_labels, epoch_num):
    """Evaluate performance at a specific epoch with proper data scaling."""
    logger.info(f"Evaluating performance at epoch {epoch_num} with data scaling...")
    
    # Get embeddings at this epoch
    with torch.no_grad():
        refined_embeddings = encoder(embeddings)
    
    # Convert to numpy
    orig_emb = embeddings.cpu().numpy()
    ref_emb = refined_embeddings.cpu().numpy()
    speaker_labels_np = speaker_labels.numpy()
    emotion_labels_np = emotion_labels.numpy()
    
    # Scale the data to fix convergence warnings
    scaler_orig = StandardScaler()
    scaler_ref = StandardScaler()
    
    # Scale original embeddings
    orig_emb_scaled = scaler_orig.fit_transform(orig_emb)
    ref_emb_scaled = scaler_ref.fit_transform(ref_emb)
    
    # Speaker classification (utility task) - Original
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb_scaled, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_orig = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    speaker_clf_orig.fit(X_train, y_train)
    speaker_acc_orig = speaker_clf_orig.score(X_test, y_test)
    
    # Speaker classification (utility task) - Refined
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb_scaled, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_ref = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    speaker_clf_ref.fit(X_train, y_train)
    speaker_acc_ref = speaker_clf_ref.score(X_test, y_test)
    
    # Emotion classification (privacy task) - Original
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb_scaled, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_orig = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    emotion_clf_orig.fit(X_train, y_train)
    emotion_acc_orig = emotion_clf_orig.score(X_test, y_test)
    
    # Emotion classification (privacy task) - Refined
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb_scaled, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_ref = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    emotion_clf_ref.fit(X_train, y_train)
    emotion_acc_ref = emotion_clf_ref.score(X_test, y_test)
    
    # MI estimates using correlation (on scaled data)
    def estimate_mi_simple(embeddings, labels):
        correlations = []
        for i in range(min(20, embeddings.shape[1])):
            corr, _ = pearsonr(embeddings[:, i], labels)
            correlations.append(abs(corr))
        return np.mean(correlations)
    
    mi_utility_orig = estimate_mi_simple(orig_emb_scaled, speaker_labels_np)
    mi_utility_ref = estimate_mi_simple(ref_emb_scaled, speaker_labels_np)
    mi_privacy_orig = estimate_mi_simple(orig_emb_scaled, emotion_labels_np)
    mi_privacy_ref = estimate_mi_simple(ref_emb_scaled, emotion_labels_np)
    
    utility_preservation = speaker_acc_ref / speaker_acc_orig
    privacy_protection = 1 - (emotion_acc_ref / emotion_acc_orig)
    emotion_reduction = emotion_acc_orig - emotion_acc_ref
    
    results = {
        'epoch': epoch_num,
        'speaker_accuracy_original': speaker_acc_orig,
        'speaker_accuracy_refined': speaker_acc_ref,
        'emotion_accuracy_original': emotion_acc_orig,
        'emotion_accuracy_refined': emotion_acc_ref,
        'mi_utility_original': mi_utility_orig,
        'mi_utility_refined': mi_utility_ref,
        'mi_privacy_original': mi_privacy_orig,
        'mi_privacy_refined': mi_privacy_ref,
        'utility_preservation': utility_preservation,
        'privacy_protection': privacy_protection,
        'emotion_reduction': emotion_reduction,
    }
    
    return results

def train_and_analyze_epochs_fixed(embeddings, speaker_labels, emotion_labels, device, max_epochs=150):
    """Train WavShape and analyze performance at different epochs with fixed convergence."""
    logger.info("Training WavShape and analyzing performance at different epochs (FIXED VERSION)...")
    logger.info("Using data scaling and increased max_iter to fix convergence warnings")
    
    # Create robust encoder
    encoder = RobustEncoder(
        input_dim=1024,  # timbre embedding dimension
        hidden_dim=256,
        output_dim=64
    ).to(device)
    
    # Create robust MINE models
    utility_mine = RobustMINE(64, 1).to(device)  # speaker is 1D
    privacy_mine = RobustMINE(64, 1).to(device)  # emotion is 1D
    
    # Use conservative learning rates for timbre features
    encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=3e-4)
    utility_mine_optimizer = torch.optim.Adam(utility_mine.parameters(), lr=3e-4)
    privacy_mine_optimizer = torch.optim.Adam(privacy_mine.parameters(), lr=3e-4)
    
    # Training loop with analysis at specific epochs
    utility_mi_history = []
    privacy_mi_history = []
    epoch_results = {}
    
    # Target epochs for analysis (more granular around the expected optimal range)
    target_epochs = [40, 50, 60, 70, 80, 90, 100, 125, 150]
    
    for epoch in range(max_epochs):
        # Get current embeddings
        with torch.no_grad():
            current_embeddings = encoder(embeddings.to(device))
        
        # Train utility MINE (maximize MI with speaker)
        utility_mine.train()
        for _ in range(5):  # Multiple iterations for stability
            utility_mine_optimizer.zero_grad()
            
            speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
            mi_est, _ = utility_mine.mi_est(current_embeddings, speaker_labels_float)
            utility_loss = -mi_est  # Maximize MI
            
            utility_loss.backward()
            torch.nn.utils.clip_grad_norm_(utility_mine.parameters(), max_norm=0.5)
            utility_mine_optimizer.step()
        
        # Train privacy MINE (maximize MI with emotion)
        privacy_mine.train()
        for _ in range(5):  # Multiple iterations for stability
            privacy_mine_optimizer.zero_grad()
            
            emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
            mi_est, _ = privacy_mine.mi_est(current_embeddings, emotion_labels_float)
            privacy_loss = -mi_est  # Maximize MI
            
            privacy_loss.backward()
            torch.nn.utils.clip_grad_norm_(privacy_mine.parameters(), max_norm=0.5)
            privacy_mine_optimizer.step()
        
        # Update encoder (minimize privacy MI, maximize utility MI)
        encoder.train()
        encoder_optimizer.zero_grad()
        
        current_embeddings = encoder(embeddings.to(device))
        
        # Get MI estimates
        speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
        emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
        
        utility_mi, _ = utility_mine.mi_est(current_embeddings, speaker_labels_float)
        privacy_mi, _ = privacy_mine.mi_est(current_embeddings, emotion_labels_float)
        
        # Conservative encoder loss
        encoder_loss = -utility_mi + 0.5 * privacy_mi  # Conservative privacy penalty
        
        # Add L2 regularization to prevent over-compression
        l2_reg = 0.01 * sum(p.pow(2.0).sum() for p in encoder.parameters())
        encoder_loss += l2_reg
        
        encoder_loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=0.5)
        encoder_optimizer.step()
        
        # Store MI values
        utility_mi_val = utility_mi.item()
        privacy_mi_val = privacy_mi.item()
        utility_mi_history.append(utility_mi_val)
        privacy_mi_history.append(privacy_mi_val)
        
        # Evaluate at target epochs
        if epoch in target_epochs:
            logger.info(f"Evaluating at epoch {epoch}...")
            epoch_results[epoch] = evaluate_at_epoch_fixed(encoder, embeddings.to(device), speaker_labels, emotion_labels, epoch)
        
        # Progress monitoring
        if epoch % 25 == 0:
            logger.info(f"Epoch {epoch}: Utility MI = {utility_mi_val:.4f}, Privacy MI = {privacy_mi_val:.4f}")
        
        # Stop if MI values become too negative
        if utility_mi_val < -2.0 or privacy_mi_val < -2.0:
            logger.info(f"Stopping at epoch {epoch}: MI values too negative (over-compression)")
            break
    
    return encoder, utility_mi_history, privacy_mi_history, epoch_results

def plot_epoch_analysis_fixed(utility_mi_history, privacy_mi_history, epoch_results):
    """Plot analysis of different epochs with fixed convergence."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # MI over time with epoch markers
    axes[0, 0].plot(utility_mi_history, label='Utility MI (Speaker)', color='blue', linewidth=2)
    axes[0, 0].plot(privacy_mi_history, label='Privacy MI (Emotion)', color='red', linewidth=2)
    
    # Mark target epochs
    for epoch in epoch_results.keys():
        axes[0, 0].axvline(x=epoch, color='green', linestyle='--', alpha=0.7, 
                           label=f'Epoch {epoch}' if epoch == list(epoch_results.keys())[0] else "")
    
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MI Value')
    axes[0, 0].set_title('MI Values Over Training (FIXED Convergence)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Utility preservation by epoch
    epochs = list(epoch_results.keys())
    utility_preservations = [epoch_results[ep]['utility_preservation'] for ep in epochs]
    
    axes[0, 1].plot(epochs, utility_preservations, 'bo-', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Utility Preservation')
    axes[0, 1].set_title('Utility Preservation by Epoch (FIXED)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 1)
    
    # Add value labels
    for ep, up in zip(epochs, utility_preservations):
        axes[0, 1].text(ep, up + 0.02, f'{up:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Privacy protection by epoch
    privacy_protections = [epoch_results[ep]['privacy_protection'] for ep in epochs]
    
    axes[0, 2].plot(epochs, privacy_protections, 'ro-', linewidth=2, markersize=8)
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Privacy Protection')
    axes[0, 2].set_title('Privacy Protection by Epoch (FIXED)')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim(0, 1)
    
    # Add value labels
    for ep, pp in zip(epochs, privacy_protections):
        axes[0, 2].text(ep, pp + 0.02, f'{pp:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Speaker accuracy by epoch
    speaker_accs_orig = [epoch_results[ep]['speaker_accuracy_original'] for ep in epochs]
    speaker_accs_ref = [epoch_results[ep]['speaker_accuracy_refined'] for ep in epochs]
    
    axes[1, 0].plot(epochs, speaker_accs_orig, 'b--', linewidth=2, label='Original', alpha=0.7)
    axes[1, 0].plot(epochs, speaker_accs_ref, 'b-', linewidth=2, label='Refined', marker='o', markersize=6)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Speaker Accuracy')
    axes[1, 0].set_title('Speaker Accuracy by Epoch (FIXED)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1)
    
    # Emotion accuracy by epoch
    emotion_accs_orig = [epoch_results[ep]['emotion_accuracy_original'] for ep in epochs]
    emotion_accs_ref = [epoch_results[ep]['emotion_accuracy_refined'] for ep in epochs]
    
    axes[1, 1].plot(epochs, emotion_accs_orig, 'r--', linewidth=2, label='Original', alpha=0.7)
    axes[1, 1].plot(epochs, emotion_accs_ref, 'r-', linewidth=2, label='Refined', marker='o', markersize=6)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Emotion Accuracy')
    axes[1, 1].set_title('Emotion Accuracy by Epoch (FIXED)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    # Summary table
    summary_text = "FIXED Epoch Analysis Summary:\n\n"
    summary_text += "Epoch | Utility Pres | Privacy Prot | Speaker Acc | Emotion Acc\n"
    summary_text += "------|--------------|--------------|-------------|-------------\n"
    
    for ep in epochs:
        up = epoch_results[ep]['utility_preservation']
        pp = epoch_results[ep]['privacy_protection']
        sa = epoch_results[ep]['speaker_accuracy_refined']
        ea = epoch_results[ep]['emotion_accuracy_refined']
        summary_text += f"{ep:5d} | {up:11.3f} | {pp:11.3f} | {sa:10.3f} | {ea:10.3f}\n"
    
    summary_text += f"\nBest Utility Preservation: Epoch {epochs[np.argmax(utility_preservations)]} ({max(utility_preservations):.3f})\n"
    summary_text += f"Best Privacy Protection: Epoch {epochs[np.argmax(privacy_protections)]} ({max(privacy_protections):.3f})\n"
    
    # Find best balanced epoch
    balanced_scores = [up + pp for up, pp in zip(utility_preservations, privacy_protections)]
    best_balanced_epoch = epochs[np.argmax(balanced_scores)]
    best_balanced_score = max(balanced_scores)
    summary_text += f"Best Balanced Score: Epoch {best_balanced_epoch} ({best_balanced_score:.3f})\n"
    
    # Compare with previous analysis
    summary_text += f"\nPrevious Analysis (with convergence issues):\n"
    summary_text += f"Best Balanced: Epoch 60 (1.182)\n"
    summary_text += f"Current Analysis (FIXED): Epoch {best_balanced_epoch} ({best_balanced_score:.3f})\n"
    
    if best_balanced_epoch != 60:
        summary_text += f"\n⚠️  DIFFERENCE: Optimal epoch changed from 60 to {best_balanced_epoch}\n"
    else:
        summary_text += f"\n✓ CONFIRMED: Epoch 60 remains optimal\n"
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes, 
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('timbre_epoch_analysis_fixed.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for fixed epoch analysis."""
    print("=== FIXED TIMBRE WAVSHAPE EPOCH ANALYSIS ===")
    print("Analyzing performance with FIXED convergence issues")
    print("Using data scaling + increased max_iter + lbfgs solver")
    print("Target epochs: 40, 50, 60, 70, 80, 90, 100, 125, 150")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    embeddings, speaker_labels, emotion_labels = load_timbre_data()
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    
    # Train and analyze epochs with fixed convergence
    encoder, utility_mi_history, privacy_mi_history, epoch_results = train_and_analyze_epochs_fixed(
        embeddings, speaker_labels, emotion_labels, device, max_epochs=150
    )
    
    # Print detailed results
    print("\n=== FIXED EPOCH ANALYSIS RESULTS ===")
    print("Epoch | Utility Pres | Privacy Prot | Speaker Acc | Emotion Acc | MI Utility | MI Privacy")
    print("------|--------------|--------------|-------------|-------------|------------|-----------")
    
    for epoch in sorted(epoch_results.keys()):
        results = epoch_results[epoch]
        print(f"{epoch:5d} | {results['utility_preservation']:11.3f} | {results['privacy_protection']:11.3f} | "
              f"{results['speaker_accuracy_refined']:10.3f} | {results['emotion_accuracy_refined']:10.3f} | "
              f"{results['mi_utility_refined']:10.3f} | {results['mi_privacy_refined']:10.3f}")
    
    # Find best epochs
    epochs = list(epoch_results.keys())
    utility_preservations = [epoch_results[ep]['utility_preservation'] for ep in epochs]
    privacy_protections = [epoch_results[ep]['privacy_protection'] for ep in epochs]
    
    best_utility_epoch = epochs[np.argmax(utility_preservations)]
    best_privacy_epoch = epochs[np.argmax(privacy_protections)]
    
    # Find best balanced epoch
    balanced_scores = [up + pp for up, pp in zip(utility_preservations, privacy_protections)]
    best_balanced_epoch = epochs[np.argmax(balanced_scores)]
    
    print(f"\n=== OPTIMAL EPOCHS (FIXED) ===")
    print(f"Best Utility Preservation: Epoch {best_utility_epoch} ({max(utility_preservations):.3f})")
    print(f"Best Privacy Protection: Epoch {best_privacy_epoch} ({max(privacy_protections):.3f})")
    print(f"Best Balanced Score: Epoch {best_balanced_epoch} ({max(balanced_scores):.3f})")
    
    # Compare with previous analysis
    print(f"\n=== COMPARISON WITH PREVIOUS ANALYSIS ===")
    print(f"Previous (with convergence issues): Epoch 60 (1.182)")
    print(f"Current (FIXED): Epoch {best_balanced_epoch} ({max(balanced_scores):.3f})")
    
    if best_balanced_epoch != 60:
        print(f"⚠️  DIFFERENCE: Optimal epoch changed from 60 to {best_balanced_epoch}")
        print("This suggests the convergence issues affected the previous analysis")
    else:
        print("✓ CONFIRMED: Epoch 60 remains optimal even with fixed convergence")
    
    # Plot results
    plot_epoch_analysis_fixed(utility_mi_history, privacy_mi_history, epoch_results)
    
    print(f"\n=== FINAL RECOMMENDATION ===")
    if best_balanced_epoch <= 80:
        print(f"✓ RECOMMENDATION: Stop at epoch {best_balanced_epoch} for best balance")
        print("This avoids over-compression while maintaining good utility-privacy trade-off")
    else:
        print(f"⚠️  CONSIDERATION: Best balance at epoch {best_balanced_epoch}")
        print("This is later than expected - may need more conservative approach")

if __name__ == "__main__":
    main()
