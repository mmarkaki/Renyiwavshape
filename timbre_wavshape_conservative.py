#!/usr/bin/env python3
"""
Timbre WavShape with conservative privacy penalty (0.5x) and early stopping.
This should provide better utility preservation while maintaining privacy protection.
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

def check_convergence(mi_history, window=10, threshold=0.001):
    """Check if MI values have converged (plateaued)."""
    if len(mi_history) < window:
        return False
    
    # Get the last window values
    recent_values = mi_history[-window:]
    
    # Check if the standard deviation is below threshold
    std_dev = np.std(recent_values)
    
    # Also check if the range is small
    value_range = np.max(recent_values) - np.min(recent_values)
    
    return std_dev < threshold and value_range < threshold * 2

def train_conservative_wavshape(embeddings, speaker_labels, emotion_labels, device, max_epochs=300):
    """Train WavShape with conservative privacy penalty and early stopping."""
    logger.info("Training WavShape with conservative privacy penalty...")
    logger.info("Using 0.5x privacy penalty (vs 1.0x previously)")
    logger.info("Will stop when MI values plateau for 10 consecutive epochs")
    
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
    
    # Training loop with early stopping
    utility_mi_history = []
    privacy_mi_history = []
    best_epoch = 0
    best_utility_mi = -float('inf')
    best_privacy_mi = -float('inf')
    best_encoder_state = None
    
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
        
        # CONSERVATIVE encoder loss: maximize utility MI, minimize privacy MI
        # Reduced privacy penalty from 1.0x to 0.5x for better utility preservation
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
        
        # Track best model (based on balanced MI values)
        combined_score = utility_mi_val - 0.5 * privacy_mi_val  # Weighted score
        if combined_score > best_utility_mi - 0.5 * best_privacy_mi:
            best_epoch = epoch
            best_utility_mi = utility_mi_val
            best_privacy_mi = privacy_mi_val
            best_encoder_state = encoder.state_dict().copy()
        
        # Progress monitoring
        if epoch % 25 == 0:
            logger.info(f"Epoch {epoch}: Utility MI = {utility_mi_val:.4f}, Privacy MI = {privacy_mi_val:.4f}")
        
        # Check for convergence (early stopping)
        if epoch >= 20:  # Start checking after 20 epochs
            if check_convergence(utility_mi_history, window=10, threshold=0.001) and \
               check_convergence(privacy_mi_history, window=10, threshold=0.001):
                logger.info(f"Early stopping at epoch {epoch}: MI values have converged")
                logger.info(f"Utility MI std: {np.std(utility_mi_history[-10:]):.6f}")
                logger.info(f"Privacy MI std: {np.std(privacy_mi_history[-10:]):.6f}")
                break
        
        # Also stop if MI values become too negative (over-compression)
        if utility_mi_val < -2.0 or privacy_mi_val < -2.0:
            logger.info(f"Early stopping at epoch {epoch}: MI values too negative (over-compression)")
            break
    
    # Load best model
    if best_encoder_state is not None:
        encoder.load_state_dict(best_encoder_state)
        logger.info(f"Loaded best model from epoch {best_epoch}")
        logger.info(f"Best Utility MI: {best_utility_mi:.4f}")
        logger.info(f"Best Privacy MI: {best_privacy_mi:.4f}")
    
    return encoder, utility_mi_history, privacy_mi_history, best_epoch

def evaluate_performance(original_embeddings, refined_embeddings, speaker_labels, emotion_labels):
    """Evaluate classification performance."""
    logger.info("Evaluating performance...")
    
    # Convert to numpy
    orig_emb = original_embeddings.cpu().numpy()
    ref_emb = refined_embeddings.cpu().numpy()
    speaker_labels_np = speaker_labels.numpy()
    emotion_labels_np = emotion_labels.numpy()
    
    # Speaker classification (utility task)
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
    
    # Emotion classification (privacy task)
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
    
    mi_utility_orig = estimate_mi_simple(orig_emb, speaker_labels_np)
    mi_utility_ref = estimate_mi_simple(ref_emb, speaker_labels_np)
    mi_privacy_orig = estimate_mi_simple(orig_emb, emotion_labels_np)
    mi_privacy_ref = estimate_mi_simple(ref_emb, emotion_labels_np)
    
    results = {
        'speaker_accuracy_original': speaker_acc_orig,
        'speaker_accuracy_refined': speaker_acc_ref,
        'emotion_accuracy_original': emotion_acc_orig,
        'emotion_accuracy_refined': emotion_acc_ref,
        'mi_utility_original': mi_utility_orig,
        'mi_utility_refined': mi_utility_ref,
        'mi_privacy_original': mi_privacy_orig,
        'mi_privacy_refined': mi_privacy_ref,
    }
    
    return results

def plot_conservative_results(utility_mi_history, privacy_mi_history, results, best_epoch, actual_epochs):
    """Plot the conservative results."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # MI over time with early stopping indicator
    axes[0, 0].plot(utility_mi_history, label='Utility MI (Speaker)', color='blue', linewidth=2)
    axes[0, 0].plot(privacy_mi_history, label='Privacy MI (Emotion)', color='red', linewidth=2)
    axes[0, 0].axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, 
                       label=f'Best Model (Epoch {best_epoch})')
    axes[0, 0].axvline(x=actual_epochs-1, color='orange', linestyle=':', linewidth=2, 
                       label=f'Early Stop (Epoch {actual_epochs-1})')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MI Value')
    axes[0, 0].set_title(f'MI Convergence with Conservative Penalty ({actual_epochs} epochs)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Classification accuracy comparison
    methods = ['Original', 'Refined']
    speaker_acc = [results['speaker_accuracy_original'], results['speaker_accuracy_refined']]
    emotion_acc = [results['emotion_accuracy_original'], results['emotion_accuracy_refined']]
    
    x = np.arange(len(methods))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, speaker_acc, width, label='Speaker (Utility)', alpha=0.7, color='blue')
    axes[0, 1].bar(x + width/2, emotion_acc, width, label='Emotion (Privacy)', alpha=0.7, color='red')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Classification Accuracy (Conservative)')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(methods)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for i, (s_acc, e_acc) in enumerate(zip(speaker_acc, emotion_acc)):
        axes[0, 1].text(i - width/2, s_acc + 0.01, f'{s_acc:.3f}', ha='center', va='bottom', fontweight='bold')
        axes[0, 1].text(i + width/2, e_acc + 0.01, f'{e_acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # MI values comparison
    mi_utility = [results['mi_utility_original'], results['mi_utility_refined']]
    mi_privacy = [results['mi_privacy_original'], results['mi_privacy_refined']]
    
    axes[0, 2].bar(x - width/2, mi_utility, width, label='Utility MI (Speaker)', alpha=0.7, color='blue')
    axes[0, 2].bar(x + width/2, mi_privacy, width, label='Privacy MI (Emotion)', alpha=0.7, color='red')
    axes[0, 2].set_ylabel('MI Value')
    axes[0, 2].set_title('MI Values (Conservative)')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(methods)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Privacy protection analysis
    utility_preservation = results['speaker_accuracy_refined'] / results['speaker_accuracy_original']
    privacy_protection = 1 - (results['emotion_accuracy_refined'] / results['emotion_accuracy_original'])
    
    metrics = ['Utility\nPreservation', 'Privacy\nProtection']
    values = [utility_preservation, privacy_protection]
    colors = ['blue', 'red']
    
    bars = axes[1, 0].bar(metrics, values, color=colors, alpha=0.7)
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('WavShape Performance (Conservative)')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, values):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Conservative vs previous comparison
    original_emotion_acc = results['emotion_accuracy_original']
    refined_emotion_acc = results['emotion_accuracy_refined']
    reduction = original_emotion_acc - refined_emotion_acc
    
    comparison_data = ['Original\nEmotion Acc', 'Refined\nEmotion Acc', 'Reduction']
    comparison_values = [original_emotion_acc, refined_emotion_acc, reduction]
    comparison_colors = ['red', 'orange', 'green']
    
    bars = axes[1, 1].bar(comparison_data, comparison_values, color=comparison_colors, alpha=0.7)
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Privacy Protection (Conservative)')
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, comparison_values):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Summary
    summary_text = f"""
    Conservative Timbre WavShape Results:
    
    Training Configuration:
    • Privacy Penalty: 0.5x (vs 1.0x previously)
    • Max Epochs: 300
    • Actual Epochs: {actual_epochs}
    • Best Model Epoch: {best_epoch}
    • Early Stopping: {'✓' if actual_epochs < 300 else '✗'}
    
    Performance:
    • Speaker Accuracy: {results['speaker_accuracy_original']:.3f} → {results['speaker_accuracy_refined']:.3f}
    • Emotion Accuracy: {results['emotion_accuracy_original']:.3f} → {results['emotion_accuracy_refined']:.3f}
    
    WavShape Impact:
    • Utility Preservation: {utility_preservation:.3f}
    • Privacy Protection: {privacy_protection:.3f}
    • Emotion Accuracy Reduction: {reduction:.3f}
    
    Final MI Values:
    • Utility MI: {utility_mi_history[-1]:.3f}
    • Privacy MI: {privacy_mi_history[-1]:.3f}
    
    Assessment:
    • Conservative Approach: {'✓' if utility_preservation > 0.8 else '✗'}
    • Privacy Protection: {'✓' if privacy_protection > 0.2 else '✗'}
    • MI Convergence: {'✓' if utility_mi_history[-1] > 0 and privacy_mi_history[-1] > 0 else '✗'}
    • Balanced Trade-off: {'✓' if 0.7 < utility_preservation < 1.0 and privacy_protection > 0.2 else '✗'}
    """
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes, 
                    fontsize=8, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('timbre_wavshape_conservative_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for conservative WavShape."""
    print("=== TIMBRE WAVSHAPE WITH CONSERVATIVE PRIVACY PENALTY ===")
    print("Task: Speaker (Utility) vs Emotion (Privacy)")
    print("Features: FACodec Timbre Embeddings")
    print("Improvement: 0.5x privacy penalty + early stopping")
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
    
    # Train with conservative privacy penalty
    encoder, utility_mi_history, privacy_mi_history, best_epoch = train_conservative_wavshape(
        embeddings, speaker_labels, emotion_labels, device, max_epochs=300
    )
    
    # Get refined embeddings
    with torch.no_grad():
        refined_embeddings = encoder(embeddings.to(device))
    
    # Evaluate performance
    results = evaluate_performance(embeddings, refined_embeddings, speaker_labels, emotion_labels)
    
    # Print results
    actual_epochs = len(utility_mi_history)
    print("\n=== CONSERVATIVE RESULTS ===")
    print(f"Training stopped at epoch: {actual_epochs}")
    print(f"Best model from epoch: {best_epoch}")
    print(f"Speaker Accuracy: {results['speaker_accuracy_original']:.3f} → {results['speaker_accuracy_refined']:.3f}")
    print(f"Emotion Accuracy: {results['emotion_accuracy_original']:.3f} → {results['emotion_accuracy_refined']:.3f}")
    print(f"Utility MI: {results['mi_utility_original']:.3f} → {results['mi_utility_refined']:.3f}")
    print(f"Privacy MI: {results['mi_privacy_original']:.3f} → {results['mi_privacy_refined']:.3f}")
    
    utility_preservation = results['speaker_accuracy_refined'] / results['speaker_accuracy_original']
    privacy_protection = 1 - (results['emotion_accuracy_refined'] / results['emotion_accuracy_original'])
    emotion_reduction = results['emotion_accuracy_original'] - results['emotion_accuracy_refined']
    
    print(f"\nUtility Preservation: {utility_preservation:.3f}")
    print(f"Privacy Protection: {privacy_protection:.3f}")
    print(f"Emotion Accuracy Reduction: {emotion_reduction:.3f}")
    
    # Check if MI values are positive
    print(f"\n=== MI VALUE CHECK ===")
    print(f"Final Utility MI: {utility_mi_history[-1]:.4f}")
    print(f"Final Privacy MI: {privacy_mi_history[-1]:.4f}")
    
    if utility_mi_history[-1] > 0:
        print("✓ Utility MI is positive!")
    else:
        print("✗ Utility MI is negative")
        
    if privacy_mi_history[-1] > 0:
        print("✓ Privacy MI is positive!")
    else:
        print("✗ Privacy MI is negative")
    
    # Plot results
    plot_conservative_results(utility_mi_history, privacy_mi_history, results, best_epoch, actual_epochs)
    
    print("\n=== CONSERVATIVE ASSESSMENT ===")
    if utility_preservation > 0.8:
        print("✓ SUCCESS: Much better utility preservation!")
    elif utility_preservation > 0.7:
        print("✓ GOOD: Improved utility preservation")
    else:
        print("✗ ISSUE: Still poor utility preservation")
    
    if privacy_protection > 0.2:
        print("✓ SUCCESS: Good privacy protection maintained!")
    else:
        print("✗ ISSUE: Privacy protection reduced too much")
    
    if utility_mi_history[-1] > 0 and privacy_mi_history[-1] > 0:
        print("✓ SUCCESS: MI estimation works correctly!")
    else:
        print("✗ ISSUE: MI estimation has problems")
    
    print(f"\n=== FINAL VERDICT ===")
    if (utility_preservation > 0.8 and privacy_protection > 0.2 and 
        utility_mi_history[-1] > 0 and privacy_mi_history[-1] > 0):
        print("🎉 CONSERVATIVE APPROACH SUCCESS!")
        print("The 0.5x privacy penalty achieved better balance.")
    else:
        print("🤔 PARTIAL SUCCESS")
        print("Conservative approach helped but may need further tuning.")

if __name__ == "__main__":
    main()
