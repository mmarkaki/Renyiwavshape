#!/usr/bin/env python3
"""
Test FACodec timbre features with speaker as utility and emotion as privacy.
This should be more natural since timbre is typically associated with speaker identity.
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

def load_timbre_data():
    """Load timbre features and labels."""
    logger.info("Loading timbre data...")
    
    timbre_embeddings = np.load("extracted_timbre_embeddings/facodec_embeddings.npy")
    emotion_labels = np.load("extracted_timbre_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_timbre_embeddings/speaker_labels.npy")
    
    logger.info(f"Loaded {len(timbre_embeddings)} samples")
    logger.info(f"Embeddings shape: {timbre_embeddings.shape}")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
    
    return timbre_embeddings, emotion_labels, speaker_labels

def analyze_timbre_characteristics(embeddings, speaker_labels, emotion_labels):
    """Analyze timbre feature characteristics."""
    logger.info("Analyzing timbre feature characteristics...")
    
    # Basic statistics
    logger.info(f"Embeddings mean: {np.mean(embeddings):.4f}")
    logger.info(f"Embeddings std: {np.std(embeddings):.4f}")
    logger.info(f"Embeddings min: {np.min(embeddings):.4f}")
    logger.info(f"Embeddings max: {np.max(embeddings):.4f}")
    
    # Check for NaN or inf values
    nan_count = np.isnan(embeddings).sum()
    inf_count = np.isinf(embeddings).sum()
    logger.info(f"NaN values: {nan_count}")
    logger.info(f"Inf values: {inf_count}")
    
    # Check correlations with labels
    speaker_correlations = []
    emotion_correlations = []
    
    for i in range(min(20, embeddings.shape[1])):
        # Speaker correlations
        corr_speaker, _ = pearsonr(embeddings[:, i], speaker_labels)
        speaker_correlations.append(abs(corr_speaker))
        
        # Emotion correlations
        corr_emotion, _ = pearsonr(embeddings[:, i], emotion_labels)
        emotion_correlations.append(abs(corr_emotion))
    
    logger.info(f"Average correlation with speaker: {np.mean(speaker_correlations):.4f}")
    logger.info(f"Max correlation with speaker: {np.max(speaker_correlations):.4f}")
    logger.info(f"Average correlation with emotion: {np.mean(emotion_correlations):.4f}")
    logger.info(f"Max correlation with emotion: {np.max(emotion_correlations):.4f}")
    
    # Check label distributions
    unique_speakers, speaker_counts = np.unique(speaker_labels, return_counts=True)
    unique_emotions, emotion_counts = np.unique(emotion_labels, return_counts=True)
    
    logger.info(f"Speaker distribution: {dict(zip(unique_speakers, speaker_counts))}")
    logger.info(f"Emotion distribution: {dict(zip(unique_emotions, emotion_counts))}")
    
    return {
        'mean': np.mean(embeddings),
        'std': np.std(embeddings),
        'nan_count': nan_count,
        'inf_count': inf_count,
        'avg_speaker_correlation': np.mean(speaker_correlations),
        'max_speaker_correlation': np.max(speaker_correlations),
        'avg_emotion_correlation': np.mean(emotion_correlations),
        'max_emotion_correlation': np.max(emotion_correlations)
    }

def test_classification_performance(embeddings, speaker_labels, emotion_labels):
    """Test classification performance for both tasks."""
    logger.info("Testing classification performance...")
    
    # Speaker classification (utility task)
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, speaker_labels, test_size=0.3, random_state=42
    )
    speaker_clf = LogisticRegression(random_state=42, max_iter=1000)
    speaker_clf.fit(X_train, y_train)
    speaker_accuracy = speaker_clf.score(X_test, y_test)
    
    # Emotion classification (privacy task)
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, emotion_labels, test_size=0.3, random_state=42
    )
    emotion_clf = LogisticRegression(random_state=42, max_iter=1000)
    emotion_clf.fit(X_train, y_train)
    emotion_accuracy = emotion_clf.score(X_test, y_test)
    
    logger.info(f"Speaker classification accuracy: {speaker_accuracy:.3f}")
    logger.info(f"Emotion classification accuracy: {emotion_accuracy:.3f}")
    
    return speaker_accuracy, emotion_accuracy

def test_mi_estimation(embeddings, labels, label_name, device, epochs=50):
    """Test MI estimation with timbre features."""
    logger.info(f"Testing MI estimation with {label_name}...")
    
    # Convert to torch tensors
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    labels_tensor = torch.tensor(labels, dtype=torch.float32).unsqueeze(1).to(device)
    
    # Create MINE model
    class SimpleMINE(nn.Module):
        def __init__(self, x_dim, y_dim, hidden_size=128):
            super().__init__()
            self.fc1 = nn.Linear(x_dim + y_dim, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)
            self.fc3 = nn.Linear(hidden_size, 1)
            self.running_mean = 0.0
            self.alpha = 0.01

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

            # Clamp for numerical stability
            T_joint = torch.clamp(T_joint, min=-50, max=50)
            T_marginal = torch.clamp(T_marginal, min=-50, max=50)
            
            mi_estimate = T_joint.mean() - torch.log(torch.exp(T_marginal).mean() + 1e-8)

            # EMA bias correction
            with torch.no_grad():
                current_mean = torch.exp(T_marginal).mean()
                if self.running_mean == 0:
                    self.running_mean = current_mean
                else:
                    self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * current_mean
            
            second_term_biased = torch.log(self.running_mean + 1e-8)
            mi_estimate_biased = T_joint.mean() - second_term_biased
            mi_estimate_biased = torch.clamp(mi_estimate_biased, min=-10, max=10)

            return mi_estimate_biased, mi_estimate
    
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
        
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}: MI = {mi_est.item():.4f}")
    
    return mi_history

def plot_analysis(characteristics, speaker_acc, emotion_acc, speaker_mi_history, emotion_mi_history):
    """Plot analysis results."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Data characteristics
    metrics = ['Mean', 'Std', 'Speaker\nCorrelation', 'Emotion\nCorrelation']
    values = [
        characteristics['mean'],
        characteristics['std'],
        characteristics['avg_speaker_correlation'],
        characteristics['avg_emotion_correlation']
    ]
    
    bars = axes[0, 0].bar(metrics, values, alpha=0.7, color=['blue', 'green', 'red', 'orange'])
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].set_title('Timbre Feature Characteristics')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, values):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Classification performance
    tasks = ['Speaker\n(Utility)', 'Emotion\n(Privacy)']
    accuracies = [speaker_acc, emotion_acc]
    colors = ['blue', 'red']
    
    bars = axes[0, 1].bar(tasks, accuracies, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Classification Performance')
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, accuracies):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # MI convergence
    axes[0, 2].plot(speaker_mi_history, label='Speaker MI (Utility)', color='blue', linewidth=2)
    axes[0, 2].plot(emotion_mi_history, label='Emotion MI (Privacy)', color='red', linewidth=2)
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('MI Value')
    axes[0, 2].set_title('MI Convergence')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Task suitability analysis
    # Higher speaker accuracy and MI suggests timbre is better for speaker task
    # Lower emotion accuracy and MI suggests timbre is worse for emotion task
    task_suitability = [
        speaker_acc,  # How well timbre works for speaker (utility)
        1 - emotion_acc  # How poorly timbre works for emotion (privacy)
    ]
    task_names = ['Speaker\nSuitability', 'Emotion\nUnsuitability']
    task_colors = ['green', 'red']
    
    bars = axes[1, 0].bar(task_names, task_suitability, color=task_colors, alpha=0.7)
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Task Suitability for Timbre Features')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, task_suitability):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Final MI comparison
    final_mis = [speaker_mi_history[-1], emotion_mi_history[-1]]
    mi_colors = ['blue' if mi > 0 else 'red' for mi in final_mis]
    
    bars = axes[1, 1].bar(tasks, final_mis, color=mi_colors, alpha=0.7)
    axes[1, 1].set_ylabel('Final MI Value')
    axes[1, 1].set_title('Final MI Values')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, final_mis):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Summary
    summary_text = f"""
    Timbre Features Analysis Summary:
    
    • Speaker (Utility) Accuracy: {speaker_acc:.3f}
    • Emotion (Privacy) Accuracy: {emotion_acc:.3f}
    • Speaker MI: {speaker_mi_history[-1]:.3f}
    • Emotion MI: {emotion_mi_history[-1]:.3f}
    
    Task Suitability:
    • Good for Speaker ID: {'✓' if speaker_acc > 0.7 else '✗'}
    • Poor for Emotion: {'✓' if emotion_acc < 0.6 else '✗'}
    • MI Estimation: {'✓' if speaker_mi_history[-1] > 0 and emotion_mi_history[-1] > 0 else '✗'}
    """
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('timbre_features_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to analyze timbre features."""
    print("=== TIMBRE FEATURES ANALYSIS ===")
    print("Task: Speaker (Utility) vs Emotion (Privacy)")
    print("Features: FACodec Timbre Embeddings")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    embeddings, emotion_labels, speaker_labels = load_timbre_data()
    
    # Analyze characteristics
    characteristics = analyze_timbre_characteristics(embeddings, speaker_labels, emotion_labels)
    
    # Test classification performance
    speaker_acc, emotion_acc = test_classification_performance(embeddings, speaker_labels, emotion_labels)
    
    # Test MI estimation
    print("\n=== SPEAKER MI ESTIMATION TEST ===")
    speaker_mi_history = test_mi_estimation(embeddings, speaker_labels, "Speaker", device)
    
    print("\n=== EMOTION MI ESTIMATION TEST ===")
    emotion_mi_history = test_mi_estimation(embeddings, emotion_labels, "Emotion", device)
    
    # Print results
    print("\n=== RESULTS ===")
    print(f"Speaker Accuracy: {speaker_acc:.3f}")
    print(f"Emotion Accuracy: {emotion_acc:.3f}")
    print(f"Speaker MI: {speaker_mi_history[-1]:.4f}")
    print(f"Emotion MI: {emotion_mi_history[-1]:.4f}")
    
    # Check if this is a good task setup
    print(f"\n=== TASK SUITABILITY ===")
    if speaker_acc > 0.7:
        print("✓ Timbre features work well for speaker identification (utility task)")
    else:
        print("✗ Timbre features don't work well for speaker identification")
    
    if emotion_acc < 0.6:
        print("✓ Timbre features work poorly for emotion classification (good for privacy)")
    else:
        print("✗ Timbre features work too well for emotion classification (bad for privacy)")
    
    if speaker_mi_history[-1] > 0 and emotion_mi_history[-1] > 0:
        print("✓ MI estimation works for both tasks")
    else:
        print("✗ MI estimation has issues")
    
    # Plot analysis
    plot_analysis(characteristics, speaker_acc, emotion_acc, speaker_mi_history, emotion_mi_history)
    
    print("\n=== CONCLUSION ===")
    if speaker_acc > 0.7 and emotion_acc < 0.6 and speaker_mi_history[-1] > 0 and emotion_mi_history[-1] > 0:
        print("✓ EXCELLENT: Timbre features are perfect for this task setup!")
        print("Speaker as utility and emotion as privacy is ideal for timbre features.")
        print("We can proceed with WavShape training using this configuration.")
    else:
        print("Timbre features may not be ideal for this task setup.")
        print("Consider adjusting the task configuration or trying different features.")

if __name__ == "__main__":
    main()
