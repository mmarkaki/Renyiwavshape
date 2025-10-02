#!/usr/bin/env python3
"""
MINE vs Renyi MINE v2 Comparison for Content WavShape.
This compares both MI estimation methods with proper pre-training:
- MINE: 500 iterations pre-training
- Renyi MINE v2: 1500 iterations pre-training
Task: Speaker (Utility) vs Emotion (Privacy)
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

# Import Renyi MINE v2
import sys
sys.path.append(str(Path(__file__).parent.parent))
from mi_estimators_new import R_MINE_VAR_v2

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

        # Conservative clamping for content features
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

def load_content_data():
    """Load content features and labels."""
    logger.info("Loading content data...")
    
    content_embeddings = np.load("extracted_content_embeddings/facodec_content_embeddings.npy")
    emotion_labels = np.load("extracted_content_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_content_embeddings/speaker_labels.npy")
    
    logger.info(f"Loaded {len(content_embeddings)} samples")
    logger.info(f"Embeddings shape: {content_embeddings.shape}")
    logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    
    # Scale content features to match VCTK variance (as we learned from previous analysis)
    logger.info("Scaling content features to match VCTK variance...")
    target_std = 0.5  # Target standard deviation
    current_std = np.std(content_embeddings)
    scaling_factor = target_std / current_std
    content_embeddings = content_embeddings * scaling_factor
    
    logger.info(f"Scaling factor: {scaling_factor:.4f}")
    logger.info(f"Scaled std: {np.std(content_embeddings):.4f}")
    
    return content_embeddings, speaker_labels, emotion_labels

def pretrain_mine_models(embeddings, speaker_labels, emotion_labels, device, mine_iterations=500):
    """Pre-train MINE models separately for proper convergence.
    Note: speaker=utility, emotion=privacy for this task."""
    logger.info(f"Pre-training MINE models for {mine_iterations} iterations...")
    logger.info("Task: Speaker (Utility) vs Emotion (Privacy)")
    
    # Create MINE models
    utility_mine = RobustMINE(1024, 1).to(device)  # Speaker as utility
    privacy_mine = RobustMINE(1024, 1).to(device)  # Emotion as privacy
    
    # Optimizers
    utility_mine_optimizer = torch.optim.Adam(utility_mine.parameters(), lr=1e-3)
    privacy_mine_optimizer = torch.optim.Adam(privacy_mine.parameters(), lr=1e-3)
    
    # Convert to tensors
    embeddings_tensor = embeddings.to(device)
    speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
    emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
    
    # Training histories
    utility_mi_history = []
    privacy_mi_history = []
    
    # Pre-train utility MINE (speaker)
    logger.info("Pre-training utility MINE (speaker)...")
    utility_mine.train()
    for iteration in range(mine_iterations):
        utility_mine_optimizer.zero_grad()
        
        mi_est, loss = utility_mine.mi_est(embeddings_tensor, speaker_labels_float)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(utility_mine.parameters(), max_norm=0.5)
        utility_mine_optimizer.step()
        
        utility_mi_history.append(mi_est.item())
        
        if iteration % 100 == 0:
            logger.info(f"Utility MINE iteration {iteration}: MI = {mi_est.item():.4f}")
    
    # Pre-train privacy MINE (emotion)
    logger.info("Pre-training privacy MINE (emotion)...")
    privacy_mine.train()
    for iteration in range(mine_iterations):
        privacy_mine_optimizer.zero_grad()
        
        mi_est, loss = privacy_mine.mi_est(embeddings_tensor, emotion_labels_float)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(privacy_mine.parameters(), max_norm=0.5)
        privacy_mine_optimizer.step()
        
        privacy_mi_history.append(mi_est.item())
        
        if iteration % 100 == 0:
            logger.info(f"Privacy MINE iteration {iteration}: MI = {mi_est.item():.4f}")
    
    # Final MI estimates
    with torch.no_grad():
        utility_mi_final, _ = utility_mine.mi_est(embeddings_tensor, speaker_labels_float)
        privacy_mi_final, _ = privacy_mine.mi_est(embeddings_tensor, emotion_labels_float)
    
    logger.info(f"MINE pre-training completed!")
    logger.info(f"Final Utility MI (speaker): {utility_mi_final.item():.4f}")
    logger.info(f"Final Privacy MI (emotion): {privacy_mi_final.item():.4f}")
    
    return utility_mine, privacy_mine, utility_mi_history, privacy_mi_history

def pretrain_renyi_mine_models(embeddings, speaker_labels, emotion_labels, device, renyi_iterations=1500):
    """Pre-train Renyi MINE v2 models separately for proper convergence.
    Note: speaker=utility, emotion=privacy for this task."""
    logger.info(f"Pre-training Renyi MINE v2 models for {renyi_iterations} iterations...")
    logger.info("Task: Speaker (Utility) vs Emotion (Privacy)")
    
    # Create Renyi MINE v2 models
    utility_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)  # Speaker as utility
    
    privacy_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)  # Emotion as privacy
    
    # Optimizers
    utility_renyi_optimizer = torch.optim.Adam(utility_renyi.parameters(), lr=1e-3)
    privacy_renyi_optimizer = torch.optim.Adam(privacy_renyi.parameters(), lr=1e-3)
    
    # Convert to tensors
    embeddings_tensor = embeddings.to(device)
    speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
    emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
    
    # Training histories
    utility_mi_history = []
    privacy_mi_history = []
    
    # Pre-train utility Renyi MINE (speaker)
    logger.info("Pre-training utility Renyi MINE v2 (speaker)...")
    utility_renyi.train()
    for iteration in range(renyi_iterations):
        utility_renyi_optimizer.zero_grad()
        
        mi_est, loss = utility_renyi.mi_est(embeddings_tensor, speaker_labels_float, lambda_VR=0.1)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(utility_renyi.parameters(), max_norm=0.5)
        utility_renyi_optimizer.step()
        
        utility_mi_history.append(mi_est.item())
        
        if iteration % 200 == 0:
            logger.info(f"Utility Renyi MINE iteration {iteration}: MI = {mi_est.item():.4f}")
    
    # Pre-train privacy Renyi MINE (emotion)
    logger.info("Pre-training privacy Renyi MINE v2 (emotion)...")
    privacy_renyi.train()
    for iteration in range(renyi_iterations):
        privacy_renyi_optimizer.zero_grad()
        
        mi_est, loss = privacy_renyi.mi_est(embeddings_tensor, emotion_labels_float, lambda_VR=0.1)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(privacy_renyi.parameters(), max_norm=0.5)
        privacy_renyi_optimizer.step()
        
        privacy_mi_history.append(mi_est.item())
        
        if iteration % 200 == 0:
            logger.info(f"Privacy Renyi MINE iteration {iteration}: MI = {mi_est.item():.4f}")
    
    # Final MI estimates
    with torch.no_grad():
        utility_mi_final, _ = utility_renyi.mi_est(embeddings_tensor, speaker_labels_float, lambda_VR=0.1)
        privacy_mi_final, _ = privacy_renyi.mi_est(embeddings_tensor, emotion_labels_float, lambda_VR=0.1)
    
    logger.info(f"Renyi MINE v2 pre-training completed!")
    logger.info(f"Final Utility MI (speaker): {utility_mi_final.item():.4f}")
    logger.info(f"Final Privacy MI (emotion): {privacy_mi_final.item():.4f}")
    
    return utility_renyi, privacy_renyi, utility_mi_history, privacy_mi_history

def train_wavshape_with_pretrained_mine(embeddings, speaker_labels, emotion_labels, device, 
                                       utility_mine, privacy_mine, target_epoch=40, 
                                       wavshape_iterations=5, method_name="MINE"):
    """Train WavShape using pre-trained MINE models.
    Note: speaker=utility, emotion=privacy for this task."""
    logger.info(f"Training WavShape with pre-trained {method_name} models...")
    logger.info("Task: Speaker (Utility) vs Emotion (Privacy)")
    
    # Create robust encoder
    encoder = RobustEncoder(
        input_dim=1024, hidden_dim=256, output_dim=64
    ).to(device)
    
    # Create new MINE models for compressed embeddings
    if method_name == "MINE":
        utility_mine_compressed = RobustMINE(64, 1).to(device)
        privacy_mine_compressed = RobustMINE(64, 1).to(device)
    else:  # Renyi MINE v2
        utility_mine_compressed = R_MINE_VAR_v2(
            x_dim=64, y_dim=1, hidden_size=128, hidden_size_ext=64,
            beta_values=[0.1], var_flag=True
        ).to(device)
        privacy_mine_compressed = R_MINE_VAR_v2(
            x_dim=64, y_dim=1, hidden_size=128, hidden_size_ext=64,
            beta_values=[0.1], var_flag=True
        ).to(device)
    
    # Optimizers
    encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=3e-4)
    utility_mine_optimizer = torch.optim.Adam(utility_mine_compressed.parameters(), lr=3e-4)
    privacy_mine_optimizer = torch.optim.Adam(privacy_mine_compressed.parameters(), lr=3e-4)
    
    # Training loop
    utility_mi_history = []
    privacy_mi_history = []
    wavshape_utility_mi_history = []
    wavshape_privacy_mi_history = []
    
    for epoch in range(target_epoch + 1):
        # Get current compressed embeddings
        with torch.no_grad():
            current_embeddings = encoder(embeddings.to(device))
        
        # Train utility MINE on compressed embeddings (speaker)
        utility_mine_compressed.train()
        for _ in range(wavshape_iterations):
            utility_mine_optimizer.zero_grad()
            
            speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
            if method_name == "MINE":
                mi_est, _ = utility_mine_compressed.mi_est(current_embeddings, speaker_labels_float)
            else:
                mi_est, _ = utility_mine_compressed.mi_est(current_embeddings, speaker_labels_float, lambda_VR=0.1)
            
            utility_loss = -mi_est
            utility_loss.backward()
            torch.nn.utils.clip_grad_norm_(utility_mine_compressed.parameters(), max_norm=0.5)
            utility_mine_optimizer.step()
        
        # Train privacy MINE on compressed embeddings (emotion)
        privacy_mine_compressed.train()
        for _ in range(wavshape_iterations):
            privacy_mine_optimizer.zero_grad()
            
            emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
            if method_name == "MINE":
                mi_est, _ = privacy_mine_compressed.mi_est(current_embeddings, emotion_labels_float)
            else:
                mi_est, _ = privacy_mine_compressed.mi_est(current_embeddings, emotion_labels_float, lambda_VR=0.1)
            
            privacy_loss = -mi_est
            privacy_loss.backward()
            torch.nn.utils.clip_grad_norm_(privacy_mine_compressed.parameters(), max_norm=0.5)
            privacy_mine_optimizer.step()
        
        # Update encoder
        encoder.train()
        encoder_optimizer.zero_grad()
        
        current_embeddings = encoder(embeddings.to(device))
        
        # Get MI estimates from compressed MINE models
        speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
        emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
        
        if method_name == "MINE":
            utility_mi, _ = utility_mine_compressed.mi_est(current_embeddings, speaker_labels_float)
            privacy_mi, _ = privacy_mine_compressed.mi_est(current_embeddings, emotion_labels_float)
        else:
            utility_mi, _ = utility_mine_compressed.mi_est(current_embeddings, speaker_labels_float, lambda_VR=0.1)
            privacy_mi, _ = privacy_mine_compressed.mi_est(current_embeddings, emotion_labels_float, lambda_VR=0.1)
        
        # Also get MI estimates from original MINE models for comparison
        with torch.no_grad():
            if method_name == "MINE":
                orig_utility_mi, _ = utility_mine.mi_est(embeddings.to(device), speaker_labels_float)
                orig_privacy_mi, _ = privacy_mine.mi_est(embeddings.to(device), emotion_labels_float)
            else:
                orig_utility_mi, _ = utility_mine.mi_est(embeddings.to(device), speaker_labels_float, lambda_VR=0.1)
                orig_privacy_mi, _ = privacy_mine.mi_est(embeddings.to(device), emotion_labels_float, lambda_VR=0.1)
        
        # Conservative encoder loss (speaker=utility, emotion=privacy)
        encoder_loss = -utility_mi + 0.5 * privacy_mi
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
        wavshape_utility_mi_history.append(orig_utility_mi.item())
        wavshape_privacy_mi_history.append(orig_privacy_mi.item())
        
        # Progress monitoring
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}: Compressed MI (U={utility_mi_val:.4f}, P={privacy_mi_val:.4f})")
            logger.info(f"Epoch {epoch}: Original MI (U={orig_utility_mi.item():.4f}, P={orig_privacy_mi.item():.4f})")
    
    logger.info(f"{method_name} WavShape training completed at epoch {target_epoch}")
    
    return encoder, utility_mi_history, privacy_mi_history, wavshape_utility_mi_history, wavshape_privacy_mi_history

def evaluate_with_scaling(original_embeddings, refined_embeddings, speaker_labels, emotion_labels):
    """Evaluate performance with proper data scaling.
    Note: speaker=utility, emotion=privacy for this task."""
    # Convert to numpy
    orig_emb = original_embeddings.cpu().numpy()
    ref_emb = refined_embeddings.cpu().numpy()
    speaker_labels_np = speaker_labels.numpy()
    emotion_labels_np = emotion_labels.numpy()
    
    # Scale the data
    scaler_orig = StandardScaler()
    scaler_ref = StandardScaler()
    
    orig_emb_scaled = scaler_orig.fit_transform(orig_emb)
    ref_emb_scaled = scaler_ref.fit_transform(ref_emb)
    
    # Speaker classification (utility)
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb_scaled, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_orig = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    speaker_clf_orig.fit(X_train, y_train)
    speaker_acc_orig = speaker_clf_orig.score(X_test, y_test)
    
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb_scaled, speaker_labels_np, test_size=0.3, random_state=42
    )
    speaker_clf_ref = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    speaker_clf_ref.fit(X_train, y_train)
    speaker_acc_ref = speaker_clf_ref.score(X_test, y_test)
    
    # Emotion classification (privacy)
    X_train, X_test, y_train, y_test = train_test_split(
        orig_emb_scaled, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_orig = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    emotion_clf_orig.fit(X_train, y_train)
    emotion_acc_orig = emotion_clf_orig.score(X_test, y_test)
    
    X_train, X_test, y_train, y_test = train_test_split(
        ref_emb_scaled, emotion_labels_np, test_size=0.3, random_state=42
    )
    emotion_clf_ref = LogisticRegression(random_state=42, max_iter=2000, solver='lbfgs')
    emotion_clf_ref.fit(X_train, y_train)
    emotion_acc_ref = emotion_clf_ref.score(X_test, y_test)
    
    # MI estimates using correlation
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
    
    results = {
        'speaker_accuracy_original': speaker_acc_orig,  # Utility
        'speaker_accuracy_refined': speaker_acc_ref,    # Utility
        'emotion_accuracy_original': emotion_acc_orig,  # Privacy
        'emotion_accuracy_refined': emotion_acc_ref,    # Privacy
        'mi_utility_original': mi_utility_orig,         # Speaker MI
        'mi_utility_refined': mi_utility_ref,           # Speaker MI
        'mi_privacy_original': mi_privacy_orig,         # Emotion MI
        'mi_privacy_refined': mi_privacy_ref,           # Emotion MI
    }
    
    return results

def plot_comparison_results(mine_results, renyi_results, target_epoch):
    """Plot comparison results between MINE and Renyi MINE v2."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Performance comparison
    methods = ['MINE', 'Renyi MINE v2']
    utility_preservations = [
        mine_results['utility_preservation'],
        renyi_results['utility_preservation']
    ]
    privacy_protections = [
        mine_results['privacy_protection'],
        renyi_results['privacy_protection']
    ]
    
    x = np.arange(len(methods))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, utility_preservations, width, label='Utility Preservation (Speaker)', alpha=0.7, color='blue')
    axes[0, 0].bar(x + width/2, privacy_protections, width, label='Privacy Protection (Emotion)', alpha=0.7, color='red')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('WavShape Performance Comparison\n(Content: Speaker=Utility, Emotion=Privacy)')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(methods)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # Add value labels
    for i, (up, pp) in enumerate(zip(utility_preservations, privacy_protections)):
        axes[0, 0].text(i - width/2, up + 0.01, f'{up:.3f}', ha='center', va='bottom', fontweight='bold')
        axes[0, 0].text(i + width/2, pp + 0.01, f'{pp:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Classification accuracy comparison
    speaker_accs = [
        [mine_results['speaker_accuracy_original'], mine_results['speaker_accuracy_refined']],
        [renyi_results['speaker_accuracy_original'], renyi_results['speaker_accuracy_refined']]
    ]
    emotion_accs = [
        [mine_results['emotion_accuracy_original'], mine_results['emotion_accuracy_refined']],
        [renyi_results['emotion_accuracy_original'], renyi_results['emotion_accuracy_refined']]
    ]
    
    # Speaker accuracy (utility)
    mine_speaker = [speaker_accs[0][0], speaker_accs[0][1]]
    renyi_speaker = [speaker_accs[1][0], speaker_accs[1][1]]
    
    x2 = np.arange(2)
    axes[0, 1].bar(x2 - width/2, mine_speaker, width, label='MINE', alpha=0.7, color='blue')
    axes[0, 1].bar(x2 + width/2, renyi_speaker, width, label='Renyi MINE v2', alpha=0.7, color='red')
    axes[0, 1].set_ylabel('Speaker Accuracy')
    axes[0, 1].set_title('Speaker Classification (Utility)')
    axes[0, 1].set_xticks(x2)
    axes[0, 1].set_xticklabels(['Original', 'Refined'])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 1)
    
    # Emotion accuracy (privacy)
    mine_emotion = [emotion_accs[0][0], emotion_accs[0][1]]
    renyi_emotion = [emotion_accs[1][0], emotion_accs[1][1]]
    
    axes[0, 2].bar(x2 - width/2, mine_emotion, width, label='MINE', alpha=0.7, color='blue')
    axes[0, 2].bar(x2 + width/2, renyi_emotion, width, label='Renyi MINE v2', alpha=0.7, color='red')
    axes[0, 2].set_ylabel('Emotion Accuracy')
    axes[0, 2].set_title('Emotion Classification (Privacy)')
    axes[0, 2].set_xticks(x2)
    axes[0, 2].set_xticklabels(['Original', 'Refined'])
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim(0, 1)
    
    # MI values comparison
    mi_utility = [
        [mine_results['mi_utility_original'], mine_results['mi_utility_refined']],
        [renyi_results['mi_utility_original'], renyi_results['mi_utility_refined']]
    ]
    mi_privacy = [
        [mine_results['mi_privacy_original'], mine_results['mi_privacy_refined']],
        [renyi_results['mi_privacy_original'], renyi_results['mi_privacy_refined']]
    ]
    
    mine_mi_util = [mi_utility[0][0], mi_utility[0][1]]
    renyi_mi_util = [mi_utility[1][0], mi_utility[1][1]]
    
    axes[1, 0].bar(x2 - width/2, mine_mi_util, width, label='MINE', alpha=0.7, color='blue')
    axes[1, 0].bar(x2 + width/2, renyi_mi_util, width, label='Renyi MINE v2', alpha=0.7, color='red')
    axes[1, 0].set_ylabel('Utility MI Value (Speaker)')
    axes[1, 0].set_title('Utility MI Comparison')
    axes[1, 0].set_xticks(x2)
    axes[1, 0].set_xticklabels(['Original', 'Refined'])
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    mine_mi_priv = [mi_privacy[0][0], mi_privacy[0][1]]
    renyi_mi_priv = [mi_privacy[1][0], mi_privacy[1][1]]
    
    axes[1, 1].bar(x2 - width/2, mine_mi_priv, width, label='MINE', alpha=0.7, color='blue')
    axes[1, 1].bar(x2 + width/2, renyi_mi_priv, width, label='Renyi MINE v2', alpha=0.7, color='red')
    axes[1, 1].set_ylabel('Privacy MI Value (Emotion)')
    axes[1, 1].set_title('Privacy MI Comparison')
    axes[1, 1].set_xticks(x2)
    axes[1, 1].set_xticklabels(['Original', 'Refined'])
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Summary
    summary_text = f"""
    MINE vs Renyi MINE v2 Comparison:
    
    Configuration:
    • Features: FACodec Content Embeddings
    • Task: Speaker (Utility) vs Emotion (Privacy)
    • MINE Pre-training: 500 iterations each
    • Renyi MINE v2 Pre-training: 1500 iterations each
    • WavShape Epochs: {target_epoch}
    • Privacy Penalty: 0.5x
    • Data Scaling: ✓ (StandardScaler + Variance Scaling)
    
    Performance Comparison:
    • MINE Utility Preservation: {mine_results['utility_preservation']:.3f}
    • Renyi v2 Utility Preservation: {renyi_results['utility_preservation']:.3f}
    • MINE Privacy Protection: {mine_results['privacy_protection']:.3f}
    • Renyi v2 Privacy Protection: {renyi_results['privacy_protection']:.3f}
    
    Speaker Accuracy (Utility):
    • MINE: {mine_results['speaker_accuracy_original']:.3f} → {mine_results['speaker_accuracy_refined']:.3f}
    • Renyi v2: {renyi_results['speaker_accuracy_original']:.3f} → {renyi_results['speaker_accuracy_refined']:.3f}
    
    Emotion Accuracy (Privacy):
    • MINE: {mine_results['emotion_accuracy_original']:.3f} → {mine_results['emotion_accuracy_refined']:.3f}
    • Renyi v2: {renyi_results['emotion_accuracy_original']:.3f} → {renyi_results['emotion_accuracy_refined']:.3f}
    
    Winner Analysis:
    • Better Utility: {'Renyi MINE v2' if renyi_results['utility_preservation'] > mine_results['utility_preservation'] else 'MINE'}
    • Better Privacy: {'Renyi MINE v2' if renyi_results['privacy_protection'] > mine_results['privacy_protection'] else 'MINE'}
    • Overall Winner: {'Renyi MINE v2' if (renyi_results['utility_preservation'] + renyi_results['privacy_protection']) > (mine_results['utility_preservation'] + mine_results['privacy_protection']) else 'MINE'}
    """
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes, 
                    fontsize=8, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].set_xlim(0, 1)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('content_speaker_utility_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for MINE vs Renyi MINE v2 comparison with content features."""
    print("=== MINE vs RENYI MINE v2 COMPARISON ===")
    print("Task: Speaker (Utility) vs Emotion (Privacy)")
    print("Features: FACodec Content Embeddings")
    print("Configuration: Pre-trained MI estimators + WavShape")
    print("MINE: 500 iterations pre-training")
    print("Renyi MINE v2: 1500 iterations pre-training")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    embeddings, speaker_labels, emotion_labels = load_content_data()
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    
    # Step 1: Pre-train MINE models
    print("\n=== STEP 1: PRE-TRAINING MINE MODELS ===")
    utility_mine, privacy_mine, mine_utility_mi, mine_privacy_mi = pretrain_mine_models(
        embeddings, speaker_labels, emotion_labels, device, mine_iterations=500
    )
    
    # Step 2: Pre-train Renyi MINE v2 models
    print("\n=== STEP 2: PRE-TRAINING RENYI MINE v2 MODELS ===")
    utility_renyi, privacy_renyi, renyi_utility_mi, renyi_privacy_mi = pretrain_renyi_mine_models(
        embeddings, speaker_labels, emotion_labels, device, renyi_iterations=1500
    )
    
    # Step 3: Train WavShape with MINE
    print("\n=== STEP 3: WAVSHAPE TRAINING WITH MINE ===")
    mine_encoder, mine_compressed_utility_mi, mine_compressed_privacy_mi, mine_wavshape_utility_mi, mine_wavshape_privacy_mi = train_wavshape_with_pretrained_mine(
        embeddings, speaker_labels, emotion_labels, device, 
        utility_mine, privacy_mine, target_epoch=40, wavshape_iterations=5, method_name="MINE"
    )
    
    # Step 4: Train WavShape with Renyi MINE v2
    print("\n=== STEP 4: WAVSHAPE TRAINING WITH RENYI MINE v2 ===")
    renyi_encoder, renyi_compressed_utility_mi, renyi_compressed_privacy_mi, renyi_wavshape_utility_mi, renyi_wavshape_privacy_mi = train_wavshape_with_pretrained_mine(
        embeddings, speaker_labels, emotion_labels, device, 
        utility_renyi, privacy_renyi, target_epoch=40, wavshape_iterations=5, method_name="Renyi MINE v2"
    )
    
    # Step 5: Evaluate both approaches
    print("\n=== STEP 5: EVALUATING BOTH APPROACHES ===")
    
    # Get refined embeddings
    with torch.no_grad():
        mine_refined_embeddings = mine_encoder(embeddings.to(device))
        renyi_refined_embeddings = renyi_encoder(embeddings.to(device))
    
    # Evaluate MINE approach
    mine_results = evaluate_with_scaling(embeddings, mine_refined_embeddings, speaker_labels, emotion_labels)
    mine_results['utility_preservation'] = mine_results['speaker_accuracy_refined'] / mine_results['speaker_accuracy_original']
    mine_results['privacy_protection'] = 1 - (mine_results['emotion_accuracy_refined'] / mine_results['emotion_accuracy_original'])
    
    # Evaluate Renyi MINE v2 approach
    renyi_results = evaluate_with_scaling(embeddings, renyi_refined_embeddings, speaker_labels, emotion_labels)
    renyi_results['utility_preservation'] = renyi_results['speaker_accuracy_refined'] / renyi_results['speaker_accuracy_original']
    renyi_results['privacy_protection'] = 1 - (renyi_results['emotion_accuracy_refined'] / renyi_results['emotion_accuracy_original'])
    
    # Print comparison results
    print("\n=== COMPARISON RESULTS ===")
    print("MINE Results:")
    print(f"  Utility Preservation (Speaker): {mine_results['utility_preservation']:.3f}")
    print(f"  Privacy Protection (Emotion): {mine_results['privacy_protection']:.3f}")
    print(f"  Speaker Accuracy: {mine_results['speaker_accuracy_original']:.3f} → {mine_results['speaker_accuracy_refined']:.3f}")
    print(f"  Emotion Accuracy: {mine_results['emotion_accuracy_original']:.3f} → {mine_results['emotion_accuracy_refined']:.3f}")
    
    print("\nRenyi MINE v2 Results:")
    print(f"  Utility Preservation (Speaker): {renyi_results['utility_preservation']:.3f}")
    print(f"  Privacy Protection (Emotion): {renyi_results['privacy_protection']:.3f}")
    print(f"  Speaker Accuracy: {renyi_results['speaker_accuracy_original']:.3f} → {renyi_results['speaker_accuracy_refined']:.3f}")
    print(f"  Emotion Accuracy: {renyi_results['emotion_accuracy_original']:.3f} → {renyi_results['emotion_accuracy_refined']:.3f}")
    
    # Determine winner
    mine_score = mine_results['utility_preservation'] + mine_results['privacy_protection']
    renyi_score = renyi_results['utility_preservation'] + renyi_results['privacy_protection']
    
    print(f"\n=== WINNER ANALYSIS ===")
    print(f"MINE Total Score: {mine_score:.3f}")
    print(f"Renyi MINE v2 Total Score: {renyi_score:.3f}")
    
    if renyi_score > mine_score:
        print("🏆 WINNER: Renyi MINE v2!")
        print(f"Advantage: {renyi_score - mine_score:.3f} points")
    elif mine_score > renyi_score:
        print("🏆 WINNER: MINE!")
        print(f"Advantage: {mine_score - renyi_score:.3f} points")
    else:
        print("🤝 TIE: Both methods perform equally well!")
    
    # Plot comparison results
    plot_comparison_results(mine_results, renyi_results, target_epoch=40)
    
    print(f"\n=== FINAL VERDICT ===")
    print("This comparison demonstrates the effectiveness of both MI estimation methods")
    print("with proper pre-training for content WavShape applications.")
    print("Task: Speaker (Utility) vs Emotion (Privacy)")

if __name__ == "__main__":
    main()
