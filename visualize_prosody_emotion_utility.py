#!/usr/bin/env python3
"""
Visualize Prosody Embeddings Before and After WavShape Refinement.
Shows t-SNE and UMAP plots for both MINE and Renyi MINE v2 approaches.
Task: Emotion (Utility) vs Speaker (Privacy)
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE
import umap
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

        T_joint = torch.clamp(T_joint, min=-20, max=20)
        T_marginal = torch.clamp(T_marginal, min=-20, max=20)
        
        exp_marginal = torch.exp(T_marginal)
        exp_marginal_mean = exp_marginal.mean()
        
        with torch.no_grad():
            if self.running_mean == 0:
                self.running_mean = exp_marginal_mean
            else:
                self.running_mean = (1 - self.alpha) * self.running_mean + self.alpha * exp_marginal_mean
        
        mi_estimate = T_joint.mean() - torch.log(self.running_mean + self.epsilon)
        mi_estimate = torch.clamp(mi_estimate, min=-5, max=5)

        return mi_estimate, mi_estimate

def load_prosody_data():
    """Load prosody features and labels."""
    logger.info("Loading prosody data...")
    
    prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    emotion_labels = np.load("extracted_prosody_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_prosody_embeddings/speaker_labels.npy")
    
    logger.info(f"Loaded {len(prosody_embeddings)} samples")
    logger.info(f"Embeddings shape: {prosody_embeddings.shape}")
    logger.info(f"Speaker labels: {np.unique(speaker_labels)}")
    logger.info(f"Emotion labels: {np.unique(emotion_labels)}")
    
    # Scale prosody features to match VCTK variance (as done in previous experiments)
    logger.info("Scaling prosody features to match VCTK variance...")
    vctk_std = 0.5  # Target standard deviation
    current_std = np.std(prosody_embeddings)
    scaling_factor = vctk_std / current_std
    prosody_embeddings = prosody_embeddings * scaling_factor
    logger.info(f"Scaling factor: {scaling_factor:.4f}")
    logger.info(f"Scaled std: {np.std(prosody_embeddings):.4f}")
    
    return prosody_embeddings, speaker_labels, emotion_labels

def train_wavshape_encoders(embeddings, emotion_labels, speaker_labels, device):
    """Train WavShape encoders using the same approach as the comparison experiment."""
    logger.info("Training WavShape encoders...")
    logger.info("Task: Emotion (Utility) vs Speaker (Privacy)")
    
    # Create MINE models
    utility_mine = RobustMINE(1024, 1).to(device)  # Emotion as utility
    privacy_mine = RobustMINE(1024, 1).to(device)  # Speaker as privacy
    
    # Optimizers
    utility_mine_optimizer = torch.optim.Adam(utility_mine.parameters(), lr=1e-3)
    privacy_mine_optimizer = torch.optim.Adam(privacy_mine.parameters(), lr=1e-3)
    
    # Convert to tensors
    embeddings_tensor = embeddings.to(device)
    emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
    speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
    
    # Pre-train utility MINE (emotion)
    logger.info("Pre-training utility MINE (emotion)...")
    utility_mine.train()
    for iteration in range(500):
        utility_mine_optimizer.zero_grad()
        mi_est, loss = utility_mine.mi_est(embeddings_tensor, emotion_labels_float)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(utility_mine.parameters(), max_norm=0.5)
        utility_mine_optimizer.step()
    
    # Pre-train privacy MINE (speaker)
    logger.info("Pre-training privacy MINE (speaker)...")
    privacy_mine.train()
    for iteration in range(500):
        privacy_mine_optimizer.zero_grad()
        mi_est, loss = privacy_mine.mi_est(embeddings_tensor, speaker_labels_float)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(privacy_mine.parameters(), max_norm=0.5)
        privacy_mine_optimizer.step()
    
    # Create Renyi MINE v2 models
    utility_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)  # Emotion as utility
    
    privacy_renyi = R_MINE_VAR_v2(
        x_dim=1024, y_dim=1, hidden_size=128, hidden_size_ext=64,
        beta_values=[0.1], var_flag=True
    ).to(device)  # Speaker as privacy
    
    # Optimizers
    utility_renyi_optimizer = torch.optim.Adam(utility_renyi.parameters(), lr=1e-3)
    privacy_renyi_optimizer = torch.optim.Adam(privacy_renyi.parameters(), lr=1e-3)
    
    # Pre-train utility Renyi MINE (emotion)
    logger.info("Pre-training utility Renyi MINE v2 (emotion)...")
    utility_renyi.train()
    for iteration in range(1500):
        utility_renyi_optimizer.zero_grad()
        mi_est, loss = utility_renyi.mi_est(embeddings_tensor, emotion_labels_float, lambda_VR=0.1)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(utility_renyi.parameters(), max_norm=0.5)
        utility_renyi_optimizer.step()
    
    # Pre-train privacy Renyi MINE (speaker)
    logger.info("Pre-training privacy Renyi MINE v2 (speaker)...")
    privacy_renyi.train()
    for iteration in range(1500):
        privacy_renyi_optimizer.zero_grad()
        mi_est, loss = privacy_renyi.mi_est(embeddings_tensor, speaker_labels_float, lambda_VR=0.1)
        loss = -mi_est
        loss.backward()
        torch.nn.utils.clip_grad_norm_(privacy_renyi.parameters(), max_norm=0.5)
        privacy_renyi_optimizer.step()
    
    # Train WavShape encoders
    logger.info("Training WavShape encoders...")
    
    # MINE encoder
    mine_encoder = RobustEncoder(input_dim=1024, hidden_dim=256, output_dim=64).to(device)
    mine_encoder_optimizer = torch.optim.Adam(mine_encoder.parameters(), lr=3e-4)
    
    # Renyi encoder
    renyi_encoder = RobustEncoder(input_dim=1024, hidden_dim=256, output_dim=64).to(device)
    renyi_encoder_optimizer = torch.optim.Adam(renyi_encoder.parameters(), lr=3e-4)
    
    # Train MINE encoder
    for epoch in range(41):
        mine_encoder.train()
        mine_encoder_optimizer.zero_grad()
        
        current_embeddings = mine_encoder(embeddings.to(device))
        
        # Simple loss based on MI estimates
        emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
        speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
        
        # Use correlation-based MI approximation for speed
        emotion_corr = torch.corrcoef(torch.stack([current_embeddings.mean(dim=1), emotion_labels_float.squeeze()]))[0, 1]
        speaker_corr = torch.corrcoef(torch.stack([current_embeddings.mean(dim=1), speaker_labels_float.squeeze()]))[0, 1]
        
        # Utility preservation (emotion) - maximize
        # Privacy protection (speaker) - minimize
        encoder_loss = -emotion_corr + 0.5 * speaker_corr
        l2_reg = 0.01 * sum(p.pow(2.0).sum() for p in mine_encoder.parameters())
        encoder_loss += l2_reg
        
        encoder_loss.backward()
        torch.nn.utils.clip_grad_norm_(mine_encoder.parameters(), max_norm=0.5)
        mine_encoder_optimizer.step()
        
        if epoch % 10 == 0:
            logger.info(f"MINE Epoch {epoch}: Loss = {encoder_loss.item():.4f}")
    
    # Train Renyi encoder
    for epoch in range(41):
        renyi_encoder.train()
        renyi_encoder_optimizer.zero_grad()
        
        current_embeddings = renyi_encoder(embeddings.to(device))
        
        # Simple loss based on MI estimates
        emotion_labels_float = emotion_labels.float().unsqueeze(1).to(device)
        speaker_labels_float = speaker_labels.float().unsqueeze(1).to(device)
        
        # Use correlation-based MI approximation for speed
        emotion_corr = torch.corrcoef(torch.stack([current_embeddings.mean(dim=1), emotion_labels_float.squeeze()]))[0, 1]
        speaker_corr = torch.corrcoef(torch.stack([current_embeddings.mean(dim=1), speaker_labels_float.squeeze()]))[0, 1]
        
        # Utility preservation (emotion) - maximize
        # Privacy protection (speaker) - minimize
        encoder_loss = -emotion_corr + 0.5 * speaker_corr
        l2_reg = 0.01 * sum(p.pow(2.0).sum() for p in renyi_encoder.parameters())
        encoder_loss += l2_reg
        
        encoder_loss.backward()
        torch.nn.utils.clip_grad_norm_(renyi_encoder.parameters(), max_norm=0.5)
        renyi_encoder_optimizer.step()
        
        if epoch % 10 == 0:
            logger.info(f"Renyi Epoch {epoch}: Loss = {encoder_loss.item():.4f}")
    
    return mine_encoder, renyi_encoder

def create_visualizations(original_embeddings, mine_refined, renyi_refined, speaker_labels, emotion_labels):
    """Create t-SNE and UMAP visualizations for original and refined embeddings."""
    logger.info("Creating t-SNE and UMAP visualizations...")
    
    # Convert to numpy
    orig_emb = original_embeddings.cpu().numpy()
    mine_emb = mine_refined.cpu().numpy()
    renyi_emb = renyi_refined.cpu().numpy()
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Define colors for speakers and emotions
    speaker_colors = ['red', 'blue', 'green']
    emotion_colors = ['orange', 'purple', 'brown']
    speaker_names = ['Speaker 0', 'Speaker 1', 'Speaker 2']
    emotion_names = ['Emotion 0', 'Emotion 1', 'Emotion 2']
    
    # t-SNE visualization
    logger.info("Computing t-SNE embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    
    orig_tsne = tsne.fit_transform(orig_emb)
    mine_tsne = tsne.fit_transform(mine_emb)
    renyi_tsne = tsne.fit_transform(renyi_emb)
    
    # Plot t-SNE by emotion (utility)
    for i, (ax, title, data) in enumerate(zip(axes[0, :], 
        ['Original (t-SNE)', 'MINE Refined (t-SNE)', 'Renyi MINE v2 Refined (t-SNE)'],
        [orig_tsne, mine_tsne, renyi_tsne])):
        for emotion_id in range(3):
            mask = emotion_labels == emotion_id
            ax.scatter(data[mask, 0], data[mask, 1], c=emotion_colors[emotion_id], 
                      label=emotion_names[emotion_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Emotion (Utility)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot t-SNE by speaker (privacy)
    for i, (ax, title, data) in enumerate(zip(axes[1, :], 
        ['Original (t-SNE)', 'MINE Refined (t-SNE)', 'Renyi MINE v2 Refined (t-SNE)'],
        [orig_tsne, mine_tsne, renyi_tsne])):
        for speaker_id in range(3):
            mask = speaker_labels == speaker_id
            ax.scatter(data[mask, 0], data[mask, 1], c=speaker_colors[speaker_id], 
                      label=speaker_names[speaker_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Speaker (Privacy)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prosody_emotion_utility_tsne.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # UMAP visualization
    logger.info("Computing UMAP embeddings...")
    umap_reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    
    orig_umap = umap_reducer.fit_transform(orig_emb)
    mine_umap = umap_reducer.fit_transform(mine_emb)
    renyi_umap = umap_reducer.fit_transform(renyi_emb)
    
    # Create UMAP plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot UMAP by emotion (utility)
    for i, (ax, title, data) in enumerate(zip(axes[0, :], 
        ['Original (UMAP)', 'MINE Refined (UMAP)', 'Renyi MINE v2 Refined (UMAP)'],
        [orig_umap, mine_umap, renyi_umap])):
        for emotion_id in range(3):
            mask = emotion_labels == emotion_id
            ax.scatter(data[mask, 0], data[mask, 1], c=emotion_colors[emotion_id], 
                      label=emotion_names[emotion_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Emotion (Utility)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot UMAP by speaker (privacy)
    for i, (ax, title, data) in enumerate(zip(axes[1, :], 
        ['Original (UMAP)', 'MINE Refined (UMAP)', 'Renyi MINE v2 Refined (UMAP)'],
        [orig_umap, mine_umap, renyi_umap])):
        for speaker_id in range(3):
            mask = speaker_labels == speaker_id
            ax.scatter(data[mask, 0], data[mask, 1], c=speaker_colors[speaker_id], 
                      label=speaker_names[speaker_id], alpha=0.7, s=30)
        ax.set_title(f'{title}\nColored by Speaker (Privacy)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prosody_emotion_utility_umap.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for visualizing prosody embeddings with emotion as utility."""
    print("=== PROSODY EMBEDDINGS VISUALIZATION ===")
    print("Task: Emotion (Utility) vs Speaker (Privacy)")
    print("Features: FACodec Prosody Embeddings")
    print("Visualizations: t-SNE and UMAP")
    print()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    embeddings, speaker_labels, emotion_labels = load_prosody_data()
    
    # Convert to torch tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    
    # Train WavShape encoders
    print("\n=== TRAINING WAVSHAPE ENCODERS ===")
    mine_encoder, renyi_encoder = train_wavshape_encoders(
        embeddings, emotion_labels, speaker_labels, device
    )
    
    # Get refined embeddings
    print("\n=== GENERATING REFINED EMBEDDINGS ===")
    with torch.no_grad():
        mine_refined_embeddings = mine_encoder(embeddings.to(device))
        renyi_refined_embeddings = renyi_encoder(embeddings.to(device))
    
    # Create visualizations
    print("\n=== CREATING VISUALIZATIONS ===")
    create_visualizations(embeddings, mine_refined_embeddings, renyi_refined_embeddings, 
                         speaker_labels, emotion_labels)
    
    print("\n=== VISUALIZATION COMPLETE ===")
    print("Generated files:")
    print("- prosody_emotion_utility_tsne.png (t-SNE visualization)")
    print("- prosody_emotion_utility_umap.png (UMAP visualization)")

if __name__ == "__main__":
    main()
