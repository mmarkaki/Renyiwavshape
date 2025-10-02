#!/usr/bin/env python3
"""
MINE vs Renyi MINE v2 Comparison for FACodec Residual Features
This compares both MI estimation methods with proper pre-training:
- MINE: 500 iterations pre-training
- Renyi MINE v2: 1500 iterations pre-training
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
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
        self.T_func = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )
    
    def mi_est(self, x_samples, y_samples):
        sample_size = y_samples.shape[0]
        random_index = torch.randint(sample_size, (sample_size,)).long()
        y_shuffle = y_samples[random_index]

        T0 = self.T_func(torch.cat([x_samples, y_samples], dim=-1))
        T1 = self.T_func(torch.cat([x_samples, y_shuffle], dim=-1))

        lower_bound = T0.mean() - torch.log(T1.exp().mean())
        return lower_bound

class ResidualMineVsRenyiComparison:
    def __init__(self, data_path="extracted_residual_embeddings"):
        self.data_path = Path(data_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load residual embeddings and labels"""
        logger.info("Loading residual data...")
        
        # Load embeddings and labels
        embeddings_path = self.data_path / "facodec_residual_embeddings.npy"
        speaker_labels_path = self.data_path / "speaker_labels.npy"
        emotion_labels_path = self.data_path / "emotion_labels.npy"
        
        self.embeddings = np.load(embeddings_path)
        self.speaker_labels = np.load(speaker_labels_path)
        self.emotion_labels = np.load(emotion_labels_path)
        
        logger.info(f"Loaded {len(self.embeddings)} samples")
        logger.info(f"Embeddings shape: {self.embeddings.shape}")
        logger.info(f"Speaker labels: {np.unique(self.speaker_labels)}")
        logger.info(f"Emotion labels: {np.unique(self.emotion_labels)}")
        
        # Convert to tensors
        self.embeddings_tensor = torch.FloatTensor(self.embeddings).to(self.device)
        self.speaker_labels_tensor = torch.LongTensor(self.speaker_labels).to(self.device)
        self.emotion_labels_tensor = torch.LongTensor(self.emotion_labels).to(self.device)
    
    def train_mine_estimator(self, embeddings, labels, name, epochs=500):
        """Train a MINE estimator"""
        logger.info(f"Pre-training {name} MINE...")
        
        # Create MINE estimator
        mine = RobustMINE(
            x_dim=embeddings.shape[1],
            y_dim=len(np.unique(labels.cpu().numpy())),
            hidden_size=128
        ).to(self.device)
        
        # Train MINE
        mine.train()
        optimizer = torch.optim.Adam(mine.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Sample batch
            batch_size = min(256, len(embeddings))
            indices = torch.randperm(len(embeddings))[:batch_size]
            batch_embeddings = embeddings[indices]
            batch_labels = labels[indices]
            
            # Convert labels to one-hot
            y_onehot = torch.zeros(batch_size, len(np.unique(labels.cpu().numpy()))).to(self.device)
            y_onehot.scatter_(1, batch_labels.unsqueeze(1), 1)
            
            # Compute MI loss (negative because we want to maximize MI)
            mi_estimate = mine.mi_est(batch_embeddings, y_onehot)
            mi_loss = -mi_estimate  # Negative because we want to maximize MI
            mi_loss.backward()
            optimizer.step()
            
            if epoch % 100 == 0:
                logger.info(f"{name} MINE Epoch {epoch}: Loss = {mi_loss.item():.4f}")
        
        return mine
    
    def train_renyi_estimator(self, embeddings, labels, name, epochs=1500):
        """Train a Renyi MINE v2 estimator"""
        logger.info(f"Pre-training {name} Renyi MINE v2...")
        
        # Create Renyi MINE v2 estimator
        renyi = R_MINE_VAR_v2(
            x_dim=embeddings.shape[1],
            y_dim=len(np.unique(labels.cpu().numpy())),
            hidden_size=128,
            hidden_size_ext=64,
            beta_values=[0.5, 1.0, 2.0],
            var_flag=True
        ).to(self.device)
        
        # Train Renyi MINE v2
        renyi.train()
        optimizer = torch.optim.Adam(renyi.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Sample batch
            batch_size = min(256, len(embeddings))
            indices = torch.randperm(len(embeddings))[:batch_size]
            batch_embeddings = embeddings[indices]
            batch_labels = labels[indices]
            
            # Convert labels to one-hot
            y_onehot = torch.zeros(batch_size, len(np.unique(labels.cpu().numpy()))).to(self.device)
            y_onehot.scatter_(1, batch_labels.unsqueeze(1), 1)
            
            # Compute Renyi MI loss (negative because we want to maximize MI)
            renyi_estimate, renyi_loss = renyi.mi_est(batch_embeddings, y_onehot, lambda_VR=1.0)
            renyi_loss = -renyi_loss  # Negative because we want to maximize MI
            renyi_loss.backward()
            optimizer.step()
            
            if epoch % 300 == 0:
                logger.info(f"{name} Renyi Epoch {epoch}: Loss = {renyi_loss.item():.4f}")
        
        return renyi
    
    def train_wavshape_encoder(self, utility_embeddings, utility_labels, privacy_embeddings, privacy_labels, 
                             utility_mine, privacy_mine, utility_renyi, privacy_renyi, 
                             utility_name, privacy_name, epochs=40):
        """Train WavShape encoder using dual optimization"""
        logger.info(f"Training WavShape encoder: {utility_name} (Utility) vs {privacy_name} (Privacy)")
        
        # Create encoder
        encoder = RobustEncoder(
            input_dim=utility_embeddings.shape[1],
            hidden_dim=512,
            output_dim=utility_embeddings.shape[1]
        ).to(self.device)
        
        # Dual optimization: maximize utility MI, minimize privacy MI
        encoder.train()
        optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Sample batch
            batch_size = min(256, len(utility_embeddings))
            indices = torch.randperm(len(utility_embeddings))[:batch_size]
            batch_embeddings = utility_embeddings[indices]
            batch_utility_labels = utility_labels[indices]
            batch_privacy_labels = privacy_labels[indices]
            
            # Get refined embeddings
            refined_embeddings = encoder(batch_embeddings)
            
            # Convert labels to one-hot
            utility_onehot = torch.zeros(batch_size, len(np.unique(utility_labels.cpu().numpy()))).to(self.device)
            utility_onehot.scatter_(1, batch_utility_labels.unsqueeze(1), 1)
            
            privacy_onehot = torch.zeros(batch_size, len(np.unique(privacy_labels.cpu().numpy()))).to(self.device)
            privacy_onehot.scatter_(1, batch_privacy_labels.unsqueeze(1), 1)
            
            # Compute utility MI (maximize)
            if isinstance(utility_mine, R_MINE_VAR_v2):
                # Renyi MINE v2 needs lambda_VR parameter
                utility_mi, _ = utility_mine.mi_est(refined_embeddings, utility_onehot, lambda_VR=1.0)
            else:
                # Regular MINE
                utility_mi = utility_mine.mi_est(refined_embeddings, utility_onehot)
            utility_loss = -utility_mi  # Negative to maximize
            
            # Compute privacy MI (minimize)
            if isinstance(privacy_mine, R_MINE_VAR_v2):
                # Renyi MINE v2 needs lambda_VR parameter
                privacy_mi, _ = privacy_mine.mi_est(refined_embeddings, privacy_onehot, lambda_VR=1.0)
            else:
                # Regular MINE
                privacy_mi = privacy_mine.mi_est(refined_embeddings, privacy_onehot)
            privacy_loss = privacy_mi  # Positive to minimize
            
            # Total loss: maximize utility, minimize privacy
            total_loss = utility_loss + 1.0 * privacy_loss
            
            total_loss.backward()
            optimizer.step()
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Utility MI = {-utility_loss.item():.4f}, Privacy MI = {privacy_mi.item():.4f}")
        
        return encoder
    
    def evaluate_performance(self, embeddings, utility_labels, privacy_labels, 
                           utility_name, privacy_name, encoder=None):
        """Evaluate classification performance"""
        logger.info(f"Evaluating {utility_name} (Utility) vs {privacy_name} (Privacy) performance...")
        
        # Apply encoder if provided
        if encoder is not None:
            with torch.no_grad():
                refined_embeddings = encoder(embeddings).cpu().numpy()
        else:
            refined_embeddings = embeddings.cpu().numpy()
        
        # Scale data
        scaler = StandardScaler()
        refined_embeddings_scaled = scaler.fit_transform(refined_embeddings)
        
        # Split data
        X_train, X_test, y_util_train, y_util_test, y_priv_train, y_priv_test = train_test_split(
            refined_embeddings_scaled, utility_labels.cpu().numpy(), privacy_labels.cpu().numpy(),
            test_size=0.2, random_state=42, stratify=utility_labels.cpu().numpy()
        )
        
        # Train utility classifier
        util_clf = LogisticRegression(max_iter=2000, random_state=42)
        util_clf.fit(X_train, y_util_train)
        util_pred = util_clf.predict(X_test)
        util_accuracy = accuracy_score(y_util_test, util_pred)
        
        # Train privacy classifier
        priv_clf = LogisticRegression(max_iter=2000, random_state=42)
        priv_clf.fit(X_train, y_priv_train)
        priv_pred = priv_clf.predict(X_test)
        priv_accuracy = accuracy_score(y_priv_test, priv_pred)
        
        logger.info(f"{utility_name} (Utility) Accuracy: {util_accuracy:.4f}")
        logger.info(f"{privacy_name} (Privacy) Accuracy: {priv_accuracy:.4f}")
        
        return {
            'utility_accuracy': util_accuracy,
            'privacy_accuracy': priv_accuracy,
            'utility_classifier': util_clf,
            'privacy_classifier': priv_clf
        }
    
    def run_comparison(self):
        """Run the complete MINE vs Renyi comparison"""
        logger.info("=== RESIDUAL FEATURES MINE vs RENYI COMPARISON ===")
        
        results = {}
        
        # Task 1: Speaker (Utility) vs Emotion (Privacy)
        logger.info("\n=== TASK 1: Speaker (Utility) vs Emotion (Privacy) ===")
        
        # Pre-train MINE estimators
        speaker_mine = self.train_mine_estimator(
            self.embeddings_tensor, self.speaker_labels_tensor, "Speaker", epochs=500
        )
        emotion_mine = self.train_mine_estimator(
            self.embeddings_tensor, self.emotion_labels_tensor, "Emotion", epochs=500
        )
        
        # Pre-train Renyi MINE v2 estimators
        speaker_renyi = self.train_renyi_estimator(
            self.embeddings_tensor, self.speaker_labels_tensor, "Speaker", epochs=1500
        )
        emotion_renyi = self.train_renyi_estimator(
            self.embeddings_tensor, self.emotion_labels_tensor, "Emotion", epochs=1500
        )
        
        # Train WavShape encoders with MINE
        logger.info("Training WavShape encoder with MINE...")
        mine_encoder = self.train_wavshape_encoder(
            self.embeddings_tensor, self.speaker_labels_tensor,
            self.embeddings_tensor, self.emotion_labels_tensor,
            speaker_mine, emotion_mine, speaker_renyi, emotion_renyi,
            "Speaker", "Emotion", epochs=40
        )
        
        # Train WavShape encoders with Renyi MINE v2
        logger.info("Training WavShape encoder with Renyi MINE v2...")
        renyi_encoder = self.train_wavshape_encoder(
            self.embeddings_tensor, self.speaker_labels_tensor,
            self.embeddings_tensor, self.emotion_labels_tensor,
            speaker_renyi, emotion_renyi, speaker_renyi, emotion_renyi,
            "Speaker", "Emotion", epochs=40
        )
        
        # Evaluate performance with both methods
        mine_results = self.evaluate_performance(
            self.embeddings_tensor, self.speaker_labels_tensor, self.emotion_labels_tensor,
            "Speaker", "Emotion", mine_encoder
        )
        
        renyi_results = self.evaluate_performance(
            self.embeddings_tensor, self.speaker_labels_tensor, self.emotion_labels_tensor,
            "Speaker", "Emotion", renyi_encoder
        )
        
        results['speaker_utility_emotion_privacy'] = {
            'mine_results': mine_results,
            'renyi_results': renyi_results,
            'mine_encoder': mine_encoder,
            'renyi_encoder': renyi_encoder
        }
        
        # Task 2: Emotion (Utility) vs Speaker (Privacy)
        logger.info("\n=== TASK 2: Emotion (Utility) vs Speaker (Privacy) ===")
        
        # Train WavShape encoders with MINE for flipped task
        logger.info("Training WavShape encoder with MINE...")
        mine_encoder_2 = self.train_wavshape_encoder(
            self.embeddings_tensor, self.emotion_labels_tensor,
            self.embeddings_tensor, self.speaker_labels_tensor,
            emotion_mine, speaker_mine, emotion_renyi, speaker_renyi,
            "Emotion", "Speaker", epochs=40
        )
        
        # Train WavShape encoders with Renyi MINE v2 for flipped task
        logger.info("Training WavShape encoder with Renyi MINE v2...")
        renyi_encoder_2 = self.train_wavshape_encoder(
            self.embeddings_tensor, self.emotion_labels_tensor,
            self.embeddings_tensor, self.speaker_labels_tensor,
            emotion_renyi, speaker_renyi, emotion_renyi, speaker_renyi,
            "Emotion", "Speaker", epochs=40
        )
        
        # Evaluate performance with both methods
        mine_results_2 = self.evaluate_performance(
            self.embeddings_tensor, self.emotion_labels_tensor, self.speaker_labels_tensor,
            "Emotion", "Speaker", mine_encoder_2
        )
        
        renyi_results_2 = self.evaluate_performance(
            self.embeddings_tensor, self.emotion_labels_tensor, self.speaker_labels_tensor,
            "Emotion", "Speaker", renyi_encoder_2
        )
        
        results['emotion_utility_speaker_privacy'] = {
            'mine_results': mine_results_2,
            'renyi_results': renyi_results_2,
            'mine_encoder': mine_encoder_2,
            'renyi_encoder': renyi_encoder_2
        }
        
        # Create comparison plot
        self.create_comparison_plot(results)
        
        return results
    
    def create_comparison_plot(self, results):
        """Create comparison visualization"""
        logger.info("Creating comparison plot...")
        
        # Extract results
        speaker_util_mine = results['speaker_utility_emotion_privacy']['mine_results']
        speaker_util_renyi = results['speaker_utility_emotion_privacy']['renyi_results']
        emotion_util_mine = results['emotion_utility_speaker_privacy']['mine_results']
        emotion_util_renyi = results['emotion_utility_speaker_privacy']['renyi_results']
        
        # Create figure with 2x2 subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Task 1: Speaker (Utility) vs Emotion (Privacy) - MINE
        categories1 = ['Speaker\n(Utility)', 'Emotion\n(Privacy)']
        mine_acc1 = [speaker_util_mine['utility_accuracy'], speaker_util_mine['privacy_accuracy']]
        renyi_acc1 = [speaker_util_renyi['utility_accuracy'], speaker_util_renyi['privacy_accuracy']]
        
        x = np.arange(len(categories1))
        width = 0.35
        
        bars1_mine = ax1.bar(x - width/2, mine_acc1, width, label='MINE', color='#2E8B57', alpha=0.7)
        bars1_renyi = ax1.bar(x + width/2, renyi_acc1, width, label='Renyi MINE v2', color='#4169E1', alpha=0.7)
        
        ax1.set_title('Task 1: Speaker (Utility) vs Emotion (Privacy)\nMINE vs Renyi MINE v2', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Classification Accuracy', fontsize=12)
        ax1.set_ylim(0, 1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories1)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1_mine, bars1_renyi]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Task 2: Emotion (Utility) vs Speaker (Privacy) - MINE
        categories2 = ['Emotion\n(Utility)', 'Speaker\n(Privacy)']
        mine_acc2 = [emotion_util_mine['utility_accuracy'], emotion_util_mine['privacy_accuracy']]
        renyi_acc2 = [emotion_util_renyi['utility_accuracy'], emotion_util_renyi['privacy_accuracy']]
        
        x2 = np.arange(len(categories2))
        
        bars2_mine = ax2.bar(x2 - width/2, mine_acc2, width, label='MINE', color='#2E8B57', alpha=0.7)
        bars2_renyi = ax2.bar(x2 + width/2, renyi_acc2, width, label='Renyi MINE v2', color='#4169E1', alpha=0.7)
        
        ax2.set_title('Task 2: Emotion (Utility) vs Speaker (Privacy)\nMINE vs Renyi MINE v2', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Classification Accuracy', fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(categories2)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars2_mine, bars2_renyi]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Utility comparison (both tasks)
        utility_categories = ['Speaker\n(Task 1)', 'Emotion\n(Task 2)']
        mine_utility = [speaker_util_mine['utility_accuracy'], emotion_util_mine['utility_accuracy']]
        renyi_utility = [speaker_util_renyi['utility_accuracy'], emotion_util_renyi['utility_accuracy']]
        
        x3 = np.arange(len(utility_categories))
        
        bars3_mine = ax3.bar(x3 - width/2, mine_utility, width, label='MINE', color='#2E8B57', alpha=0.7)
        bars3_renyi = ax3.bar(x3 + width/2, renyi_utility, width, label='Renyi MINE v2', color='#4169E1', alpha=0.7)
        
        ax3.set_title('Utility Accuracy Comparison\nMINE vs Renyi MINE v2', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Classification Accuracy', fontsize=12)
        ax3.set_ylim(0, 1)
        ax3.set_xticks(x3)
        ax3.set_xticklabels(utility_categories)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars3_mine, bars3_renyi]:
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Privacy comparison (both tasks)
        privacy_categories = ['Emotion\n(Task 1)', 'Speaker\n(Task 2)']
        mine_privacy = [speaker_util_mine['privacy_accuracy'], emotion_util_mine['privacy_accuracy']]
        renyi_privacy = [speaker_util_renyi['privacy_accuracy'], emotion_util_renyi['privacy_accuracy']]
        
        x4 = np.arange(len(privacy_categories))
        
        bars4_mine = ax4.bar(x4 - width/2, mine_privacy, width, label='MINE', color='#DC143C', alpha=0.7)
        bars4_renyi = ax4.bar(x4 + width/2, renyi_privacy, width, label='Renyi MINE v2', color='#FF6347', alpha=0.7)
        
        ax4.set_title('Privacy Accuracy Comparison\nMINE vs Renyi MINE v2', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Classification Accuracy', fontsize=12)
        ax4.set_ylim(0, 1)
        ax4.set_xticks(x4)
        ax4.set_xticklabels(privacy_categories)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars4_mine, bars4_renyi]:
            for bar in bars:
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('residual_mine_vs_renyi_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print summary
        logger.info("\n=== MINE vs RENYI COMPARISON SUMMARY ===")
        logger.info(f"Task 1 - Speaker (Utility) vs Emotion (Privacy):")
        logger.info(f"  MINE - Speaker Accuracy: {speaker_util_mine['utility_accuracy']:.4f}, Emotion Accuracy: {speaker_util_mine['privacy_accuracy']:.4f}")
        logger.info(f"  Renyi - Speaker Accuracy: {speaker_util_renyi['utility_accuracy']:.4f}, Emotion Accuracy: {speaker_util_renyi['privacy_accuracy']:.4f}")
        
        logger.info(f"\nTask 2 - Emotion (Utility) vs Speaker (Privacy):")
        logger.info(f"  MINE - Emotion Accuracy: {emotion_util_mine['utility_accuracy']:.4f}, Speaker Accuracy: {emotion_util_mine['privacy_accuracy']:.4f}")
        logger.info(f"  Renyi - Emotion Accuracy: {emotion_util_renyi['utility_accuracy']:.4f}, Speaker Accuracy: {emotion_util_renyi['privacy_accuracy']:.4f}")
        
        # Calculate differences
        speaker_util_diff = speaker_util_renyi['utility_accuracy'] - speaker_util_mine['utility_accuracy']
        emotion_privacy_diff = speaker_util_renyi['privacy_accuracy'] - speaker_util_mine['privacy_accuracy']
        emotion_util_diff = emotion_util_renyi['utility_accuracy'] - emotion_util_mine['utility_accuracy']
        speaker_privacy_diff = emotion_util_renyi['privacy_accuracy'] - emotion_util_mine['privacy_accuracy']
        
        logger.info(f"\nPerformance Differences (Renyi - MINE):")
        logger.info(f"  Speaker Utility: {speaker_util_diff:+.4f}")
        logger.info(f"  Emotion Privacy: {emotion_privacy_diff:+.4f}")
        logger.info(f"  Emotion Utility: {emotion_util_diff:+.4f}")
        logger.info(f"  Speaker Privacy: {speaker_privacy_diff:+.4f}")

def main():
    """Main function"""
    logger.info("Starting Residual Features MINE vs Renyi MINE v2 Comparison")
    
    # Create comparison instance
    comparison = ResidualMineVsRenyiComparison()
    
    # Run comparison
    results = comparison.run_comparison()
    
    logger.info("Comparison completed successfully!")
    logger.info("Generated files:")
    logger.info("- residual_mine_vs_renyi_comparison.png")

if __name__ == "__main__":
    main()