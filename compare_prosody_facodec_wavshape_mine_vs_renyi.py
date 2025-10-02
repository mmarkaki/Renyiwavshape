#!/usr/bin/env python3
"""
Compare WavShape with MINE vs WavShape with Renyi MINE v2 using Expresso dataset 
with FACodec prosody embeddings for emotion (utility) vs speaker (privacy).
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr

# Add the wavshape-main directory to the path
sys.path.append('/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main')

from src.models.models_to_train import Encoder
from src.dual_optimization_encoder import DualOptimizationEncoder
from src.dual_optimization_encoder_renyi import DualOptimizationEncoderRenyi
from src.data.utils import TexShapeDataset
from src.mine import MutualInformationEstimator, Mine

# Import MI estimators from wavshape-main
sys.path.append('/home/mmarkaki/mutualInfoPlaachtaa/wavshape-main')
from mi_estimators_new import R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ProsodyFACodecWavShapeConfig:
    """Configuration for prosody FACodec WavShape comparison."""
    # Data paths
    prosody_embeddings_path: str = "extracted_prosody_embeddings/facodec_prosody_embeddings.npy"
    emotion_labels_path: str = "extracted_prosody_embeddings/emotion_labels.npy"
    speaker_labels_path: str = "extracted_prosody_embeddings/speaker_labels.npy"
    
    # Model parameters
    input_dim: int = 1024  # FACodec prosody embedding dimension
    hidden_dim: int = 256
    output_dim: int = 64
    
    # Training parameters
    mine_epochs: int = 500
    renyi_epochs: int = 1500
    batch_size: int = 32
    learning_rate: float = 1e-3
    beta: float = 1.0  # Privacy-utility trade-off
    
    # MI estimation parameters
    mine_batch_size: int = -1  # Use all data
    mine_patience: int = 200
    
    # Output paths
    output_dir: str = "prosody_facodec_comparison_results"
    
    # Random seed
    random_seed: int = 42

class ProsodyFACodecWavShapeComparison:
    """Compare WavShape with MINE vs Renyi MINE v2 using prosody features."""
    
    def __init__(self, config: ProsodyFACodecWavShapeConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set random seeds for reproducibility
        torch.manual_seed(config.random_seed)
        np.random.seed(config.random_seed)
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def load_prosody_facodec_embeddings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load prosody FACodec embeddings and labels."""
        logger.info("Loading prosody FACodec embeddings...")
        
        # Load embeddings and labels
        prosody_embeddings = np.load(self.config.prosody_embeddings_path)
        emotion_labels = np.load(self.config.emotion_labels_path)
        speaker_labels = np.load(self.config.speaker_labels_path)
        
        # Convert to torch tensors
        prosody_embeddings = torch.tensor(prosody_embeddings, dtype=torch.float32)
        emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
        speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
        
        logger.info(f"Loaded {len(prosody_embeddings)} prosody samples")
        logger.info(f"Prosody embeddings shape: {prosody_embeddings.shape}")
        logger.info(f"Emotion labels: {torch.unique(emotion_labels)}")
        logger.info(f"Speaker labels: {torch.unique(speaker_labels)}")
        
        # Quick analysis of prosody features
        logger.info("Analyzing prosody feature correlations...")
        for i in range(min(5, prosody_embeddings.shape[1])):
            emotion_corr, _ = pearsonr(prosody_embeddings[:, i].numpy(), emotion_labels.numpy())
            speaker_corr, _ = pearsonr(prosody_embeddings[:, i].numpy(), speaker_labels.numpy())
            logger.info(f"Dimension {i}: emotion_corr={emotion_corr:.4f}, speaker_corr={speaker_corr:.4f}")
        
        return prosody_embeddings, emotion_labels, speaker_labels
    
    def create_dataset(self, embeddings: torch.Tensor, emotion_labels: torch.Tensor, 
                      speaker_labels: torch.Tensor) -> TexShapeDataset:
        """Create TexShapeDataset with flipped utility/privacy tasks."""
        # FLIPPED: Emotion as utility (what we want to preserve), Speaker as privacy (what we want to protect)
        return TexShapeDataset(
            embeddings=embeddings,
            label1=emotion_labels,  # UTILITY: Emotion classification
            label2=speaker_labels   # PRIVACY: Speaker identity
        )
    
    def train_wavshape_with_mine(self, dataset: TexShapeDataset) -> Dict:
        """Train WavShape with MINE for MI estimation."""
        logger.info("Training WavShape with MINE...")
        
        # Create encoder
        encoder = Encoder(
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            out_dim=self.config.output_dim
        ).to(self.device)
        
        # Create data loader
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=True
        )
        
        # Create dual optimization encoder with MINE
        dual_opt = DualOptimizationEncoder(
            experiment_params=None,  # We'll set this manually
            encoder_model=encoder,
            data_loader=data_loader,
            device=self.device,
            experiment_dir_path=self.output_dir
        )
        
        # Train the encoder
        dual_opt.train_encoder(
            num_batches_final_MI=1,
            include_privacy=True,
            include_utility=True,
            gradient_batch_size=1
        )
        
        # Get refined embeddings
        with torch.no_grad():
            refined_embeddings = encoder(dataset.embeddings.to(self.device))
        
        # Evaluate performance
        results = self.evaluate_performance(
            original_embeddings=dataset.embeddings,
            refined_embeddings=refined_embeddings,
            emotion_labels=dataset.label1,
            speaker_labels=dataset.label2,
            method_name="MINE"
        )
        
        # Save model
        torch.save(encoder.state_dict(), self.output_dir / "mine_encoder.pt")
        
        return results
    
    def train_wavshape_with_renyi_mine(self, dataset: TexShapeDataset) -> Dict:
        """Train WavShape with Renyi MINE v2 for MI estimation."""
        logger.info("Training WavShape with Renyi MINE v2...")
        
        # Create encoder
        encoder = Encoder(
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            out_dim=self.config.output_dim
        ).to(self.device)
        
        # Create data loader
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=True
        )
        
        # Create dual optimization encoder with Renyi MINE v2
        dual_opt = DualOptimizationEncoderRenyi(
            experiment_params=None,  # We'll set this manually
            encoder_model=encoder,
            data_loader=data_loader,
            device=self.device,
            experiment_dir_path=self.output_dir
        )
        
        # Train the encoder
        dual_opt.train_encoder(
            num_batches_final_MI=1,
            include_privacy=True,
            include_utility=True,
            gradient_batch_size=1
        )
        
        # Get refined embeddings
        with torch.no_grad():
            refined_embeddings = encoder(dataset.embeddings.to(self.device))
        
        # Evaluate performance
        results = self.evaluate_performance(
            original_embeddings=dataset.embeddings,
            refined_embeddings=refined_embeddings,
            emotion_labels=dataset.label1,
            speaker_labels=dataset.label2,
            method_name="Renyi_MINE_v2"
        )
        
        # Save model
        torch.save(encoder.state_dict(), self.output_dir / "renyi_mine_encoder.pt")
        
        return results
    
    def evaluate_performance(self, original_embeddings: torch.Tensor, 
                           refined_embeddings: torch.Tensor,
                           emotion_labels: torch.Tensor, 
                           speaker_labels: torch.Tensor,
                           method_name: str) -> Dict:
        """Evaluate the performance of the refined embeddings."""
        logger.info(f"Evaluating {method_name} performance...")
        
        # Convert to numpy for sklearn
        orig_emb = original_embeddings.cpu().numpy()
        ref_emb = refined_embeddings.cpu().numpy()
        emotion_labels_np = emotion_labels.numpy()
        speaker_labels_np = speaker_labels.numpy()
        
        # Split data
        X_train_orig, X_test_orig, y_emotion_train, y_emotion_test = train_test_split(
            orig_emb, emotion_labels_np, test_size=0.3, random_state=42
        )
        X_train_ref, X_test_ref, _, _ = train_test_split(
            ref_emb, emotion_labels_np, test_size=0.3, random_state=42
        )
        
        # Train emotion classifiers (utility task)
        emotion_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
        emotion_clf_orig.fit(X_train_orig, y_emotion_train)
        emotion_acc_orig = emotion_clf_orig.score(X_test_orig, y_emotion_test)
        
        emotion_clf_ref = LogisticRegression(random_state=42, max_iter=1000)
        emotion_clf_ref.fit(X_train_ref, y_emotion_train)
        emotion_acc_ref = emotion_clf_ref.score(X_test_ref, y_emotion_test)
        
        # Train speaker classifiers (privacy task)
        X_train_orig, X_test_orig, y_speaker_train, y_speaker_test = train_test_split(
            orig_emb, speaker_labels_np, test_size=0.3, random_state=42
        )
        X_train_ref, X_test_ref, _, _ = train_test_split(
            ref_emb, speaker_labels_np, test_size=0.3, random_state=42
        )
        
        speaker_clf_orig = LogisticRegression(random_state=42, max_iter=1000)
        speaker_clf_orig.fit(X_train_orig, y_speaker_train)
        speaker_acc_orig = speaker_clf_orig.score(X_test_orig, y_speaker_test)
        
        speaker_clf_ref = LogisticRegression(random_state=42, max_iter=1000)
        speaker_clf_ref.fit(X_train_ref, y_speaker_train)
        speaker_acc_ref = speaker_clf_ref.score(X_test_ref, y_speaker_test)
        
        # Calculate MI estimates
        mi_utility_orig = self.estimate_mi(orig_emb, emotion_labels_np)
        mi_utility_ref = self.estimate_mi(ref_emb, emotion_labels_np)
        mi_privacy_orig = self.estimate_mi(orig_emb, speaker_labels_np)
        mi_privacy_ref = self.estimate_mi(ref_emb, speaker_labels_np)
        
        results = {
            'method': method_name,
            'emotion_accuracy_original': emotion_acc_orig,
            'emotion_accuracy_refined': emotion_acc_ref,
            'speaker_accuracy_original': speaker_acc_orig,
            'speaker_accuracy_refined': speaker_acc_ref,
            'mi_utility_original': mi_utility_orig,
            'mi_utility_refined': mi_utility_ref,
            'mi_privacy_original': mi_privacy_orig,
            'mi_privacy_refined': mi_privacy_ref,
            'utility_preservation': emotion_acc_ref / emotion_acc_orig if emotion_acc_orig > 0 else 0,
            'privacy_protection': 1 - (speaker_acc_ref / speaker_acc_orig) if speaker_acc_orig > 0 else 0,
            'privacy_utility_tradeoff': mi_privacy_ref / mi_utility_ref if mi_utility_ref > 0 else float('inf')
        }
        
        logger.info(f"{method_name} Results:")
        logger.info(f"  Emotion Accuracy: {emotion_acc_orig:.3f} → {emotion_acc_ref:.3f}")
        logger.info(f"  Speaker Accuracy: {speaker_acc_orig:.3f} → {speaker_acc_ref:.3f}")
        logger.info(f"  Utility MI: {mi_utility_orig:.3f} → {mi_utility_ref:.3f}")
        logger.info(f"  Privacy MI: {mi_privacy_orig:.3f} → {mi_privacy_ref:.3f}")
        logger.info(f"  Utility Preservation: {results['utility_preservation']:.3f}")
        logger.info(f"  Privacy Protection: {results['privacy_protection']:.3f}")
        
        return results
    
    def estimate_mi(self, embeddings: np.ndarray, labels: np.ndarray) -> float:
        """Estimate mutual information between embeddings and labels."""
        try:
            # Simple correlation-based MI estimate
            correlations = []
            for i in range(min(10, embeddings.shape[1])):
                corr, _ = pearsonr(embeddings[:, i], labels)
                correlations.append(abs(corr))
            return np.mean(correlations)
        except:
            return 0.0
    
    def plot_comparison(self, mine_results: Dict, renyi_results: Dict):
        """Plot comparison between MINE and Renyi MINE v2 results."""
        logger.info("Creating comparison plots...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Emotion Classification Accuracy (Utility)
        methods = ['MINE', 'Renyi MINE v2']
        emotion_acc_orig = [mine_results['emotion_accuracy_original'], renyi_results['emotion_accuracy_original']]
        emotion_acc_ref = [mine_results['emotion_accuracy_refined'], renyi_results['emotion_accuracy_refined']]
        
        x = np.arange(len(methods))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, emotion_acc_orig, width, label='Original', alpha=0.7)
        axes[0, 0].bar(x + width/2, emotion_acc_ref, width, label='Refined', alpha=0.7)
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Emotion Classification (Utility)')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(methods)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Speaker Classification Accuracy (Privacy)
        speaker_acc_orig = [mine_results['speaker_accuracy_original'], renyi_results['speaker_accuracy_original']]
        speaker_acc_ref = [mine_results['speaker_accuracy_refined'], renyi_results['speaker_accuracy_refined']]
        
        axes[0, 1].bar(x - width/2, speaker_acc_orig, width, label='Original', alpha=0.7)
        axes[0, 1].bar(x + width/2, speaker_acc_ref, width, label='Refined', alpha=0.7)
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Speaker Classification (Privacy)')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(methods)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. MI Values
        mi_utility_orig = [mine_results['mi_utility_original'], renyi_results['mi_utility_original']]
        mi_utility_ref = [mine_results['mi_utility_refined'], renyi_results['mi_utility_refined']]
        mi_privacy_orig = [mine_results['mi_privacy_original'], renyi_results['mi_privacy_original']]
        mi_privacy_ref = [mine_results['mi_privacy_refined'], renyi_results['mi_privacy_refined']]
        
        axes[1, 0].bar(x - width/2, mi_utility_orig, width, label='Utility MI (Original)', alpha=0.7)
        axes[1, 0].bar(x + width/2, mi_utility_ref, width, label='Utility MI (Refined)', alpha=0.7)
        axes[1, 0].set_ylabel('MI Value')
        axes[1, 0].set_title('Utility MI (Emotion)')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(methods)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].bar(x - width/2, mi_privacy_orig, width, label='Privacy MI (Original)', alpha=0.7)
        axes[1, 1].bar(x + width/2, mi_privacy_ref, width, label='Privacy MI (Refined)', alpha=0.7)
        axes[1, 1].set_ylabel('MI Value')
        axes[1, 1].set_title('Privacy MI (Speaker)')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(methods)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "prosody_facodec_comparison.png", dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / "prosody_facodec_comparison.pdf", bbox_inches='tight')
        plt.show()
        
        # Create summary table
        self.create_summary_table(mine_results, renyi_results)
    
    def create_summary_table(self, mine_results: Dict, renyi_results: Dict):
        """Create a summary table of results."""
        logger.info("Creating summary table...")
        
        # Create comparison table
        data = {
            'Metric': [
                'Emotion Accuracy (Original)',
                'Emotion Accuracy (Refined)',
                'Speaker Accuracy (Original)',
                'Speaker Accuracy (Refined)',
                'Utility MI (Original)',
                'Utility MI (Refined)',
                'Privacy MI (Original)',
                'Privacy MI (Refined)',
                'Utility Preservation',
                'Privacy Protection',
                'Privacy-Utility Trade-off'
            ],
            'MINE': [
                f"{mine_results['emotion_accuracy_original']:.3f}",
                f"{mine_results['emotion_accuracy_refined']:.3f}",
                f"{mine_results['speaker_accuracy_original']:.3f}",
                f"{mine_results['speaker_accuracy_refined']:.3f}",
                f"{mine_results['mi_utility_original']:.3f}",
                f"{mine_results['mi_utility_refined']:.3f}",
                f"{mine_results['mi_privacy_original']:.3f}",
                f"{mine_results['mi_privacy_refined']:.3f}",
                f"{mine_results['utility_preservation']:.3f}",
                f"{mine_results['privacy_protection']:.3f}",
                f"{mine_results['privacy_utility_tradeoff']:.3f}"
            ],
            'Renyi MINE v2': [
                f"{renyi_results['emotion_accuracy_original']:.3f}",
                f"{renyi_results['emotion_accuracy_refined']:.3f}",
                f"{renyi_results['speaker_accuracy_original']:.3f}",
                f"{renyi_results['speaker_accuracy_refined']:.3f}",
                f"{renyi_results['mi_utility_original']:.3f}",
                f"{renyi_results['mi_utility_refined']:.3f}",
                f"{renyi_results['mi_privacy_original']:.3f}",
                f"{renyi_results['mi_privacy_refined']:.3f}",
                f"{renyi_results['utility_preservation']:.3f}",
                f"{renyi_results['privacy_protection']:.3f}",
                f"{renyi_results['privacy_utility_tradeoff']:.3f}"
            ]
        }
        
        # Save as CSV
        import pandas as pd
        df = pd.DataFrame(data)
        df.to_csv(self.output_dir / "prosody_facodec_comparison_results.csv", index=False)
        
        # Print table
        print("\n" + "="*80)
        print("PROSODY FACODEC WAVSHAPE COMPARISON RESULTS")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        logger.info(f"Results saved to {self.output_dir}")
    
    def run_comparison(self):
        """Run the complete comparison."""
        logger.info("Starting Prosody FACodec WavShape comparison...")
        
        # Load data
        prosody_embeddings, emotion_labels, speaker_labels = self.load_prosody_facodec_embeddings()
        
        # Create dataset
        dataset = self.create_dataset(prosody_embeddings, emotion_labels, speaker_labels)
        
        # Train with MINE
        mine_results = self.train_wavshape_with_mine(dataset)
        
        # Train with Renyi MINE v2
        renyi_results = self.train_wavshape_with_renyi_mine(dataset)
        
        # Plot comparison
        self.plot_comparison(mine_results, renyi_results)
        
        logger.info("Comparison completed!")

def main():
    """Main function to run the comparison."""
    config = ProsodyFACodecWavShapeConfig()
    comparison = ProsodyFACodecWavShapeComparison(config)
    comparison.run_comparison()

if __name__ == "__main__":
    main()
