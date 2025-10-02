#!/usr/bin/env python3
"""
Comprehensive evaluation script for WavShape project results.
This script evaluates the trained encoder model on utility and privacy metrics.
"""

import torch
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Tuple, List
import logging
from dataclasses import dataclass

from src.test.utility_privacy import UtilityPrivacyTester
from src.test.compression import CompressionTester
from src.test.utils import TestParams, TestStats
from src.utils.config import ExperimentParams, load_experiment_params
from src.data.mnli import load_mnli
from src.utils.config import MNLICombinationType
from src.models.utils import create_encoder_model

@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    utility_accuracy: float
    privacy_accuracy: float
    utility_auc: float
    privacy_auc: float
    mutual_info_utility: float
    mutual_info_privacy: float
    compression_ratio: float

class WavShapeEvaluator:
    """Main evaluator class for WavShape results."""
    
    def __init__(self, experiment_dir: Path, device_idx: int = 0):
        self.experiment_dir = Path(experiment_dir)
        self.device = torch.device(f"cuda:{device_idx}" if torch.cuda.is_available() else "cpu")
        self.device_idx = device_idx
        
        # Load experiment configuration
        self.config_path = self.experiment_dir / ".hydra" / "config.yaml"
        self.experiment_params = self._load_experiment_params()
        
        # Find encoder weights
        self.encoder_weights_dir = self.experiment_dir / "encoder_weights"
        self.encoder_weights_path = self._find_latest_encoder_weights()
        
        print(f"🔍 Evaluating experiment: {self.experiment_dir}")
        print(f"🤖 Encoder weights: {self.encoder_weights_path}")
        
    def _load_experiment_params(self) -> ExperimentParams:
        """Load experiment parameters from config."""
        import hydra
        from omegaconf import DictConfig
        
        with hydra.initialize_config_dir(version_base="1.2", config_dir="configs"):
            config = hydra.compose(config_name="config.yaml")
        
        return load_experiment_params(config)
    
    def _find_latest_encoder_weights(self) -> Path:
        """Find the latest encoder weights file."""
        if not self.encoder_weights_dir.exists():
            raise FileNotFoundError(f"Encoder weights directory not found: {self.encoder_weights_dir}")
        
        weight_files = list(self.encoder_weights_dir.glob("model_*.pt"))
        if not weight_files:
            raise FileNotFoundError(f"No encoder weight files found in {self.encoder_weights_dir}")
        
        # Sort by epoch number and get the latest
        latest_weights = sorted(weight_files, key=lambda x: int(x.stem.split("_")[-1]))[-1]
        return latest_weights
    
    def evaluate_utility_privacy(self) -> Dict:
        """Evaluate utility and privacy performance."""
        print("📊 Evaluating utility and privacy...")
        
        # Create test parameters
        test_params = TestParams(
            max_epoch=50,  # Quick evaluation
            batch_size=1024,
            device_idx=self.device_idx
        )
        
        # Create tester
        tester = UtilityPrivacyTester(
            experiment_params=self.experiment_params,
            test_params=test_params,
            encoder_weights_path=self.encoder_weights_path
        )
        
        # Run evaluation
        tester.run_all_tests()
        
        # Extract results
        results = {}
        for test_type, (utility_stats, privacy_stats) in tester.test_type_stats.items():
            results[test_type] = {
                'utility_accuracy': utility_stats.validation_acc,
                'privacy_accuracy': privacy_stats.validation_acc,
                'utility_auc': utility_stats.validation_auc_score,
                'privacy_auc': privacy_stats.validation_auc_score,
                'utility_train_acc': utility_stats.train_acc,
                'privacy_train_acc': privacy_stats.train_acc
            }
        
        return results
    
    def evaluate_compression(self) -> Dict:
        """Evaluate compression performance."""
        print("🗜️  Evaluating compression...")
        
        # Create test parameters
        test_params = TestParams(
            max_epoch=50,
            batch_size=1024,
            device_idx=self.device_idx
        )
        
        # Create tester
        tester = CompressionTester(
            experiment_params=self.experiment_params,
            test_params=test_params,
            encoder_weights_path=self.encoder_weights_path
        )
        
        # Run evaluation
        tester.run_all_tests()
        
        # Extract results
        results = {}
        for test_type, (first_stats, second_stats) in tester.test_type_stats.items():
            results[test_type] = {
                'first_accuracy': first_stats.validation_acc,
                'second_accuracy': second_stats.validation_acc,
                'first_auc': first_stats.validation_auc_score,
                'second_auc': second_stats.validation_auc_score
            }
        
        return results
    
    def calculate_mutual_information(self) -> Tuple[float, float]:
        """Calculate mutual information between embeddings and labels."""
        print("🔗 Calculating mutual information...")
        
        # Load data
        train_dataset, validation_dataset = load_mnli(
            data_loc=Path(self.experiment_params.dataset_params.dataset_loc),
            st_model_name=self.experiment_params.dataset_params.st_model_name,
            device=self.device,
            combination_type=MNLICombinationType(self.experiment_params.dataset_params.combination_type),
        )
        
        # Load encoder
        encoder = create_encoder_model(
            model_name=self.experiment_params.encoder_params.encoder_model_name,
            model_params=self.experiment_params.encoder_params.encoder_model_params
        )
        encoder.load_state_dict(torch.load(self.encoder_weights_path, map_location=self.device))
        encoder.to(self.device)
        encoder.eval()
        
        # Get encoded embeddings
        with torch.no_grad():
            encoded_embeddings = encoder(train_dataset.embeddings.to(self.device))
        
        # Calculate MI (simplified estimation)
        # In practice, you'd use the MINE estimator here
        mi_utility = self._estimate_mi(encoded_embeddings, train_dataset.label1)
        mi_privacy = self._estimate_mi(encoded_embeddings, train_dataset.label2)
        
        return mi_utility, mi_privacy
    
    def _estimate_mi(self, embeddings: torch.Tensor, labels: torch.Tensor) -> float:
        """Simple MI estimation using correlation."""
        # This is a simplified estimation - in practice use MINE
        correlations = []
        for i in range(embeddings.shape[1]):
            corr = torch.corrcoef(torch.stack([embeddings[:, i], labels.float()]))[0, 1]
            if not torch.isnan(corr):
                correlations.append(corr.abs().item())
        
        return np.mean(correlations) if correlations else 0.0
    
    def calculate_compression_ratio(self) -> float:
        """Calculate compression ratio."""
        # Load original data dimensions
        train_dataset, _ = load_mnli(
            data_loc=Path(self.experiment_params.dataset_params.dataset_loc),
            st_model_name=self.experiment_params.dataset_params.st_model_name,
            device=self.device,
            combination_type=MNLICombinationType(self.experiment_params.dataset_params.combination_type),
        )
        
        original_dim = train_dataset.embeddings.shape[1]
        compressed_dim = self.experiment_params.encoder_params.encoder_model_params["out_dim"]
        
        return original_dim / compressed_dim
    
    def run_comprehensive_evaluation(self) -> EvaluationResults:
        """Run comprehensive evaluation."""
        print("🚀 Starting comprehensive evaluation...")
        
        # Evaluate utility and privacy
        utility_privacy_results = self.evaluate_utility_privacy()
        
        # Evaluate compression
        compression_results = self.evaluate_compression()
        
        # Calculate mutual information
        mi_utility, mi_privacy = self.calculate_mutual_information()
        
        # Calculate compression ratio
        compression_ratio = self.calculate_compression_ratio()
        
        # Get main results (assuming TEXSHAPE test type)
        texshape_results = utility_privacy_results.get('TEXSHAPE', {})
        
        results = EvaluationResults(
            utility_accuracy=texshape_results.get('utility_accuracy', 0.0),
            privacy_accuracy=texshape_results.get('privacy_accuracy', 0.0),
            utility_auc=texshape_results.get('utility_auc', 0.0),
            privacy_auc=texshape_results.get('privacy_auc', 0.0),
            mutual_info_utility=mi_utility,
            mutual_info_privacy=mi_privacy,
            compression_ratio=compression_ratio
        )
        
        # Save detailed results
        self._save_results(utility_privacy_results, compression_results, results)
        
        return results
    
    def _save_results(self, utility_privacy_results: Dict, compression_results: Dict, summary_results: EvaluationResults):
        """Save evaluation results."""
        results_dir = self.experiment_dir / "evaluation"
        results_dir.mkdir(exist_ok=True)
        
        # Save detailed results
        with open(results_dir / "utility_privacy_results.pkl", "wb") as f:
            pickle.dump(utility_privacy_results, f)
        
        with open(results_dir / "compression_results.pkl", "wb") as f:
            pickle.dump(compression_results, f)
        
        # Save summary
        summary = {
            'utility_accuracy': summary_results.utility_accuracy,
            'privacy_accuracy': summary_results.privacy_accuracy,
            'utility_auc': summary_results.utility_auc,
            'privacy_auc': summary_results.privacy_auc,
            'mutual_info_utility': summary_results.mutual_info_utility,
            'mutual_info_privacy': summary_results.mutual_info_privacy,
            'compression_ratio': summary_results.compression_ratio
        }
        
        with open(results_dir / "evaluation_summary.pkl", "wb") as f:
            pickle.dump(summary, f)
        
        print(f"💾 Results saved to: {results_dir}")
    
    def print_results(self, results: EvaluationResults):
        """Print evaluation results in a nice format."""
        print("\n" + "="*60)
        print("📊 WAVSHAPE EVALUATION RESULTS")
        print("="*60)
        
        print(f"\n🎯 UTILITY PERFORMANCE:")
        print(f"   Accuracy: {results.utility_accuracy:.4f}")
        print(f"   AUC:      {results.utility_auc:.4f}")
        print(f"   MI:       {results.mutual_info_utility:.4f}")
        
        print(f"\n🔒 PRIVACY PERFORMANCE:")
        print(f"   Accuracy: {results.privacy_accuracy:.4f}")
        print(f"   AUC:      {results.privacy_auc:.4f}")
        print(f"   MI:       {results.mutual_info_privacy:.4f}")
        
        print(f"\n🗜️  COMPRESSION:")
        print(f"   Ratio:    {results.compression_ratio:.2f}x")
        
        print(f"\n📈 INTERPRETATION:")
        if results.utility_accuracy > 0.7:
            print("   ✅ Good utility preservation")
        else:
            print("   ⚠️  Utility could be improved")
            
        if results.privacy_accuracy < 0.6:
            print("   ✅ Good privacy protection")
        else:
            print("   ⚠️  Privacy protection could be improved")
            
        if results.compression_ratio > 2.0:
            print("   ✅ Good compression achieved")
        else:
            print("   ⚠️  Limited compression")
        
        print("="*60)

def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate WavShape results")
    parser.add_argument("--experiment_dir", type=str, required=True, 
                       help="Path to experiment directory")
    parser.add_argument("--device_idx", type=int, default=0,
                       help="GPU device index")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = WavShapeEvaluator(
        experiment_dir=args.experiment_dir,
        device_idx=args.device_idx
    )
    
    # Run evaluation
    results = evaluator.run_comprehensive_evaluation()
    
    # Print results
    evaluator.print_results(results)

if __name__ == "__main__":
    main() 