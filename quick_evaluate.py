#!/usr/bin/env python3
"""
Quick evaluation script for WavShape results.
This script provides a simple way to evaluate training results without running full test suites.
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def load_training_logs(experiment_dir: Path):
    """Load training logs from TensorBoard or other sources."""
    print(f"📊 Loading training logs from: {experiment_dir}")
    
    # Look for TensorBoard logs
    tb_logs = list(experiment_dir.glob("**/MINE_logs"))
    if tb_logs:
        print(f"   Found TensorBoard logs: {tb_logs}")
    
    # Look for encoder weights
    encoder_weights = list((experiment_dir / "encoder_weights").glob("model_*.pt"))
    if encoder_weights:
        print(f"   Found encoder weights: {len(encoder_weights)} files")
        latest_weights = sorted(encoder_weights, key=lambda x: int(x.stem.split("_")[-1]))[-1]
        print(f"   Latest weights: {latest_weights}")
        return latest_weights
    
    return None

def evaluate_encoder_performance(encoder_weights_path: Path, data_path: Path):
    """Evaluate encoder performance on utility and privacy tasks."""
    print("🔍 Evaluating encoder performance...")
    
    # Load data
    from src.data.mnli import load_mnli
    from src.utils.config import MNLICombinationType
    from src.models.utils import create_encoder_model
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load datasets
    train_dataset, val_dataset = load_mnli(
        data_loc=data_path,
        st_model_name="all-MiniLM-L12-v2",
        device=device,
        combination_type=MNLICombinationType.CONCAT,
    )
    
    # Load encoder configuration from experiment
    config_path = encoder_weights_path.parent.parent / ".hydra" / "config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        encoder_params = config['encoder']['encoder_model_params']
        print(f"📋 Using encoder config from experiment: {encoder_params}")
    else:
        # Fallback to default config
        encoder_params = {"in_dim": 768, "hidden_dims": [256, 128], "out_dim": 128}
        print(f"⚠️  No config found, using default: {encoder_params}")
    
    # Load encoder
    encoder = create_encoder_model(
        model_name="DenseEncoder",
        model_params=encoder_params
    )
    encoder.load_state_dict(torch.load(encoder_weights_path, map_location=device))
    encoder.to(device)
    encoder.eval()
    
    # Get encoded embeddings
    with torch.no_grad():
        train_encoded = encoder(train_dataset.embeddings.to(device)).cpu().numpy()
        val_encoded = encoder(val_dataset.embeddings.to(device)).cpu().numpy()
    
    # Evaluate utility task (label1)
    print("🎯 Evaluating utility task...")
    utility_acc, utility_auc = evaluate_task(
        train_encoded, train_dataset.label1.numpy(),
        val_encoded, val_dataset.label1.numpy(),
        task_name="Utility (MNLI Labels)"
    )
    
    # Evaluate privacy task (label2)
    print("🔒 Evaluating privacy task...")
    privacy_acc, privacy_auc = evaluate_task(
        train_encoded, train_dataset.label2.numpy(),
        val_encoded, val_dataset.label2.numpy(),
        task_name="Privacy (Genre Labels)"
    )
    
    return {
        'utility_accuracy': utility_acc,
        'utility_auc': utility_auc,
        'privacy_accuracy': privacy_acc,
        'privacy_auc': privacy_auc,
        'compression_ratio': train_dataset.embeddings.shape[1] / train_encoded.shape[1]
    }

def evaluate_task(X_train, y_train, X_val, y_val, task_name: str):
    """Evaluate a specific task using logistic regression."""
    # Train logistic regression
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train, y_train)
    
    # Predictions
    y_pred = clf.predict(X_val)
    y_proba = clf.predict_proba(X_val)
    
    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)
    
    # AUC (handle multiclass)
    if len(np.unique(y_val)) == 2:
        auc = roc_auc_score(y_val, y_proba[:, 1])
    else:
        auc = roc_auc_score(y_val, y_proba, multi_class='ovr', average='macro')
    
    print(f"   {task_name}:")
    print(f"     Accuracy: {accuracy:.4f}")
    print(f"     AUC:      {auc:.4f}")
    
    return accuracy, auc

def visualize_embeddings(encoder_weights_path: Path, data_path: Path, save_path: Path):
    """Create t-SNE visualization of embeddings."""
    print("🎨 Creating embedding visualization...")
    
    from src.data.mnli import load_mnli
    from src.utils.config import MNLICombinationType
    from src.models.utils import create_encoder_model
    from sklearn.manifold import TSNE
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load data and encoder
    train_dataset, _ = load_mnli(
        data_loc=data_path,
        st_model_name="all-MiniLM-L12-v2",
        device=device,
        combination_type=MNLICombinationType.CONCAT,
    )
    
    # Load encoder configuration from experiment
    config_path = encoder_weights_path.parent.parent / ".hydra" / "config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        encoder_params = config['encoder']['encoder_model_params']
    else:
        # Fallback to default config
        encoder_params = {"in_dim": 768, "hidden_dims": [256, 128], "out_dim": 128}
    
    encoder = create_encoder_model(
        model_name="DenseEncoder",
        model_params=encoder_params
    )
    encoder.load_state_dict(torch.load(encoder_weights_path, map_location=device))
    encoder.to(device)
    encoder.eval()
    
    # Get encoded embeddings (sample for visualization)
    sample_size = min(1000, len(train_dataset))
    indices = np.random.choice(len(train_dataset), sample_size, replace=False)
    
    with torch.no_grad():
        sample_embeddings = encoder(train_dataset.embeddings[indices].to(device)).cpu().numpy()
        sample_labels1 = train_dataset.label1[indices].numpy()
        sample_labels2 = train_dataset.label2[indices].numpy()
    
    # Create t-SNE visualization
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(sample_embeddings)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Utility labels
    scatter1 = ax1.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=sample_labels1, cmap='viridis', alpha=0.7)
    ax1.set_title('Embeddings by Utility Labels (MNLI)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('t-SNE 1')
    ax1.set_ylabel('t-SNE 2')
    plt.colorbar(scatter1, ax=ax1)
    
    # Privacy labels
    scatter2 = ax2.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=sample_labels2, cmap='plasma', alpha=0.7)
    ax2.set_title('Embeddings by Privacy Labels (Genre)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('t-SNE 1')
    ax2.set_ylabel('t-SNE 2')
    plt.colorbar(scatter2, ax=ax2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   Visualization saved to: {save_path}")

def print_evaluation_summary(results: dict):
    """Print a nice summary of evaluation results."""
    print("\n" + "="*60)
    print("📊 WAVSHAPE QUICK EVALUATION RESULTS")
    print("="*60)
    
    print(f"\n🎯 UTILITY PERFORMANCE:")
    print(f"   Accuracy: {results['utility_accuracy']:.4f}")
    print(f"   AUC:      {results['utility_auc']:.4f}")
    
    print(f"\n🔒 PRIVACY PERFORMANCE:")
    print(f"   Accuracy: {results['privacy_accuracy']:.4f}")
    print(f"   AUC:      {results['privacy_auc']:.4f}")
    
    print(f"\n🗜️  COMPRESSION:")
    print(f"   Ratio:    {results['compression_ratio']:.2f}x")
    
    print(f"\n📈 INTERPRETATION:")
    
    # Utility interpretation
    if results['utility_accuracy'] > 0.7:
        print("   ✅ Good utility preservation")
    elif results['utility_accuracy'] > 0.5:
        print("   ⚠️  Moderate utility preservation")
    else:
        print("   ❌ Poor utility preservation")
    
    # Privacy interpretation
    if results['privacy_accuracy'] < 0.6:
        print("   ✅ Good privacy protection")
    elif results['privacy_accuracy'] < 0.8:
        print("   ⚠️  Moderate privacy protection")
    else:
        print("   ❌ Poor privacy protection")
    
    # Compression interpretation
    if results['compression_ratio'] > 5.0:
        print("   ✅ High compression achieved")
    elif results['compression_ratio'] > 2.0:
        print("   ✅ Good compression achieved")
    else:
        print("   ⚠️  Limited compression")
    
    # Overall assessment
    utility_score = results['utility_accuracy']
    privacy_score = 1.0 - results['privacy_accuracy']  # Lower accuracy = better privacy
    compression_score = min(results['compression_ratio'] / 10.0, 1.0)
    
    overall_score = (utility_score + privacy_score + compression_score) / 3
    print(f"\n🏆 OVERALL SCORE: {overall_score:.3f}")
    
    if overall_score > 0.7:
        print("   🎉 Excellent performance!")
    elif overall_score > 0.5:
        print("   👍 Good performance")
    else:
        print("   🔧 Room for improvement")
    
    print("="*60)

def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Quick evaluation of WavShape results")
    parser.add_argument("--experiment_dir", type=str, required=True,
                       help="Path to experiment directory")
    parser.add_argument("--data_path", type=str, default="./data/processed",
                       help="Path to processed data")
    parser.add_argument("--visualize", action="store_true",
                       help="Create embedding visualizations")
    
    args = parser.parse_args()
    
    experiment_dir = Path(args.experiment_dir)
    data_path = Path(args.data_path)
    
    if not experiment_dir.exists():
        print(f"❌ Experiment directory not found: {experiment_dir}")
        return
    
    # Load training logs and find encoder weights
    encoder_weights_path = load_training_logs(experiment_dir)
    if not encoder_weights_path:
        print("❌ No encoder weights found!")
        return
    
    # Evaluate performance
    results = evaluate_encoder_performance(encoder_weights_path, data_path)
    
    # Create visualization if requested
    if args.visualize:
        viz_path = experiment_dir / "embedding_visualization.png"
        visualize_embeddings(encoder_weights_path, data_path, viz_path)
    
    # Print summary
    print_evaluation_summary(results)
    
    # Save results
    results_path = experiment_dir / "quick_evaluation_results.txt"
    with open(results_path, 'w') as f:
        f.write("WavShape Quick Evaluation Results\n")
        f.write("="*40 + "\n\n")
        f.write(f"Utility Accuracy: {results['utility_accuracy']:.4f}\n")
        f.write(f"Utility AUC: {results['utility_auc']:.4f}\n")
        f.write(f"Privacy Accuracy: {results['privacy_accuracy']:.4f}\n")
        f.write(f"Privacy AUC: {results['privacy_auc']:.4f}\n")
        f.write(f"Compression Ratio: {results['compression_ratio']:.2f}x\n")
    
    print(f"\n💾 Results saved to: {results_path}")

if __name__ == "__main__":
    main() 