# WavShape Evaluation Guide

## 🎯 Overview

This guide explains how to evaluate the results of your WavShape training experiments. The evaluation focuses on three key aspects:

1. **Utility Performance** - How well the encoded representations preserve task-relevant information
2. **Privacy Performance** - How well the encoded representations protect sensitive information
3. **Compression Performance** - How much the representations are compressed while maintaining quality

## 📊 Evaluation Metrics

### Primary Metrics

| Metric | Description | Good Value | Interpretation |
|--------|-------------|------------|----------------|
| **Utility Accuracy** | Classification accuracy on main task | > 0.7 | Higher is better |
| **Utility AUC** | Area under ROC curve for main task | > 0.8 | Higher is better |
| **Privacy Accuracy** | Classification accuracy on sensitive task | < 0.6 | Lower is better |
| **Privacy AUC** | Area under ROC curve for sensitive task | < 0.6 | Lower is better |
| **Compression Ratio** | Original dimension / compressed dimension | > 2.0 | Higher is better |
| **Mutual Information (Utility)** | MI between embeddings and utility labels | > 0.3 | Higher is better |
| **Mutual Information (Privacy)** | MI between embeddings and privacy labels | < 0.2 | Lower is better |

### Secondary Metrics

- **Training/Validation Loss** - Monitor for overfitting
- **MINE Loss Convergence** - Mutual information estimation quality
- **Gradient Norms** - Training stability

## 🚀 Quick Evaluation

### Option 1: Quick Evaluation Script (Recommended)

After training, run the quick evaluation script:

```bash
# Basic evaluation
python quick_evaluate.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS

# With visualization
python quick_evaluate.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --visualize

# Custom data path
python quick_evaluate.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --data_path ./data/processed
```

**Output:**
- Console summary with key metrics
- `quick_evaluation_results.txt` file
- `embedding_visualization.png` (if --visualize flag used)

### Option 2: Comprehensive Evaluation

For detailed analysis using the full test suite:

```bash
python evaluate_results.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --device_idx 0
```

**Output:**
- Detailed evaluation results
- Multiple test types (TEXSHAPE, ORIGINAL, RANDOM, etc.)
- Saved results in `evaluation/` directory

## 📈 Understanding Results

### Utility Performance

**What it measures:** How well the encoded representations preserve information needed for the main task (e.g., MNLI classification).

**Good results:**
- Accuracy > 0.7
- AUC > 0.8
- Mutual Information > 0.3

**Interpretation:**
- ✅ **Excellent (>0.8)**: Encoder preserves most task-relevant information
- ✅ **Good (0.7-0.8)**: Encoder maintains good utility
- ⚠️ **Moderate (0.5-0.7)**: Some utility loss, may need tuning
- ❌ **Poor (<0.5)**: Significant utility loss, check configuration

### Privacy Performance

**What it measures:** How well the encoded representations protect sensitive information (e.g., genre labels).

**Good results:**
- Accuracy < 0.6
- AUC < 0.6
- Mutual Information < 0.2

**Interpretation:**
- ✅ **Excellent (<0.5)**: Strong privacy protection
- ✅ **Good (0.5-0.6)**: Adequate privacy protection
- ⚠️ **Moderate (0.6-0.7)**: Some privacy leakage
- ❌ **Poor (>0.7)**: Significant privacy leakage

### Compression Performance

**What it measures:** How much the representations are compressed while maintaining quality.

**Good results:**
- Compression ratio > 2.0x
- No significant utility loss

**Interpretation:**
- ✅ **High (>5x)**: Excellent compression
- ✅ **Good (2-5x)**: Good compression
- ⚠️ **Moderate (1.5-2x)**: Limited compression
- ❌ **Poor (<1.5x)**: Minimal compression

## 🎨 Visualizations

### t-SNE Embedding Visualization

The quick evaluation script can generate t-SNE visualizations showing:

1. **Utility Labels**: How well embeddings cluster by main task labels
2. **Privacy Labels**: How well embeddings are mixed for sensitive labels

**Interpretation:**
- **Utility plot**: Clear clusters = good utility preservation
- **Privacy plot**: Mixed clusters = good privacy protection

### Training Curves

Check TensorBoard logs for:
- MINE loss convergence
- Utility/privacy MI estimates
- Training stability

```bash
tensorboard --logdir exps/training/YYYY-MM-DD_HH-MM-SS
```

## 🔧 Troubleshooting

### Common Issues

#### 1. Poor Utility Performance
**Symptoms:** Low accuracy on main task
**Solutions:**
- Increase `beta` value (reduces privacy emphasis)
- Decrease encoder output dimension
- Increase encoder capacity (more hidden layers)
- Check data quality and preprocessing

#### 2. Poor Privacy Performance
**Symptoms:** High accuracy on sensitive task
**Solutions:**
- Decrease `beta` value (increases privacy emphasis)
- Increase encoder output dimension
- Add noise to embeddings
- Use stronger privacy regularization

#### 3. Training Instability
**Symptoms:** Oscillating losses, NaN values
**Solutions:**
- Reduce learning rate
- Increase gradient clipping
- Check data normalization
- Reduce batch size

#### 4. Overfitting
**Symptoms:** High training accuracy, low validation accuracy
**Solutions:**
- Add dropout to encoder
- Reduce encoder capacity
- Increase regularization
- Use early stopping

### Configuration Tuning

#### Beta Parameter (β)
- **Low β (0.1-0.3)**: Emphasizes utility over privacy
- **Medium β (0.3-0.7)**: Balanced utility-privacy trade-off
- **High β (0.7-1.0)**: Emphasizes privacy over utility

#### Encoder Architecture
- **Smaller output dimension**: Better privacy, worse utility
- **Larger output dimension**: Better utility, worse privacy
- **More hidden layers**: Better capacity, risk of overfitting

## 📋 Evaluation Checklist

Before running evaluation:

- [ ] Training completed successfully
- [ ] Encoder weights saved in `encoder_weights/` directory
- [ ] Data preprocessing completed
- [ ] GPU memory available for evaluation

After evaluation:

- [ ] Check utility metrics (accuracy, AUC)
- [ ] Check privacy metrics (accuracy, AUC)
- [ ] Calculate compression ratio
- [ ] Generate visualizations
- [ ] Save results for comparison
- [ ] Document configuration and results

## 📊 Result Comparison

### Baseline Comparisons

Compare your results against:

1. **Original embeddings**: No encoding applied
2. **Random encoder**: Untrained encoder
3. **Previous experiments**: Different configurations

### Expected Performance Ranges

For MNLI dataset with 768→64 compression:

| Metric | Excellent | Good | Acceptable | Poor |
|--------|-----------|------|------------|------|
| Utility Accuracy | >0.8 | 0.7-0.8 | 0.6-0.7 | <0.6 |
| Privacy Accuracy | <0.4 | 0.4-0.6 | 0.6-0.7 | >0.7 |
| Compression Ratio | >5x | 3-5x | 2-3x | <2x |

## 🎯 Next Steps

After evaluation:

1. **If results are good**: Document configuration and results
2. **If results need improvement**: 
   - Adjust hyperparameters
   - Try different architectures
   - Experiment with different β values
3. **For research**: Compare with baseline methods
4. **For deployment**: Test on real-world data

## 📚 Additional Resources

- [WavShape Paper](link-to-paper)
- [MINE Implementation Details](link-to-mine)
- [TensorBoard Documentation](https://www.tensorboard.dev/)
- [t-SNE Visualization Guide](link-to-tsne)

---

**Need help?** Check the troubleshooting section or create an issue in the repository. 