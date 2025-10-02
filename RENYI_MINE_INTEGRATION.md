# Rényi MINE Integration with WavShape

This document describes how to use the new Rényi Mutual Information Neural Estimation (MINE) estimators with WavShape for improved mutual information estimation.

## Overview

The integration adds support for three Rényi MINE variants:
- **R_MINE_VAR_v1**: Basic Rényi MINE with variance reduction
- **R_MINE_VAR_v2**: Rényi MINE with external network
- **R_MINE_VAR_v3**: Rényi MINE with custom architecture

These estimators provide more robust mutual information estimation compared to the standard MINE approach.

## Files Created

1. **`wavshape_renyi.py`**: Main WavShape implementation with Rényi MINE support
2. **`compare_renyi_mine.py`**: Comparison script for different Rényi MINE variants
3. **`test_renyi_integration.py`**: Test script to verify integration
4. **`configs/renyi_mine_config.yaml`**: Configuration file for Rényi MINE parameters

## Quick Start

### 1. Test the Integration

First, verify that everything works correctly:

```bash
python test_renyi_integration.py
```

### 2. Compare Different Rényi MINE Variants

Run a comparison of all three variants:

```bash
# Using synthetic data
python compare_renyi_mine.py --dataset synthetic --n_epochs 50

# Using real dataset (if available)
python compare_renyi_mine.py --dataset mnli --n_epochs 50 --data_loc data/processed
```

### 3. Train WavShape with Rényi MINE

Train WavShape using a specific Rényi MINE variant:

```bash
# Using R_MINE_VAR_v1
python wavshape_renyi.py --config-name renyi_mine_config --experiment_params.mine_type=r_mine_var_v1

# Using R_MINE_VAR_v2
python wavshape_renyi.py --config-name renyi_mine_config --experiment_params.mine_type=r_mine_var_v2

# Using R_MINE_VAR_v3
python wavshape_renyi.py --config-name renyi_mine_config --experiment_params.mine_type=r_mine_var_v3
```

## Configuration

### Rényi MINE Parameters

The following parameters can be configured in `configs/renyi_mine_config.yaml`:

```yaml
experiment_params:
  # MINE type selection
  mine_type: "r_mine_var_v1"  # Options: "r_mine_var_v1", "r_mine_var_v2", "r_mine_var_v3"
  
  # Rényi divergence parameters
  beta_values: [0.1, 0.5, 1.0]  # Beta values for Rényi divergence
  
  # Network architecture
  hidden_size: 64  # Hidden layer size for MINE network
  hidden_size_ext: 32  # Hidden layer size for external network (v2, v3)
  var_flag: true  # Whether to use variance reduction
```

### Dataset Configuration

Supported datasets:
- `mnli`: Multi-Genre Natural Language Inference
- `sst2`: Stanford Sentiment Treebank v2
- `corona`: Corona dataset
- `expresso`: Expresso dataset
- `prosody`: Prosody dataset
- `timbre_opposite`: Timbre opposite dataset

## Usage Examples

### Example 1: Basic Training with R_MINE_VAR_v1

```python
from wavshape_renyi import RenyiDualOptimizationEncoder
from src import models_to_train
from src.utils.config import MineParams, EncoderParams

# Create encoder
encoder = models_to_train.DenseEncoder(
    in_dim=384,
    hidden_dims=[256, 128, 64],
    out_dim=32,
    dropout_rate=0.1
)

# Create dual optimization with Rényi MINE
dual_opt = RenyiDualOptimizationEncoder(
    encoder_model=encoder,
    data_loader=data_loader,
    device=device,
    experiment_dir_path=Path("exps/renyi_test"),
    mine_params=mine_params,
    encoder_params=encoder_params,
    beta=0.5,
    mine_type="r_mine_var_v1",
    beta_values=[0.1, 0.5, 1.0],
    hidden_size=64,
    hidden_size_ext=32,
    var_flag=True
)

# Train the encoder
dual_opt.train_encoder(
    num_batches_final_MI=10,
    include_privacy=True,
    include_utility=True
)
```

### Example 2: Comparing Different Variants

```python
from compare_renyi_mine import RenyiMINEComparison

# Create comparison instance
comparison = RenyiMINEComparison()

# Load data
x_samples, y_samples = comparison.load_real_data("mnli", "data/processed")

# Compare all variants
results = comparison.compare_all(
    x_samples, y_samples,
    n_epochs=50,
    hidden_size=64,
    beta_values=[0.1, 0.5, 1.0]
)

# Print results
comparison.print_summary()

# Plot comparison
comparison.plot_comparison("renyi_comparison.png")
```

### Example 3: Custom Beta Values

```python
# Test different beta values for Rényi divergence
beta_configs = [
    [0.1, 0.5, 1.0],      # Standard configuration
    [0.2, 0.8, 1.5],      # Higher beta values
    [0.05, 0.3, 0.7],     # Lower beta values
]

for i, beta_vals in enumerate(beta_configs):
    print(f"Testing beta values: {beta_vals}")
    
    # Create model with custom beta values
    model = R_MINE_VAR_v1(
        x_dim=128, y_dim=1, hidden_size=64,
        hidden_size_ext=32, beta_values=beta_vals, var_flag=True
    )
    
    # Train and evaluate...
```

## Key Differences Between Variants

### R_MINE_VAR_v1
- **Architecture**: Basic multi-layer network with Tanh activations
- **Use case**: General-purpose Rényi MINE estimation
- **Advantages**: Simple, fast, good baseline performance

### R_MINE_VAR_v2
- **Architecture**: Main network + external network for refinement
- **Use case**: When you need more sophisticated MI estimation
- **Advantages**: Better handling of complex distributions

### R_MINE_VAR_v3
- **Architecture**: Custom architecture with separate layers
- **Use case**: When you need maximum flexibility
- **Advantages**: Most configurable, can be fine-tuned for specific tasks

## Performance Considerations

### Memory Usage
- **R_MINE_VAR_v1**: Lowest memory usage
- **R_MINE_VAR_v2**: Medium memory usage (due to external network)
- **R_MINE_VAR_v3**: Highest memory usage (most complex architecture)

### Training Time
- **R_MINE_VAR_v1**: Fastest training
- **R_MINE_VAR_v2**: Medium training time
- **R_MINE_VAR_v3**: Slowest training (most parameters)

### Convergence
- **R_MINE_VAR_v1**: Good convergence, stable
- **R_MINE_VAR_v2**: Better convergence for complex data
- **R_MINE_VAR_v3**: Best convergence but may be unstable

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `hidden_size` or `hidden_size_ext`
   - Reduce batch size
   - Use CPU instead of GPU

2. **Poor Convergence**
   - Try different `beta_values`
   - Adjust learning rate
   - Increase number of training epochs

3. **Import Errors**
   - Ensure all dependencies are installed
   - Check Python path includes current directory
   - Verify file permissions

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Results Interpretation

### MI Estimates
- **Higher MI**: More information shared between variables
- **Lower MI**: Less information shared (better for privacy)
- **Convergence**: MI should stabilize over training epochs

### Comparison Metrics
- **Final MI**: Final mutual information estimate
- **Training Time**: Time to complete training
- **Convergence Stability**: Standard deviation of final epochs

## Next Steps

1. **Experiment with different beta values** to find optimal settings for your data
2. **Compare with standard MINE** to see improvements
3. **Tune hyperparameters** (learning rate, hidden sizes, etc.)
4. **Evaluate on your specific datasets** to measure real-world performance

## References

- Rényi Mutual Information Neural Estimation
- WavShape: Information-Theoretic Speech Representation Learning
- MINE: Mutual Information Neural Estimation
