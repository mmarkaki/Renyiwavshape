# WavShape Comparison Setup Summary

## 🎯 **Overview**

I've successfully created a clean comparison setup between the original WavShape implementation using MINE and a modified version using Rényi MINE v3 on the SST-2 dataset.

## 📁 **Directory Structure**

```
wavshape_comparison/
├── original/                           # Original WavShape with MINE
│   ├── src/                           # Source code (copied from main)
│   ├── configs/                       # Configuration files
│   └── train.py                       # Original training script
├── renyi_mine_v3/                     # WavShape with Rényi MINE v3
│   ├── src/                           # Source code (modified)
│   │   └── dual_optimization_encoder_renyi.py  # Rényi MINE version
│   ├── configs/                       # Configuration files
│   ├── train_renyi.py                 # Rényi MINE training script
│   └── mi_estimators_new.py           # Rényi MINE estimators
├── results/                           # Comparison results (auto-created)
├── compare_wavshape_mine_vs_renyi.py  # Main comparison script
├── run_comparison.py                  # Simple runner script
├── test_setup.py                      # Setup verification script
└── README.md                          # Documentation
```

## 🔧 **Key Modifications**

### **1. Rényi MINE v3 Integration**
- **File**: `renyi_mine_v3/src/dual_optimization_encoder_renyi.py`
- **Changes**: 
  - Replaced `MutualInformationEstimator` with `R_MINE_VAR_v3`
  - Removed PyTorch Lightning dependency for MINE training
  - Implemented direct training loop for Rényi MINE
  - Added proper tensor dimension handling

### **2. Training Script**
- **File**: `renyi_mine_v3/train_renyi.py`
- **Changes**:
  - Uses `DualOptimizationEncoderRenyi` instead of `DualOptimizationEncoder`
  - Same configuration and parameters as original
  - Maintains compatibility with Hydra configuration system

### **3. Comparison Framework**
- **File**: `compare_wavshape_mine_vs_renyi.py`
- **Features**:
  - Automated training of both versions
  - Metrics extraction from training logs
  - Visualization generation (4 plots)
  - Performance comparison and reporting
  - JSON summary report

## 📊 **Dataset Configuration**

### **SST-2 (Stanford Sentiment Treebank)**
- **Source**: [Hugging Face Datasets](https://huggingface.co/datasets/stanfordnlp/sst2)
- **Task**: Binary sentiment classification
- **Features**: Text embeddings from `all-MiniLM-L12-v2` sentence transformer
- **Labels**:
  - **Utility**: Sentiment labels (0: negative, 1: positive)
  - **Privacy**: Sentence length labels (0: short ≤8 tokens, 1: long >8 tokens)

### **Configuration Parameters**
- **Encoder epochs**: 5 (reduced for comparison)
- **MINE epochs**: 10 for both utility and privacy
- **Batch size**: Full dataset (MINE batch size = -1)
- **Learning rate**: 1e-3 for encoder, 1e-3 for MINE
- **Beta**: 1.0 (privacy-utility trade-off parameter)

## 🚀 **Usage**

### **Quick Start**
```bash
cd wavshape_comparison
python run_comparison.py
```

### **Manual Execution**
```bash
# Test setup
python test_setup.py

# Run original WavShape
cd original
python train.py dataset=sst2 experiment_name=original_mine_sst2

# Run Rényi MINE v3 WavShape
cd ../renyi_mine_v3
python train_renyi.py dataset=sst2 experiment_name=renyi_mine_v3_sst2

# Run comparison
cd ..
python compare_wavshape_mine_vs_renyi.py
```

## 📈 **Expected Results**

### **Generated Outputs**
1. **Training Logs**: Console output from both training runs
2. **Comparison Plots**: 
   - Utility MI evolution over epochs
   - Privacy MI evolution over epochs
   - Training loss curves
   - Training time comparison
3. **Summary Report**: JSON file with detailed metrics and performance comparison

### **Key Metrics**
- **Utility MI**: I(T(x); L(x)) - Mutual information between transformed embeddings and sentiment labels
- **Privacy MI**: I(T(x); S(x)) - Mutual information between transformed embeddings and sentence length labels
- **Training Loss**: -Utility_MI + β × Privacy_MI
- **Training Time**: Total time for complete training

## 🔍 **Technical Differences**

### **Original WavShape (MINE)**
- Uses `MutualInformationEstimator` with `Mine` class
- Implements KL divergence-based MI estimation
- Uses PyTorch Lightning for MINE training
- Standard MINE loss function
- May show instability with large MI values

### **Rényi MINE v3 WavShape**
- Uses `R_MINE_VAR_v3` from `mi_estimators_new.py`
- Implements Rényi divergence-based MI estimation
- Direct training loop without PyTorch Lightning
- Rényi divergence with multiple beta values [0.5, 1.0, 2.0]
- More stable training with reasonable MI values

## ✅ **Setup Verification**

The setup has been tested and verified:
- ✓ All required dependencies available
- ✓ Directory structure correct
- ✓ Configuration files accessible
- ✓ Rényi MINE v3 import successful
- ✓ PyTorch 2.0.0+cu117 with CUDA support
- ✓ Datasets, Hydra, PyTorch Lightning available

## 🎯 **Comparison Goals**

1. **Performance Comparison**: Training time, convergence speed, final metrics
2. **Stability Analysis**: Training stability, MI value ranges, loss curves
3. **Quality Assessment**: Utility preservation vs privacy protection effectiveness
4. **Method Evaluation**: KL divergence vs Rényi divergence for MI estimation

## 📝 **Next Steps**

1. **Run Comparison**: Execute `python run_comparison.py` to start the comparison
2. **Analyze Results**: Review generated plots and JSON report
3. **Interpret Findings**: Compare MINE vs Rényi MINE v3 performance
4. **Document Insights**: Record key findings and recommendations

## 🔧 **Troubleshooting**

- **CUDA Issues**: Ensure GPU is available and properly configured
- **Memory Issues**: Reduce batch size if needed
- **Timeout Issues**: Increase timeout in comparison script
- **Import Errors**: Ensure all dependencies are installed

The comparison setup is now ready for execution! 🚀✨
