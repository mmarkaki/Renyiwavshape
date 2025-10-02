# WavShape Training Curves Guide

## 🎯 Overview

This guide shows how to plot utility MI and privacy MI curves during training, just like in the WavShape paper. These plots visualize how the dual optimization is working and the trade-off between utility and privacy.

## 📊 What the Plots Show

### **Utility MI Curve (Blue)**
- **What it measures**: Mutual Information between encoded embeddings and utility labels (MNLI)
- **Goal**: Should increase or stay high (preserve task information)
- **Good values**: > 0.3

### **Privacy MI Curve (Red)**
- **What it measures**: Mutual Information between encoded embeddings and privacy labels (Genre)
- **Goal**: Should decrease or stay low (protect sensitive information)
- **Good values**: < 0.2

## 🚀 How to Generate Plots

### **Basic Usage**
```bash
# Generate both detailed and combined plots
python plot_training_curves.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS

# Generate only the combined plot (like in the paper)
python plot_training_curves.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --combined_only
```

### **Example with Your Experiment**
```bash
python plot_training_curves.py --experiment_dir exps/training/2025-07-29_16-47-33 --combined_only
```

## 📈 Understanding Your Results

Based on your latest experiment:

| Metric | Value | Status | Interpretation |
|--------|-------|--------|----------------|
| **Final Utility MI** | 0.9094 | ✅ Excellent | Very good utility preservation |
| **Final Privacy MI** | 0.3094 | ⚠️ Poor | Privacy protection needs improvement |
| **Total Training Steps** | 47,105 | ✅ Good | Sufficient training |

### **What This Means**
- **✅ Utility**: The encoder is preserving task-relevant information very well
- **⚠️ Privacy**: The encoder is not effectively protecting sensitive information
- **🔧 Action Needed**: Reduce beta parameter to emphasize privacy more

## 🎨 Generated Files

The script creates:
- `training_curves_combined.png` - Main plot (like in the paper)
- `training_curves_detailed.png` - Detailed plots with step-level data
- `training_curves_data.pkl` - Raw data for further analysis

## 📊 Plot Interpretation

### **Ideal Training Curves**
```
Utility MI:  ↗️  (increasing or stable high)
Privacy MI:  ↘️  (decreasing to low values)
```

### **Your Current Curves**
```
Utility MI:  ↗️  (good - preserving utility)
Privacy MI:  ↗️  (problem - not protecting privacy)
```

## 🔧 How to Improve

### **1. Adjust Beta Parameter**
```yaml
# In configs/simulation/utility_privacy.yaml
beta: 0.1  # Currently 0.3 - reduce to emphasize privacy
```

### **2. Increase Encoder Output Dimension**
```yaml
# In configs/encoder/main.yaml
encoder_model_params:
  out_dim: 128  # Currently 64 - increase for better balance
```

### **3. Monitor Training**
```bash
# Start TensorBoard to see real-time curves
tensorboard --logdir exps/training/2025-07-29_16-47-33 --port 6006
```

## 📋 Quick Commands

```bash
# List experiments
python list_experiments.py

# Plot training curves
python plot_training_curves.py --experiment_dir exps/training/LATEST_EXP --combined_only

# Quick evaluation
python quick_evaluate.py --experiment_dir exps/training/LATEST_EXP --visualize

# Comprehensive evaluation
python evaluate_results.py --experiment_dir exps/training/LATEST_EXP
```

## 🎯 Success Criteria

A well-trained WavShape model should show:
- **Utility MI > 0.3** (preserve task information)
- **Privacy MI < 0.2** (protect sensitive information)
- **Stable convergence** (curves should stabilize)

Your current model achieves the utility goal but needs privacy improvement! 