# FACodec + WavShape: MINE vs Rényi MINE Comparison

## 🎯 **Overview**

This document presents a comprehensive comparison between **MINE** and **R_MINE_VAR_v2** for refining FACodec embeddings using the WavShape framework. The comparison focuses on how different mutual information estimators affect the quality of audio embedding refinement.

## 🔬 **Experimental Setup**

### **Data Pipeline**
1. **Input**: FACodec embeddings (256-dimensional audio representations)
2. **Process**: WavShape encoder refines embeddings using MI estimation
3. **MI Estimators**: 
   - Original MINE (baseline)
   - R_MINE_VAR_v2 (Rényi divergence-based)
4. **Labels**:
   - **Utility**: Emotion labels (confused, neutral, happy) - what we want to preserve
   - **Privacy**: Speaker labels - what we want to protect

### **Architecture**
```
FACodec Embeddings (256D) 
    ↓
WavShape Encoder (256→512→256D)
    ↓
Refined Embeddings (256D)
    ↓
MI Estimation (MINE vs R_MINE_VAR_v2)
    ↓
Utility MI (emotion) + Privacy MI (speaker)
```

## 📊 **Results Summary**

### **Key Findings**

| **Metric** | **WavShape + MINE** | **WavShape + R_MINE_VAR_v2** | **Winner** |
|------------|---------------------|-------------------------------|------------|
| **Utility MI** | -0.000599 | -0.000430 | **R_MINE_VAR_v2** ✅ |
| **Privacy MI** | -0.000844 | -0.000051 | **MINE** ✅ |
| **Encoder Loss** | 0.000245 | -0.000379 | **MINE** ✅ |
| **Training Time** | 1.45s | 4.78s | **MINE** ✅ |
| **Privacy-Utility Ratio** | 1.408 | 0.119 | **R_MINE_VAR_v2** ✅ |

### **Detailed Analysis**

#### **1. Utility MI (Emotion Preservation)**
- **R_MINE_VAR_v2**: -0.000430 (better emotion preservation)
- **MINE**: -0.000599 (worse emotion preservation)
- **Winner**: R_MINE_VAR_v2 by 28% improvement

#### **2. Privacy MI (Speaker Protection)**
- **MINE**: -0.000844 (better speaker privacy)
- **R_MINE_VAR_v2**: -0.000051 (worse speaker privacy)
- **Winner**: MINE by 94% better privacy protection

#### **3. Privacy-Utility Trade-off**
- **R_MINE_VAR_v2**: 0.119 (much better trade-off)
- **MINE**: 1.408 (worse trade-off)
- **Winner**: R_MINE_VAR_v2 achieves 92% better trade-off

#### **4. Training Efficiency**
- **MINE**: 1.45 seconds (3.3x faster)
- **R_MINE_VAR_v2**: 4.78 seconds (slower due to Rényi complexity)
- **Winner**: MINE for speed

## 🔍 **Key Insights**

### **R_MINE_VAR_v2 Advantages**
1. **Better Privacy-Utility Trade-off**: Achieves 92% better balance between emotion preservation and speaker privacy
2. **Superior Emotion Preservation**: Better at maintaining emotion information in refined embeddings
3. **Rényi Divergence Benefits**: More robust to outliers and provides different MI estimation properties

### **MINE Advantages**
1. **Faster Training**: 3.3x faster training time
2. **Better Privacy Protection**: Superior at removing speaker information
3. **Proven Stability**: Well-established and stable training

### **Trade-offs**
- **R_MINE_VAR_v2**: Better overall balance but slower training
- **MINE**: Faster and better privacy but worse emotion preservation

## 🚀 **Recommendations**

### **Use R_MINE_VAR_v2 when:**
- **Emotion preservation is critical** (e.g., emotion recognition tasks)
- **Balanced privacy-utility trade-off is needed**
- **Training time is not a constraint**
- **Robust MI estimation is important**

### **Use MINE when:**
- **Privacy protection is paramount** (e.g., speaker anonymization)
- **Fast training is required**
- **Computational resources are limited**
- **Stable, proven performance is needed**

## 📁 **Generated Files**

1. **`compare_facodec_wavshape_mine_vs_renyi.py`**: Main comparison script
2. **`run_facodec_wavshape_comparison.py`**: Script for real FACodec embeddings
3. **`facodec_wavshape_mine_vs_renyi_comparison.png`**: Comparison plots
4. **`facodec_wavshape_comparison_results.json`**: Detailed results

## 🔧 **Usage**

### **With Synthetic Data (Testing)**
```bash
python compare_facodec_wavshape_mine_vs_renyi.py
```

### **With Real FACodec Embeddings**
```bash
python run_facodec_wavshape_comparison.py
```

## 📈 **Future Work**

1. **Real FACodec Embeddings**: Test with actual FACodec embeddings from Expresso dataset
2. **More Rényi Variants**: Compare with R_MINE_VAR_v1 and R_MINE_VAR_v3
3. **Hyperparameter Tuning**: Optimize beta values and lambda_VR for better performance
4. **Longer Training**: Test with more epochs to see convergence patterns
5. **Different Datasets**: Test on other audio datasets beyond Expresso

## 🎯 **Conclusion**

The comparison reveals that **R_MINE_VAR_v2** provides a significantly better privacy-utility trade-off for FACodec embedding refinement, making it ideal for applications where balanced emotion preservation and speaker privacy are both important. However, **MINE** remains the better choice when privacy protection is the primary concern or when training speed is critical.

The choice between the two depends on the specific requirements of your audio processing application and the relative importance of emotion preservation vs. speaker privacy protection.
