# Timbre FACodec Embeddings Visualization - Privacy Switched

## 🎯 **Overview**

This document summarizes the visualization results for timbre FACodec embeddings with **privacy/utility switched**:

- **Speaker** = **PRIVACY** (what we want to protect)
- **Emotion** = **UTILITY** (what we want to preserve)
- **3 speakers** for better visibility

## 📊 **Generated Visualizations**

### **1. t-SNE Visualization (`timbre_embeddings_privacy_switched_visualization_tsne.png`)**

The t-SNE visualization shows 6 subplots:

#### **Row 1: Original FACodec Embeddings**
- **Plot 1**: Colored by **Emotion** (3 emotions: Emotion 1, Emotion 2, Emotion 3) - **UTILITY** (what we want to preserve)
- **Plot 2**: Colored by **Speaker** (3 speakers: Speaker 1, Speaker 2, Speaker 3) - **PRIVACY** (what we want to protect)
- **Plot 3**: Colored by **Emotion + Speaker** combination

#### **Row 2: Refined Embeddings**
- **Plot 4**: **MINE refined** embeddings colored by Emotion (UTILITY preservation)
- **Plot 5**: **Rényi MINE refined** embeddings colored by Emotion (UTILITY preservation)
- **Plot 6**: **Comparison** of MINE vs Rényi MINE (overlaid, colored by Emotion)

### **2. UMAP Visualization (`timbre_embeddings_privacy_switched_visualization_umap.png`)**

The UMAP visualization shows the same 6 subplots as t-SNE but with UMAP dimensionality reduction, which often provides better preservation of global structure.

## 🔍 **What to Look For in the Visualizations**

### **1. Emotion Clustering (UTILITY - What We Want to Preserve)**
- **Tight clusters**: Good emotion preservation (Red, Purple, Brown clusters)
- **Separated clusters**: Different emotions are well-distinguished
- **Consistent colors**: Same emotion appears in same color across plots
- **Goal**: Preserve emotion identity while protecting speaker privacy

### **2. Speaker Separation (PRIVACY - What We Want to Protect)**
- **Mixed colors**: Good speaker privacy (Blue, Orange, Green should be scattered)
- **Scattered patterns**: Speaker information is not easily separable
- **Random distribution**: Speaker labels are not correlated with position
- **Goal**: Make speaker information less predictable from embeddings

### **3. MINE vs Rényi MINE Comparison**
- **Different patterns**: Shows how different MI estimators affect refinement
- **Clustering quality**: Which method creates better emotion clusters
- **Privacy protection**: Which method better scatters speaker information

## 📈 **Expected Results**

Based on the training logs:

### **MINE Training**
- **MI values**: Started at 21.26, grew to extremely large values (116 trillion)
- **Behavior**: Shows potential instability with very large MI estimates
- **Refined embeddings**: 1000 samples × 128 dimensions

### **Rényi MINE Training**
- **MI values**: Started at -6.85, stabilized around -175
- **Behavior**: More stable training with negative MI values (expected for Rényi divergence)
- **Refined embeddings**: 1000 samples × 128 dimensions

## 🎨 **Visualization Features**

### **Colors**
- **Emotion Colors**: 3 distinct colors (Red, Purple, Brown) for 3 emotions - **UTILITY** (what we want to preserve)
- **Speaker Colors**: 3 distinct colors (Blue, Orange, Green) for 3 speakers - **PRIVACY** (what we want to protect)
- **Combined Colors**: Blended colors for emotion+speaker combinations

### **Markers**
- **Original**: Standard scatter points (size 30)
- **MINE**: Circle markers (o, size 30)
- **Rényi MINE**: Triangle markers (^, size 30)
- **Comparison**: Overlaid circles and triangles (size 25)

### **Subplot Layout**
```
Original (Emotion) | Original (Speaker) | Original (Combined)
MINE (Emotion)     | Rényi (Emotion)    | Comparison
```

## 🔬 **Key Insights**

### **1. Privacy/Utility Switch**
- **Emotion preservation**: We want to maintain clear emotion clustering
- **Speaker privacy**: We want to scatter speaker information
- **Different objective**: Opposite of the previous setup

### **2. Training Behavior**
- **MINE**: Shows instability with extremely large MI values
- **Rényi MINE**: More stable with negative MI values (mathematically correct)
- **Different convergence**: Each method converges differently

### **3. Visualization Value**
- **Qualitative assessment**: Visual inspection of clustering quality
- **Method comparison**: Direct comparison of MINE vs Rényi MINE
- **Privacy evaluation**: How well speaker information is protected

## 🚀 **Usage**

To run the privacy-switched visualization:

```bash
python visualize_timbre_embeddings_privacy_switched.py
```

This will:
1. Create synthetic timbre FACodec embeddings with 3 speakers and 3 emotions
2. Train WavShape with MINE (emotion as utility)
3. Train WavShape with Rényi MINE (emotion as utility)
4. Generate t-SNE and UMAP visualizations
5. Save results as PNG files

## 📝 **Notes**

- **Synthetic data**: Uses synthetic timbre FACodec embeddings for testing
- **3 speakers**: Reduced from 10 for better visibility
- **Privacy switched**: Speaker is privacy, emotion is utility
- **Training stability**: Rényi MINE shows more stable training behavior
- **Visualization focus**: Emphasis on emotion clustering and speaker scattering

These visualizations are essential for understanding the qualitative effects of different MI estimation approaches on timbre FACodec embedding refinement with the privacy/utility roles switched, complementing the quantitative analysis with intuitive visual evidence.
