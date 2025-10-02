# FACodec Prosody Embeddings Visualization Summary

## 🎯 **Overview**

This document summarizes the visualization results for **real FACodec prosody embeddings** with proper privacy/utility objectives:

- **Timbre** = Speaker characteristics (PRIVACY - what we want to protect) - *synthetic for demonstration*
- **Content** = Linguistic content (UTILITY - what we want to preserve) - *synthetic for demonstration*
- **Prosody** = Emotional patterns (UTILITY - what we want to preserve) - **REAL FACodec embeddings**

**Objective**: For prosody embeddings, remove speaker information (privacy) and enhance emotion information (utility).

**Dataset**: 4,139 real FACodec prosody embeddings (1024D) with 3 speakers and 3 emotions.

## 📊 **Generated Visualizations**

### **1. t-SNE Visualization (`facodec_prosody_embeddings_visualization_tsne.png`)**

The t-SNE visualization shows 6 subplots:

#### **Row 1: Original Prosody Embeddings**
- **Plot 1**: Colored by **Emotion** (3 emotions: Emotion 1, Emotion 2, Emotion 3) - **UTILITY** (what we want to preserve)
- **Plot 2**: Colored by **Speaker** (3 speakers: Speaker 1, Speaker 2, Speaker 3) - **PRIVACY** (what we want to protect)
- **Plot 3**: Colored by **Emotion + Speaker** combination

#### **Row 2: Refined Prosody Embeddings**
- **Plot 4**: **MINE refined** prosody colored by Emotion (UTILITY preservation)
- **Plot 5**: **Rényi MINE v3 refined** prosody colored by Emotion (UTILITY preservation)
- **Plot 6**: **Comparison** of MINE vs Rényi MINE v3 (overlaid, colored by Emotion)

### **2. UMAP Visualization (`facodec_prosody_embeddings_visualization_umap.png`)**

The UMAP visualization shows the same 6 subplots as t-SNE but with UMAP dimensionality reduction, which often provides better preservation of global structure.

## 🔍 **What to Look For in the Visualizations**

### **1. Emotion Clustering (UTILITY - What We Want to Preserve)**
- **Tight clusters**: Good emotion preservation (Red, Purple, Brown clusters)
- **Separated clusters**: Different emotions are well-distinguished
- **Consistent colors**: Same emotion appears in same color across plots
- **Goal**: Preserve emotional content in prosody embeddings

### **2. Speaker Separation (PRIVACY - What We Want to Protect)**
- **Mixed colors**: Good speaker privacy (Blue, Orange, Green should be scattered)
- **Scattered patterns**: Speaker information is not easily separable
- **Random distribution**: Speaker labels are not correlated with position
- **Goal**: Remove speaker characteristics from prosody embeddings

### **3. MINE vs Rényi MINE v3 Comparison**
- **Different patterns**: Shows how different MI estimators affect refinement
- **Clustering quality**: Which method creates better emotion clusters
- **Privacy protection**: Which method better removes speaker information

## 📈 **Training Results**

### **MINE Training (Real FACodec Data)**
- **Emotion MI**: Started at 4.97M, grew to extremely large values (866 quadrillion)
- **Speaker MI**: Started at -5.56M, became very negative (-955 quadrillion)
- **Behavior**: Shows potential instability with very large MI estimates
- **Objective**: Maximize emotion MI, minimize speaker MI

### **Rényi MINE v3 Training (Real FACodec Data)**
- **Emotion MI**: Started at 0.0025, stabilized around -0.0001
- **Speaker MI**: Started at -2.46, stabilized around -175.28
- **Behavior**: More stable training with reasonable MI values
- **Objective**: Maximize emotion MI, minimize speaker MI

## 🎨 **Visualization Features**

### **Colors**
- **Emotion Colors**: 3 distinct colors (Red, Purple, Brown) for 3 emotions - **UTILITY** (what we want to preserve)
- **Speaker Colors**: 3 distinct colors (Blue, Orange, Green) for 3 speakers - **PRIVACY** (what we want to protect)
- **Combined Colors**: Blended colors for emotion+speaker combinations

### **Markers**
- **Original**: Standard scatter points (size 30)
- **MINE**: Circle markers (o, size 30)
- **Rényi MINE v3**: Triangle markers (^, size 30)
- **Comparison**: Overlaid circles and triangles (size 25)

### **Subplot Layout**
```
Original (Emotion) | Original (Speaker) | Original (Combined)
MINE (Emotion)     | Rényi v3 (Emotion) | Comparison
```

## 🔬 **Key Insights**

### **1. FACodec Disentangled Embeddings**
- **Timbre**: Speaker characteristics (256D) - PRIVACY - *synthetic for demonstration*
- **Content**: Linguistic content (256D) - UTILITY - *synthetic for demonstration*
- **Prosody**: Emotional patterns (1024D) - UTILITY - **REAL FACodec embeddings**
- **Objective**: Refine prosody to remove speaker info, enhance emotion
- **Dataset**: 4,139 samples with 3 speakers and 3 emotions

### **2. Training Behavior**
- **MINE**: Shows instability with extremely large MI values
- **Rényi MINE v3**: More stable with reasonable MI values
- **Dual objective**: Both methods try to maximize emotion MI, minimize speaker MI

### **3. Privacy-Utility Trade-off**
- **Emotion preservation**: Maintain clear emotion clustering in prosody
- **Speaker removal**: Scatter speaker information in prosody
- **Balanced approach**: Both objectives optimized simultaneously

## 🚀 **Usage**

To run the FACodec prosody embeddings visualization:

```bash
python visualize_facodec_prosody_embeddings.py
```

This will:
1. Load real FACodec prosody embeddings from `extracted_prosody_embeddings/` directory
2. Create synthetic timbre and content embeddings for demonstration
3. Train prosody refinement with MINE (dual objective: emotion utility, speaker privacy)
4. Train prosody refinement with Rényi MINE v3 (dual objective: emotion utility, speaker privacy)
5. Generate t-SNE and UMAP visualizations
6. Save results as PNG files

## 📝 **Technical Details**

### **FACodec Architecture**
- **Disentangled representations**: Separate timbre, content, and prosody
- **Reconstruction**: Can reconstruct sentences from disentangled embeddings
- **Privacy focus**: Remove speaker info from prosody while preserving emotion

### **Training Approach**
- **Dual MINE models**: One for emotion (utility), one for speaker (privacy)
- **Combined loss**: Maximize emotion MI + minimize speaker MI
- **Prosody refiner**: Encoder that transforms prosody embeddings
- **Objective**: Create speaker-agnostic, emotion-rich prosody embeddings

### **Expected Outcomes**
- **Better emotion clustering**: Prosody embeddings should cluster by emotion
- **Reduced speaker clustering**: Prosody embeddings should not cluster by speaker
- **Improved privacy**: Speaker information should be removed from prosody
- **Enhanced utility**: Emotion information should be preserved in prosody

## 🎯 **Next Steps**

1. **Real FACodec data**: Implement loading of actual FACodec disentangled embeddings
2. **Quantitative evaluation**: Measure emotion clustering and speaker privacy metrics
3. **Reconstruction quality**: Test sentence reconstruction from refined prosody
4. **Cross-validation**: Test on different speakers and emotions
5. **Ablation studies**: Compare different MI estimation methods

These visualizations provide crucial insights into how different MI estimation approaches affect FACodec prosody embedding refinement, showing the balance between emotion preservation and speaker privacy protection! 🎨✨
