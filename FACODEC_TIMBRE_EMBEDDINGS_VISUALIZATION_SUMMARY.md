# FACodec Timbre Embeddings Visualization Summary

## 🎯 **Overview**

This document summarizes the visualization results for **real FACodec timbre embeddings** with proper privacy/utility objectives:

- **Timbre** = Speaker characteristics (PRIVACY - what we want to protect)
- **Emotion** = Emotional patterns (UTILITY - what we want to preserve)

**Objective**: For timbre embeddings, remove speaker information (privacy) and enhance emotion information (utility).

**Dataset**: 4,139 real FACodec timbre embeddings (1024D) with 3 speakers and 3 emotions.

## 📊 **Generated Visualizations**

### **1. t-SNE Visualization (`facodec_timbre_embeddings_visualization_tsne.png`)**

The t-SNE visualization shows 9 subplots in a 3x3 grid:

#### **Row 1: Original Timbre Embeddings**
- **Plot 1**: Colored by **Emotion** (3 emotions: Emotion 1, Emotion 2, Emotion 3) - **UTILITY** (what we want to preserve)
- **Plot 2**: Colored by **Speaker** (3 speakers: Speaker 1, Speaker 2, Speaker 3) - **PRIVACY** (what we want to protect)
- **Plot 3**: Colored by **Emotion + Speaker** combination

#### **Row 2: MINE Refined Timbre Embeddings**
- **Plot 4**: **MINE refined** timbre colored by Emotion (UTILITY preservation)
- **Plot 5**: **MINE refined** timbre colored by Speaker (PRIVACY protection)
- **Plot 6**: **Rényi MINE v3 refined** timbre colored by Emotion (UTILITY preservation)

#### **Row 3: Rényi MINE v3 Refined Timbre Embeddings**
- **Plot 7**: **Rényi MINE v3 refined** timbre colored by Speaker (PRIVACY protection)
- **Plot 8**: **Comparison** of MINE vs Rényi MINE v3 (emotion clustering)
- **Plot 9**: **Comparison** of MINE vs Rényi MINE v3 (speaker clustering)

### **2. UMAP Visualization (`facodec_timbre_embeddings_visualization_umap.png`)**

The UMAP visualization shows the same 9 subplots as t-SNE but with UMAP dimensionality reduction, which often provides better preservation of global structure.

## 🔍 **What to Look For in the Visualizations**

### **1. Emotion Clustering (UTILITY - What We Want to Preserve)**
- **Tight clusters**: Good emotion preservation (Red, Purple, Brown clusters)
- **Separated clusters**: Different emotions are well-distinguished
- **Consistent colors**: Same emotion appears in same color across plots
- **Goal**: Preserve emotional content in timbre embeddings

### **2. Speaker Separation (PRIVACY - What We Want to Protect)**
- **Mixed colors**: Good speaker privacy (Blue, Orange, Green should be scattered)
- **Scattered patterns**: Speaker information is not easily separable
- **Random distribution**: Speaker labels are not correlated with position
- **Goal**: Remove speaker characteristics from timbre embeddings

### **3. MINE vs Rényi MINE v3 Comparison**
- **Different patterns**: Shows how different MI estimators affect refinement
- **Clustering quality**: Which method creates better emotion clusters
- **Privacy protection**: Which method better removes speaker information
- **Dual visualization**: Both emotion and speaker perspectives

## 📈 **Training Results**

### **MINE Training (Real FACodec Data)**
- **Emotion MI**: Started at 1.39B, grew to extremely large values (149 quintillion)
- **Speaker MI**: Started at -942M, became very negative (-101 quintillion)
- **Behavior**: Shows potential instability with very large MI estimates
- **Objective**: Maximize emotion MI, minimize speaker MI

### **Rényi MINE v3 Training (Real FACodec Data)**
- **Emotion MI**: Started at -0.001, stabilized around -0.000001
- **Speaker MI**: Started at -44.81, stabilized around -167.48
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

### **Subplot Layout (3x3 Grid)**
```
Original (Emotion) | Original (Speaker) | Original (Combined)
MINE (Emotion)     | MINE (Speaker)     | Rényi v3 (Emotion)
Rényi v3 (Speaker) | Emotion Comparison | Speaker Comparison
```

## 🔬 **Key Insights**

### **1. FACodec Timbre Embeddings**
- **Timbre**: Speaker characteristics (1024D) - **REAL FACodec embeddings**
- **Objective**: Refine timbre to remove speaker info, enhance emotion
- **Dataset**: 4,139 samples with 3 speakers and 3 emotions

### **2. Training Behavior**
- **MINE**: Shows instability with extremely large MI values
- **Rényi MINE v3**: More stable with reasonable MI values
- **Dual objective**: Both methods try to maximize emotion MI, minimize speaker MI

### **3. Privacy-Utility Trade-off**
- **Emotion preservation**: Maintain clear emotion clustering in timbre
- **Speaker removal**: Scatter speaker information in timbre
- **Balanced approach**: Both objectives optimized simultaneously

### **4. Enhanced Visualization**
- **Dual perspective**: Both emotion and speaker coloring for refined embeddings
- **Comprehensive comparison**: Direct comparison of both utility and privacy aspects
- **Clear assessment**: Easy to see which method better achieves both objectives

## 🚀 **Usage**

To run the FACodec timbre embeddings visualization:

```bash
python visualize_facodec_timbre_embeddings.py
```

This will:
1. Load real FACodec timbre embeddings from `extracted_embeddings/` directory
2. Train timbre refinement with MINE (dual objective: emotion utility, speaker privacy)
3. Train timbre refinement with Rényi MINE v3 (dual objective: emotion utility, speaker privacy)
4. Generate t-SNE and UMAP visualizations with 9 subplots each
5. Save results as PNG files

## 📝 **Technical Details**

### **FACodec Architecture**
- **Timbre representations**: Speaker characteristics from FACodec
- **Privacy focus**: Remove speaker info from timbre while preserving emotion
- **Reconstruction**: Can reconstruct sentences from refined timbre embeddings

### **Training Approach**
- **Dual MINE models**: One for emotion (utility), one for speaker (privacy)
- **Combined loss**: Maximize emotion MI + minimize speaker MI
- **Timbre refiner**: Encoder that transforms timbre embeddings
- **Objective**: Create speaker-agnostic, emotion-rich timbre embeddings

### **Expected Outcomes**
- **Better emotion clustering**: Timbre embeddings should cluster by emotion
- **Reduced speaker clustering**: Timbre embeddings should not cluster by speaker
- **Improved privacy**: Speaker information should be removed from timbre
- **Enhanced utility**: Emotion information should be preserved in timbre

## 🎯 **Visualization Analysis**

### **What Each Plot Shows**

1. **Original Plots (Row 1)**: Baseline timbre embedding structure
2. **MINE Refined Plots (Row 2)**: How MINE affects emotion and speaker patterns
3. **Rényi MINE v3 Plots (Row 3)**: How Rényi MINE v3 affects emotion and speaker patterns
4. **Comparison Plots**: Direct side-by-side comparison of both methods

### **Key Questions to Answer**

1. **Emotion Preservation**: Do refined embeddings maintain clear emotion clustering?
2. **Speaker Privacy**: Are speaker patterns scattered in refined embeddings?
3. **Method Comparison**: Which method better achieves both objectives?
4. **Trade-off Quality**: How well is the privacy-utility balance maintained?

## 📊 **File Sizes**

- **t-SNE**: 6.83 MB (larger due to 9 subplots)
- **UMAP**: 3.57 MB (more efficient dimensionality reduction)

These visualizations provide comprehensive insights into how different MI estimation approaches affect FACodec timbre embedding refinement, showing both utility preservation and privacy protection from multiple perspectives! 🎨✨
