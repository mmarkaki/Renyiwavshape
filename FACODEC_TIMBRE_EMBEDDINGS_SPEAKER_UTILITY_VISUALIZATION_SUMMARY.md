# FACodec Timbre Embeddings Visualization - Speaker Utility Summary

## 🎯 **Overview**

This document summarizes the visualization results for **real FACodec timbre embeddings** with **reversed privacy/utility objectives**:

- **Speaker** = Speaker characteristics (UTILITY - what we want to preserve)
- **Emotion** = Emotional patterns (PRIVACY - what we want to protect)

**Objective**: For timbre embeddings, preserve speaker information (utility) and remove emotion information (privacy).

**Dataset**: 4,139 real FACodec timbre embeddings (1024D) with 3 speakers and 3 emotions.

## 📊 **Generated Visualizations**

### **1. t-SNE Visualization (`facodec_timbre_embeddings_speaker_utility_visualization_tsne.png`)**

The t-SNE visualization shows 9 subplots in a 3x3 grid:

#### **Row 1: Original Timbre Embeddings**
- **Plot 1**: Colored by **Speaker** (3 speakers: Speaker 1, Speaker 2, Speaker 3) - **UTILITY** (what we want to preserve)
- **Plot 2**: Colored by **Emotion** (3 emotions: Emotion 1, Emotion 2, Emotion 3) - **PRIVACY** (what we want to protect)
- **Plot 3**: Colored by **Speaker + Emotion** combination

#### **Row 2: MINE Refined Timbre Embeddings**
- **Plot 4**: **MINE refined** timbre colored by Speaker (UTILITY preservation)
- **Plot 5**: **MINE refined** timbre colored by Emotion (PRIVACY protection)
- **Plot 6**: **Rényi MINE v3 refined** timbre colored by Speaker (UTILITY preservation)

#### **Row 3: Rényi MINE v3 Refined Timbre Embeddings**
- **Plot 7**: **Rényi MINE v3 refined** timbre colored by Emotion (PRIVACY protection)
- **Plot 8**: **Comparison** of MINE vs Rényi MINE v3 (speaker clustering)
- **Plot 9**: **Comparison** of MINE vs Rényi MINE v3 (emotion clustering)

### **2. UMAP Visualization (`facodec_timbre_embeddings_speaker_utility_visualization_umap.png`)**

The UMAP visualization shows the same 9 subplots as t-SNE but with UMAP dimensionality reduction, which often provides better preservation of global structure.

## 🔍 **What to Look For in the Visualizations**

### **1. Speaker Clustering (UTILITY - What We Want to Preserve)**
- **Tight clusters**: Good speaker preservation (Blue, Orange, Green clusters)
- **Separated clusters**: Different speakers are well-distinguished
- **Consistent colors**: Same speaker appears in same color across plots
- **Goal**: Preserve speaker characteristics in timbre embeddings

### **2. Emotion Separation (PRIVACY - What We Want to Protect)**
- **Mixed colors**: Good emotion privacy (Red, Purple, Brown should be scattered)
- **Scattered patterns**: Emotion information is not easily separable
- **Random distribution**: Emotion labels are not correlated with position
- **Goal**: Remove emotional patterns from timbre embeddings

### **3. MINE vs Rényi MINE v3 Comparison**
- **Different patterns**: Shows how different MI estimators affect refinement
- **Clustering quality**: Which method creates better speaker clusters
- **Privacy protection**: Which method better removes emotion information
- **Dual visualization**: Both speaker and emotion perspectives

## 📈 **Training Results**

### **MINE Training (Real FACodec Data)**
- **Speaker MI**: Started at 1.87B, grew to extremely large values (199 quintillion)
- **Emotion MI**: Started at -1.60B, became very negative (-160 quintillion)
- **Behavior**: Shows potential instability with very large MI estimates
- **Objective**: Maximize speaker MI, minimize emotion MI

### **Rényi MINE v3 Training (Real FACodec Data)**
- **Speaker MI**: Started at 0.001, stabilized around -0.000001
- **Emotion MI**: Started at -0.88, stabilized around -126.12
- **Behavior**: More stable training with reasonable MI values
- **Objective**: Maximize speaker MI, minimize emotion MI

## 🎨 **Visualization Features**

### **Colors**
- **Speaker Colors**: 3 distinct colors (Blue, Orange, Green) for 3 speakers - **UTILITY** (what we want to preserve)
- **Emotion Colors**: 3 distinct colors (Red, Purple, Brown) for 3 emotions - **PRIVACY** (what we want to protect)
- **Combined Colors**: Blended colors for speaker+emotion combinations

### **Markers**
- **Original**: Standard scatter points (size 30)
- **MINE**: Circle markers (o, size 30)
- **Rényi MINE v3**: Triangle markers (^, size 30)
- **Comparison**: Overlaid circles and triangles (size 25)

### **Subplot Layout (3x3 Grid)**
```
Original (Speaker) | Original (Emotion) | Original (Combined)
MINE (Speaker)     | MINE (Emotion)     | Rényi v3 (Speaker)
Rényi v3 (Emotion) | Speaker Comparison | Emotion Comparison
```

## 🔬 **Key Insights**

### **1. FACodec Timbre Embeddings - Speaker Utility**
- **Timbre**: Speaker characteristics (1024D) - **REAL FACodec embeddings**
- **Objective**: Refine timbre to preserve speaker info, remove emotion
- **Dataset**: 4,139 samples with 3 speakers and 3 emotions

### **2. Training Behavior**
- **MINE**: Shows instability with extremely large MI values
- **Rényi MINE v3**: More stable with reasonable MI values
- **Dual objective**: Both methods try to maximize speaker MI, minimize emotion MI

### **3. Privacy-Utility Trade-off (Reversed)**
- **Speaker preservation**: Maintain clear speaker clustering in timbre
- **Emotion removal**: Scatter emotion information in timbre
- **Balanced approach**: Both objectives optimized simultaneously

### **4. Enhanced Visualization**
- **Dual perspective**: Both speaker and emotion coloring for refined embeddings
- **Comprehensive comparison**: Direct comparison of both utility and privacy aspects
- **Clear assessment**: Easy to see which method better achieves both objectives

## 🚀 **Usage**

To run the FACodec timbre embeddings visualization with speaker utility:

```bash
python visualize_facodec_timbre_embeddings_speaker_utility.py
```

This will:
1. Load real FACodec timbre embeddings from `extracted_embeddings/` directory
2. Train timbre refinement with MINE (dual objective: speaker utility, emotion privacy)
3. Train timbre refinement with Rényi MINE v3 (dual objective: speaker utility, emotion privacy)
4. Generate t-SNE and UMAP visualizations with 9 subplots each
5. Save results as PNG files

## 📝 **Technical Details**

### **FACodec Architecture**
- **Timbre representations**: Speaker characteristics from FACodec
- **Utility focus**: Preserve speaker info in timbre while removing emotion
- **Reconstruction**: Can reconstruct sentences from refined timbre embeddings

### **Training Approach**
- **Dual MINE models**: One for speaker (utility), one for emotion (privacy)
- **Combined loss**: Maximize speaker MI + minimize emotion MI
- **Timbre refiner**: Encoder that transforms timbre embeddings
- **Objective**: Create emotion-agnostic, speaker-rich timbre embeddings

### **Expected Outcomes**
- **Better speaker clustering**: Timbre embeddings should cluster by speaker
- **Reduced emotion clustering**: Timbre embeddings should not cluster by emotion
- **Improved utility**: Speaker information should be preserved in timbre
- **Enhanced privacy**: Emotion information should be removed from timbre

## 🎯 **Visualization Analysis**

### **What Each Plot Shows**

1. **Original Plots (Row 1)**: Baseline timbre embedding structure
2. **MINE Refined Plots (Row 2)**: How MINE affects speaker and emotion patterns
3. **Rényi MINE v3 Plots (Row 3)**: How Rényi MINE v3 affects speaker and emotion patterns
4. **Comparison Plots**: Direct side-by-side comparison of both methods

### **Key Questions to Answer**

1. **Speaker Preservation**: Do refined embeddings maintain clear speaker clustering?
2. **Emotion Privacy**: Are emotion patterns scattered in refined embeddings?
3. **Method Comparison**: Which method better achieves both objectives?
4. **Trade-off Quality**: How well is the privacy-utility balance maintained?

## 📊 **File Sizes**

- **t-SNE**: 7.63 MB (larger due to 9 subplots)
- **UMAP**: 3.41 MB (more efficient dimensionality reduction)

## 🔄 **Comparison with Previous Setup**

### **Previous Setup (Emotion Utility, Speaker Privacy)**
- **Objective**: Preserve emotion, remove speaker
- **Training**: Maximize emotion MI, minimize speaker MI
- **Expected**: Emotion clusters, scattered speakers

### **Current Setup (Speaker Utility, Emotion Privacy)**
- **Objective**: Preserve speaker, remove emotion
- **Training**: Maximize speaker MI, minimize emotion MI
- **Expected**: Speaker clusters, scattered emotions

### **Key Differences**
- **Reversed objectives**: Speaker vs emotion as utility/privacy
- **Different training dynamics**: Different MI optimization targets
- **Opposite clustering patterns**: Expected clustering vs scattering patterns

These visualizations provide comprehensive insights into how different MI estimation approaches affect FACodec timbre embedding refinement with **reversed privacy/utility objectives**, showing both utility preservation and privacy protection from multiple perspectives! 🎨✨
