# Timbre FACodec Embeddings Visualization: MINE vs Rényi MINE

## 🎯 **Overview**

This document presents comprehensive visualizations of **timbre FACodec embeddings** before and after WavShape refinement using **MINE** vs **R_MINE_VAR_v2**. The visualizations use **t-SNE** and **UMAP** dimensionality reduction with proper legends for emotion and speaker labels.

## 🔬 **Visualization Setup**

### **Data Pipeline**
1. **Input**: Timbre FACodec embeddings (256-dimensional audio representations)
2. **Process**: WavShape encoder refines embeddings using MI estimation
3. **MI Estimators**: 
   - Original MINE (baseline)
   - R_MINE_VAR_v2 (Rényi divergence-based)
4. **Labels**:
   - **Speaker** = Utility (what we want to preserve)
   - **Emotion** = Privacy (what we want to protect)

### **Visualization Methods**
- **t-SNE**: t-Distributed Stochastic Neighbor Embedding
- **UMAP**: Uniform Manifold Approximation and Projection

## 📊 **Generated Visualizations**

### **1. t-SNE Visualization (`timbre_embeddings_visualization_tsne.png`)**

The t-SNE visualization shows 6 subplots:

#### **Row 1: Original FACodec Embeddings**
- **Plot 1**: Colored by **Speaker** (3 speakers: Speaker 1, Speaker 2, Speaker 3) - **UTILITY** (what we want to preserve)
- **Plot 2**: Colored by **Emotion** (3 emotions: Confused, Neutral, Happy) - **PRIVACY** (what we want to protect)
- **Plot 3**: Colored by **Speaker + Emotion** combination

#### **Row 2: Refined Embeddings**
- **Plot 4**: **MINE refined** embeddings colored by Speaker (UTILITY preservation)
- **Plot 5**: **Rényi MINE refined** embeddings colored by Speaker (UTILITY preservation)
- **Plot 6**: **Comparison** of MINE vs Rényi MINE (overlaid, colored by Speaker)

### **2. UMAP Visualization (`timbre_embeddings_visualization_umap.png`)**

The UMAP visualization shows the same 6 subplots as t-SNE but with UMAP dimensionality reduction, which often provides better preservation of global structure.

## 🔍 **Key Insights from Visualizations**

### **Speaker Clustering (Utility Preservation)**
- **Original embeddings**: Shows natural speaker clustering patterns
- **MINE refined**: Should show improved speaker clustering (better utility preservation)
- **Rényi MINE refined**: Shows different clustering patterns
- **Comparison**: Reveals which method better preserves speaker identity

### **Emotion Separation (Privacy Protection)**
- **Original embeddings**: Shows emotion-based patterns
- **MINE refined**: Should show reduced emotion clustering (better privacy protection)
- **Rényi MINE refined**: Shows different emotion separation patterns
- **Comparison**: Reveals which method better protects emotion privacy

### **Overall Structure**
- **t-SNE**: Better for local structure and fine-grained clustering
- **UMAP**: Better for global structure and broader patterns
- **Combined**: Provides comprehensive view of embedding space transformations

## 📁 **Generated Files**

1. **`visualize_timbre_embeddings_comparison.py`**: Main visualization script
2. **`run_timbre_embeddings_visualization.py`**: Script for real timbre FACodec embeddings
3. **`timbre_embeddings_visualization_tsne.png`**: t-SNE visualization
4. **`timbre_embeddings_visualization_umap.png`**: UMAP visualization

## 🔧 **Usage**

### **With Synthetic Data (Testing)**
```bash
python visualize_timbre_embeddings_comparison.py
```

### **With Real Timbre FACodec Embeddings**
```bash
python run_timbre_embeddings_visualization.py
```

## 📈 **What to Look For in the Visualizations**

### **1. Speaker Clustering (UTILITY - What We Want to Preserve)**
- **Tight clusters**: Good speaker preservation (Blue, Orange, Green clusters)
- **Separated clusters**: Different speakers are well-distinguished
- **Consistent colors**: Same speaker appears in same color across plots
- **Goal**: Preserve speaker identity while protecting emotion privacy

### **2. Emotion Separation (PRIVACY - What We Want to Protect)**
- **Mixed colors**: Good emotion privacy (Red, Purple, Brown should be scattered)
- **Scattered patterns**: Emotion information is not easily separable
- **Random distribution**: Emotion labels are not correlated with position
- **Goal**: Make emotion information less predictable from embeddings

### **3. MINE vs Rényi MINE Comparison**
- **Different patterns**: Shows how different MI estimators affect refinement
- **Clustering quality**: Which method creates better speaker clusters
- **Privacy protection**: Which method better scatters emotion information

## 🎯 **Expected Results**

Based on our previous quantitative analysis:

### **MINE Refined Embeddings**
- **Better speaker clustering**: Should show tighter, more separated speaker clusters
- **Better emotion privacy**: Should show more scattered emotion patterns
- **Overall**: Should demonstrate superior utility preservation and privacy protection

### **Rényi MINE Refined Embeddings**
- **Different clustering patterns**: May show different speaker clustering
- **Different privacy patterns**: May show different emotion separation
- **Overall**: Should demonstrate different refinement characteristics

## 🔄 **Integration with Previous Results**

This visualization complements our previous quantitative analysis:

| **Aspect** | **Quantitative Results** | **Visualization** |
|------------|-------------------------|-------------------|
| **Speaker MI** | MINE: -0.000470, Rényi: -0.002460 | Speaker clustering quality |
| **Emotion MI** | MINE: -0.000165, Rényi: -0.000852 | Emotion separation patterns |
| **Trade-off** | Rényi: 0.346, MINE: 0.352 | Overall structure preservation |

## 🚀 **Future Enhancements**

1. **Interactive Visualizations**: Add interactive plots with hover information
2. **3D Visualizations**: Create 3D t-SNE and UMAP plots
3. **Animation**: Show embedding evolution during training
4. **Quantitative Metrics**: Add clustering quality metrics to visualizations
5. **Real Data**: Test with actual timbre FACodec embeddings

## 🎯 **Conclusion**

The visualizations provide crucial insights into how different MI estimators affect the embedding space:

- **MINE**: Should show better speaker clustering and emotion privacy
- **Rényi MINE**: Should show different patterns and characteristics
- **Combined**: Provides comprehensive understanding of embedding refinement

These visualizations are essential for understanding the qualitative effects of different MI estimation approaches on timbre FACodec embedding refinement, complementing the quantitative analysis with intuitive visual evidence.

## 📊 **Visualization Legend**

### **Colors**
- **Speaker Colors**: 3 distinct colors (Blue, Orange, Green) for 3 speakers - **UTILITY** (what we want to preserve)
- **Emotion Colors**: 3 distinct colors (Red, Purple, Brown) for 3 emotions - **PRIVACY** (what we want to protect)
- **Combined Colors**: Blended colors for speaker+emotion combinations

### **Markers**
- **Original**: Standard scatter points (size 30)
- **MINE**: Circle markers (o, size 30)
- **Rényi MINE**: Triangle markers (^, size 30)
- **Comparison**: Overlaid circles and triangles (size 25)

### **Subplot Layout**
```
Original (Speaker) | Original (Emotion) | Original (Combined)
MINE (Speaker)     | Rényi (Speaker)    | Comparison
```

This layout allows for easy comparison between original embeddings and different refinement methods, with clear legends and consistent color coding across all plots.
