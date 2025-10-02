# Content Analysis Setup

This document describes the setup for analyzing content embeddings from FACodec using WavShape.

## Files Created

### 1. Data Loading
- **`src/data/content.py`**: Data loader for content embeddings
- **`configs/dataset/content.yaml`**: Configuration for content dataset

### 2. Main Scripts
- **`run_content_analysis.py`**: Script to run WavShape with content embeddings
- **`visualize_content_embeddings.py`**: Script to visualize content embeddings
- **`create_content_comparison_plots.py`**: Script to create comparison plots

### 3. Modified Files
- **`wavshape.py`**: Updated to support content dataset loading

## Content Embeddings

The content embeddings have been successfully extracted and saved to:
- **Location**: `extracted_content_embeddings/`
- **Files**:
  - `facodec_content_embeddings.npy` (4139 samples, 1024 dimensions)
  - `emotion_labels.npy` (speaker labels: 0, 1, 2)
  - `speaker_labels.npy` (emotion labels: 0, 1, 2)

## Usage

### 1. Run Content Analysis
```bash
python run_content_analysis.py
```

### 2. Visualize Results
```bash
# For a specific experiment directory
python visualize_content_embeddings.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --method umap
python visualize_content_embeddings.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS --method tsne
```

### 3. Create Comparison Plots
```bash
python create_content_comparison_plots.py --experiment_dir exps/training/YYYY-MM-DD_HH-MM-SS
```

## Key Differences from Timbre Analysis

1. **Embedding Dimensions**: Content embeddings are 1024-dimensional (vs 768 for timbre)
2. **Encoder Architecture**: Modified to handle 1024 → 1024 → 512 → 256 → 128
3. **Dataset**: Uses content-specific data loader and configuration

## Public/Private Labels

- **Public Label (to preserve)**: Speaker identity
- **Private Label (to protect)**: Emotion

## Expected Outputs

After running the analysis, you should get:
1. Training logs and encoder weights
2. UMAP and t-SNE visualizations of original content embeddings
3. UMAP and t-SNE visualizations of WavShape refined content embeddings
4. Comparison plots showing before/after results
5. Saved refined embeddings for further analysis

## Next Steps

1. Run the content analysis: `python run_content_analysis.py`
2. Wait for training to complete
3. Visualize the results using the provided scripts
4. Compare with timbre analysis results 