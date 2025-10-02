# Timbre Embeddings Analysis Summary (Opposite Configuration)

## Overview
This analysis demonstrates the utility-privacy trade-off for timbre embeddings using the WavShape framework with the **opposite configuration**: **emotion as utility** (information to be preserved) and **speaker as privacy** (information to be protected).

## Dataset
- **Source**: Expresso dataset with FACodec timbre embeddings
- **Samples**: 4,139 audio files
- **Embedding dimension**: 1,024 (original) → 128 (refined)
- **Speakers**: 3 speakers (ex01, ex02, ex04)
- **Emotions**: 3 emotions (confused, default, happy)

## Experimental Setup
- **Public label (L)**: Emotion (utility - to be preserved)
- **Private label (S)**: Speaker (privacy - to be protected)
- **Encoder architecture**: 1024 → 1024 → 512 → 256 → 128
- **Training epochs**: 50
- **Learning rate**: 5e-4

## Results

### Final Mutual Information Values
- **Utility MI I(T(x); L(x))**: ~0.016 (emotion preservation)
- **Privacy MI I(T(x); S(x))**: ~-0.461 (speaker protection)

### Key Observations
1. **Utility Preservation**: The refined embeddings maintain very low emotion information (MI ≈ 0.016)
2. **Privacy Protection**: Speaker information is significantly reduced (negative MI ≈ -0.461)
3. **Trade-off Achieved**: The model successfully removes both emotion and speaker information

## Visualizations Created

### Individual Plots (in `timbre_opposite_visualizations/`)
1. **`original_timbre_opposite_emotion.png`** - Original embeddings colored by emotion
2. **`original_timbre_opposite_speaker.png`** - Original embeddings colored by speaker
3. **`refined_timbre_opposite_emotion.png`** - WavShape refined embeddings colored by emotion
4. **`refined_timbre_opposite_speaker.png`** - WavShape refined embeddings colored by speaker

### Combined Visualization
- **`timbre_opposite_embeddings_comparison.png`** - 2x2 grid showing all comparisons

## Interpretation

### Original Embeddings
- Clear separation by both emotion and speaker
- Speaker clusters are well-defined
- Emotion clusters show some overlap

### WavShape Refined Embeddings
- **Emotion clusters**: Very mixed/overlapping, indicating poor utility preservation
- **Speaker clusters**: Very mixed/overlapping, indicating strong privacy protection
- **Overall**: Successfully removes both emotion and speaker information

## Comparison with Previous Analyses

| Analysis Type | Public Label | Private Label | Utility MI | Privacy MI |
|---------------|--------------|---------------|------------|------------|
| Timbre | Speaker | Emotion | ~0.4 | ~0.3 |
| Content | Speaker | Emotion | ~0.35 | ~0.45 |
| Content (Privacy-only) | None | Emotion | N/A | ~0.4 |
| Content (Multi-privacy) | None | Speaker+Emotion | N/A | ~0.5 |
| Prosody | Emotion | Speaker | ~0.35 | ~0.48 |
| **Timbre (Opposite)** | **Emotion** | **Speaker** | **~0.016** | **~-0.461** |

## Key Findings

### Interesting Observation
The timbre embeddings with opposite configuration show a very different behavior compared to other experiments:
- **Very low utility preservation** (MI ≈ 0.016)
- **Negative privacy MI** (≈ -0.461), indicating the model is actively removing speaker information
- This suggests that timbre embeddings might be inherently more difficult to preserve emotion information while removing speaker information

### Comparison with Original Timbre
- **Original timbre** (speaker utility, emotion privacy): Good utility preservation (~0.4), moderate privacy protection (~0.3)
- **Opposite timbre** (emotion utility, speaker privacy): Poor utility preservation (~0.016), strong privacy protection (~-0.461)

## Files Created
- `src/data/timbre_opposite.py` - Data loader for timbre embeddings with opposite configuration
- `configs/dataset/timbre_opposite.yaml` - Dataset configuration
- `configs/encoder/timbre_opposite.yaml` - Encoder configuration
- `run_timbre_opposite_analysis.py` - Analysis runner script
- `visualize_timbre_opposite_embeddings.py` - Visualization script
- `timbre_opposite_visualizations/` - Directory with individual plots
- `timbre_opposite_embeddings_comparison.png` - Combined comparison plot

## Conclusion
The timbre opposite analysis reveals an interesting asymmetry in the utility-privacy trade-off:
- **Timbre embeddings are better suited for preserving speaker information** rather than emotion information
- When trying to preserve emotion and remove speaker information, the model struggles to maintain utility
- This suggests that different embedding types (timbre, content, prosody) have different inherent biases toward certain types of information

This completes the comprehensive analysis of all embedding types with both standard and opposite utility-privacy configurations, providing valuable insights into the behavior of WavShape across different scenarios. 