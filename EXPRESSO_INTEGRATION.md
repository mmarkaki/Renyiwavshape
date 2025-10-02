# Expresso Dataset Integration with Wavshape

This document explains how to use wavshape with the Expresso dataset using FACodec embeddings.

## Overview

The Expresso dataset integration allows you to run wavshape on audio embeddings extracted using FACodec. The setup treats:
- **Emotion labels** as the public label (label1) - what we want to preserve
- **Speaker identities** as the private label (label2) - what we want to protect

## Directory Structure

The Expresso dataset should be organized as follows:
```
Plaachtaa/FAcodec/emov2/
├── speaker1/
│   ├── angry/
│   │   └── base/
│   │       └── [FACodec embedding files (.npy or .pt)]
│   ├── happy/
│   │   └── base/
│   │       └── [FACodec embedding files]
│   └── ...
├── speaker2/
│   └── ...
└── ...
```

## Usage

### Method 1: Using the flexible script (Recommended)

```bash
# Run with Expresso dataset
python run_with_dataset.py --dataset expresso

# Run with MNLI dataset (original)
python run_with_dataset.py --dataset mnli
```

### Method 2: Using the Expresso-specific script

```bash
python run_expresso.py
```

### Method 3: Direct execution with configuration override

```bash
python wavshape.py dataset=expresso dataset.dataset_loc=../Plaachtaa/FAcodec/emov2
```

## Configuration

The Expresso dataset configuration is defined in `configs/dataset/expresso.yaml`:

```yaml
dataset_name: "expresso"
dataset_loc: "../Plaachtaa/FAcodec/emov2"  # Path to Expresso dataset root

# Expresso-specific parameters
emotion_labels: ["confused", "neutral", "happy"]
public_label: "speaker"  # speaker as public label
private_label: "emotion"  # emotion as private label
```

## Data Processing

When you first run wavshape with Expresso, it will:

1. **Scan the directory structure** to find all FACodec embedding files
2. **Extract labels** from the directory names (emotion and speaker)
3. **Create mappings** for emotions and speakers to numerical labels
4. **Split the data** into train/validation sets (80/20 split)
5. **Save processed data** to `{dataset_loc}/processed/` for future use

The processed data includes:
- `train_embeddings.pt` - Training embeddings
- `train_label1.pt` - Speaker labels (public)
- `train_label2.pt` - Emotion labels (private)
- `validation_embeddings.pt` - Validation embeddings
- `validation_label1.pt` - Validation speaker labels
- `validation_label2.pt` - Validation emotion labels
- `mappings.json` - Label mappings for reference

## Supported File Formats

The Expresso loader supports:
- `.npy` files (NumPy arrays)
- `.pt` files (PyTorch tensors)

## Emotion Mapping

The emotions are mapped as follows:
- confused: 0
- neutral: 1
- happy: 2

## Output

The training will create:
- Encoder weights in `exps/training/{timestamp}/encoder_weights/`
- MINE training logs in `exps/training/{timestamp}/MINE_logs/`
- Training curves and visualizations

## Troubleshooting

### Common Issues

1. **No embeddings found**: Check that the directory structure matches the expected format
2. **Path not found**: Verify the `dataset_loc` path in the configuration
3. **Memory issues**: The script loads all embeddings into memory. For large datasets, consider processing in batches

### Debugging

To debug the data loading process, check the console output which will show:
- Number of samples loaded
- Embedding shape
- Number of emotions and speakers
- Train/validation split sizes

## Example Output

```
Creating Expresso dataset from FACodec embeddings...
Loaded 15000 samples
Embedding shape: (15000, 512)
Number of emotions: 7
Number of speakers: 25
Processed data saved to ../Plaachtaa/FAcodec/emov2/processed
Train samples: 12000
Validation samples: 3000
Loading Expresso dataset...
Dataset loaded: torch.Size([12000, 512]), label1: torch.Size([12000]), label2: torch.Size([12000])
``` 