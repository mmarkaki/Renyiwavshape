# VCTK Dataset Download Instructions

## Manual Download Steps

1. **Download VCTK Dataset**:
   - Go to: https://datashare.is.ed.ac.uk/handle/10283/3443
   - Click "Download" to get the VCTK-Corpus-0.92.zip file
   - The file is approximately 10GB

2. **Extract the Dataset**:
   ```bash
   unzip VCTK-Corpus-0.92.zip
   ```
   This will create a `VCTK-Corpus` directory with the following structure:
   ```
   VCTK-Corpus/
   ├── wavs/
   │   ├── p225/
   │   │   ├── p225_001.wav
   │   │   ├── p225_002.wav
   │   │   └── ...
   │   ├── p226/
   │   └── ...
   ├── txt/
   │   ├── filelist.txt
   │   └── ...
   └── ...
   ```

3. **Process with Whisper**:
   ```bash
   poetry run python process_manual_vctk.py --vctk_dir /path/to/VCTK-Corpus --max_samples 2000
   ```

## Alternative: Use Existing Pretrained Models

If you prefer not to download VCTK, you can use the existing pretrained models that are already in the repository:

- `vctk_model1_state.pth` - Pretrained model 1
- `vctk_model2_state.pth` - Pretrained model 2
- `vctk_model1_enc_state.pth` - Encoder state 1
- `vctk_model2_enc_state.pth` - Encoder state 2

These can be used directly with the existing `generate_paper_figures.py` script.

## Expected Results

After processing, you should get:
- Real Whisper embeddings (512 dimensions)
- Meaningful correlations with demographic labels
- Higher MI values (closer to the paper's results)
- Better classification performance

## Troubleshooting

If you encounter issues:
1. Ensure the VCTK directory structure is correct
2. Check that audio files are in WAV format
3. Verify that the text file exists in the txt/ directory
4. Make sure you have enough disk space (processed data will be ~1-2GB)
