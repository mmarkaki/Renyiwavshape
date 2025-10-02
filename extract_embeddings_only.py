#!/usr/bin/env python3
"""
Extract FACodec embeddings and save them for use with wavshape.
"""

import yaml
import torch
import torchaudio
import librosa
import os
import numpy as np
from pathlib import Path
import argparse

# Import FACodec modules
import sys
sys.path.append('/home/mmarkaki/Plaachtaa/FAcodec')
from modules.commons import build_model, recursive_munch
from hf_utils import load_custom_model_from_hf


def extract_and_save_embeddings():
    """
    Extract FACodec embeddings and save them.
    
    Returns:
        Tuple of (embeddings, emotions, speakers)
    """
    # Define speakers and emotions
    speakers = ['ex01', 'ex02', 'ex04']
    emotions = ['confused', 'default', 'happy']
    
    folders = {}
    for speaker in speakers:
        for emotion in emotions:
            folders[f'emov2/{speaker}/{emotion}/base/'] = (emotion, speaker)
    
    # Load the FACodec model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading FACodec model on device: {device}")
    
    ckpt_path, config_path = load_custom_model_from_hf("Plachta/FAcodec")
    model = build_model(recursive_munch(yaml.safe_load(open(config_path))['model_params']))
    ckpt_params = torch.load(ckpt_path, map_location="cpu")
    for key in ckpt_params:
        model[key].load_state_dict(ckpt_params[key])
    _ = [model[key].eval() for key in model]
    _ = [model[key].to(device) for key in model]
    
    # Gather all files and their labels
    file_paths = []
    labels = []
    speaker_labels = []
    for folder, (emotion, speaker) in folders.items():
        if not os.path.isdir(folder):
            print(f"Warning: Folder {folder} does not exist.")
            continue
        for fname in os.listdir(folder):
            if fname.endswith('.wav'):
                file_paths.append(os.path.join(folder, fname))
                labels.append(emotion)
                speaker_labels.append(speaker)
    
    print(f"Found {len(file_paths)} audio files")
    
    # Extract timbre representations
    z_list = []
    label_list = []
    speaker_list = []
    
    with torch.no_grad():
        for i, (path, emotion, speaker) in enumerate(zip(file_paths, labels, speaker_labels)):
            try:
                print(f"Processing {i+1}/{len(file_paths)}: {path}")
                source_audio = librosa.load(path, sr=16000)[0]
                source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
                z = model.encoder(source_audio[None, ...].to(device).float())
                z, quantized, _, _, timbre, codes = model.quantizer(z, source_audio[None, ...].to(device).float(), return_codes=True)
                
                # Ensure timbre is a tensor
                if isinstance(timbre, list):
                    if len(timbre) > 0 and isinstance(timbre[0], torch.Tensor):
                        timbre = timbre[0]
                    else:
                        print(f"Warning: timbre for {path} is not a tensor or empty, skipping.")
                        continue
                if not isinstance(timbre, torch.Tensor):
                    print(f"Warning: timbre for {path} is not a tensor, skipping.")
                    continue

                # Convert to float if needed
                if timbre.dtype not in (torch.float32, torch.float64, torch.float16):
                    timbre = timbre.float()

                flat = timbre.cpu().numpy().flatten()

                # Check that all vectors have the same length
                if len(z_list) > 0 and flat.shape != z_list[0].shape:
                    print(f"Warning: Skipping {path} due to shape mismatch {flat.shape} vs {z_list[0].shape}")
                    continue
                z_list.append(flat)
                label_list.append(emotion)
                speaker_list.append(speaker)
            except Exception as e:
                print(f"Error processing {path}: {e}")
    
    if len(z_list) == 0:
        raise ValueError("No valid representations extracted.")
    
    if len(z_list) < 2:
        raise ValueError("Need at least two valid samples.")
    
    z_array = np.stack(z_list)
    
    # Convert emotion and speaker labels to numerical
    emotion_mapping = {'confused': 0, 'default': 1, 'happy': 2}
    speaker_mapping = {'ex01': 0, 'ex02': 1, 'ex04': 2}
    
    emotion_labels = np.array([emotion_mapping[e] for e in label_list])
    speaker_labels = np.array([speaker_mapping[s] for s in speaker_list])
    
    print(f"Successfully extracted {len(z_array)} embeddings")
    print(f"Embedding shape: {z_array.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    
    # Save embeddings
    output_dir = Path("extracted_embeddings")
    output_dir.mkdir(exist_ok=True)
    
    np.save(output_dir / "facodec_embeddings.npy", z_array)
    np.save(output_dir / "emotion_labels.npy", emotion_labels)
    np.save(output_dir / "speaker_labels.npy", speaker_labels)
    
    print(f"Embeddings saved to: {output_dir}")
    
    return z_array, emotion_labels, speaker_labels


def main():
    parser = argparse.ArgumentParser(description='Extract FACodec embeddings and save them')
    args = parser.parse_args()
    
    try:
        embeddings, emotions, speakers = extract_and_save_embeddings()
        print("Successfully extracted and saved embeddings!")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main() 