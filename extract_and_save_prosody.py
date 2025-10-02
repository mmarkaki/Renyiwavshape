#!/usr/bin/env python3
"""
Extract prosody embeddings from FACodec and save them for WavShape analysis.
This script extracts prosody representations and saves them with emotion and speaker labels.
"""

import yaml
import torch
import torchaudio
import librosa
import os
import numpy as np
from pathlib import Path

# Define speakers and emotions
speakers = ['ex01', 'ex02', 'ex04']
emotions = ['confused', 'default', 'happy']

# Create folders mapping
folders = {}
for speaker in speakers:
    for emotion in emotions:
        folders[f'emov2/{speaker}/{emotion}/base/'] = (emotion, speaker)

# Load the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Import FACodec modules
import sys
sys.path.append('/home/mmarkaki/Plaachtaa/FAcodec')
from modules.commons import build_model, recursive_munch
from hf_utils import load_custom_model_from_hf

ckpt_path, config_path = load_custom_model_from_hf("Plachta/FAcodec")
model = build_model(recursive_munch(yaml.safe_load(open(config_path))['model_params']))
ckpt_params = torch.load(ckpt_path, map_location="cpu")
for key in ckpt_params:
    model[key].load_state_dict(ckpt_params[key])
_ = [model[key].eval() for key in model]
_ = [model[key].to(device) for key in model]

print("FACodec model loaded successfully")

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

# Extract prosody representations
z_list = []
label_list = []
speaker_list = []

with torch.no_grad():
    for i, (path, emotion, speaker) in enumerate(zip(file_paths, labels, speaker_labels)):
        try:
            if i % 100 == 0:
                print(f"Processing file {i+1}/{len(file_paths)}: {path}")
            
            source_audio = librosa.load(path, sr=16000)[0]
            source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
            z = model.encoder(source_audio[None, ...].to(device).float())
            
            try:
                z, quantized, _, _, timbre, codes, prosody = model.quantizer(z, source_audio[None, ...].to(device).float(), return_codes=True)
            except ValueError:
                # Some files might return only 6 values instead of 7
                print(f"Skipping {path} - quantizer returned 6 values instead of 7")
                continue
            
            # Ensure prosody is a tensor
            if prosody.dtype not in (torch.float32, torch.float64, torch.float16):
                prosody = prosody.float()
            
            # Take mean over time (last dimension)
            prosody_mean = prosody.mean(dim=-1).squeeze(0)  # shape: (20,)
            flat = prosody_mean.cpu().numpy().flatten()
            
            if len(z_list) > 0 and flat.shape != z_list[0].shape:
                print(f"Warning: Skipping {path} due to shape mismatch {flat.shape} vs {z_list[0].shape}")
                continue
            
            z_list.append(flat)
            label_list.append(emotion)
            speaker_list.append(speaker)
            
        except Exception as e:
            print(f"Error processing {path}: {e}")

if len(z_list) == 0:
    print("No valid representations extracted. Exiting.")
    exit()

z_array = np.stack(z_list)
print(f"z_array shape: {z_array.shape}")

# Save prosody embeddings for use with wavshape
print("Saving prosody embeddings...")
output_dir = "/home/mmarkaki/mutualInfoPlaachtaa/wavshape/extracted_prosody_embeddings"
import os
os.makedirs(output_dir, exist_ok=True)

# Convert emotion and speaker labels to numerical
emotion_mapping = {'confused': 0, 'default': 1, 'happy': 2}
speaker_mapping = {'ex01': 0, 'ex02': 1, 'ex04': 2}

emotion_labels = np.array([emotion_mapping[e] for e in label_list])
speaker_labels = np.array([speaker_mapping[s] for s in speaker_list])

np.save(os.path.join(output_dir, "facodec_prosody_embeddings.npy"), z_array)
np.save(os.path.join(output_dir, "emotion_labels.npy"), emotion_labels)
np.save(os.path.join(output_dir, "speaker_labels.npy"), speaker_labels)

print(f"Prosody embeddings saved to: {output_dir}")
print(f"Prosody embedding shape: {z_array.shape}")
print(f"Number of samples: {len(z_array)}")
print(f"Emotion labels: {np.unique(emotion_labels)}")
print(f"Speaker labels: {np.unique(speaker_labels)}") 