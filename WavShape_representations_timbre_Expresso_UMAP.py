import yaml
from modules.commons import build_model, recursive_munch
from hf_utils import load_custom_model_from_hf
import torch
import torchaudio
import librosa
import os
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import argparse
try:
    import umap
    has_umap = True
except ImportError:
    has_umap = False

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='tsne', choices=['tsne', 'umap'], help='Dimensionality reduction method')
    return parser.parse_args()

args = parse_args()

# Define speakers and emotions
speakers = ['ex01', 'ex02', 'ex04']
emotions = ['confused', 'default', 'happy']  # Omit Sleepy
#speakers = ['sam', 'jenie', 'bea']
#emotions = ['Amused', 'Neutral', 'Angry']  # Omit Sleepy
folders = {}
for speaker in speakers:
    for emotion in emotions:
        folders[f'emov2/{speaker}/{emotion}/base/'] = (emotion, speaker)

# Color for each emotion
colors = {
    'confused': 'yellow',
    'default': 'blue',
    'happy': 'red',
    #'sad': 'orange',
}
# Marker for each speaker
markers = {
    'ex01': 'o',      # circle
    'ex02': 's',    # square
   # 'ex03': '^',      # triangle
    'ex04': '^',      # diamond
}

# Load the learned encoder weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 # Load encoder weights
experiment_dir_path = "exps/training/encoder_weights/model_49.pt"
encoder_save_path = experiment_dir_path / "encoder_weights"
encoder_save_path.mkdir(parents=True, exist_ok=True)
ckpt_path, config_path = load_custom_model_from_hf("Plachta/FAcodec")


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

# Extract timbre representations from learned wavshape encoder
z_list = []
label_list = []
speaker_list = []
#tempMin=74#find smallest dimension Sam 74 also smaller for Jenie 74  
with torch.no_grad():
    for path, emotion, speaker in zip(file_paths, labels, speaker_labels):
        try:
            source_audio = librosa.load(path, sr=16000)[0]
            source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
            z = model.encoder(source_audio[None, ...].to(device).float())
            timbre = z.timbre

            # convert to float if needed
            if timbre.dtype not in (torch.float32, torch.float64, torch.float16):
                timbre = timbre.float()

            flat = timbre.cpu().numpy().flatten()#Ensure timbre is  a tensor before flattening

            # Optionally, check that all vectors have the same length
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
if len(z_list) < 2:
    print("Need at least two valid samples for t-SNE. Exiting.")
    exit()
z_array = np.stack(z_list)

# Dimensionality reduction and plot
if args.method == 'umap':
    if not has_umap:
        print("UMAP is not installed. Please run 'pip install umap-learn' to use UMAP.")
        exit()
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(z_array)
    plt.figure(figsize=(10, 8))
    for emotion in emotions:
        for speaker in speakers:
            idxs = [i for i, (l, s) in enumerate(zip(label_list, speaker_list)) if l == emotion and s == speaker]
            if len(idxs) == 0:
                continue
            plt.scatter(embedding[idxs, 0], embedding[idxs, 1],
                        c=colors[emotion], marker=markers[speaker],
                        label=f"{emotion} ({speaker.capitalize()})", alpha=0.7, edgecolors='k', linewidths=0.5)
    handles = []
    from matplotlib.lines import Line2D
    for speaker in speakers:
        handles.append(Line2D([0], [0], marker=markers[speaker], color='w', label=speaker.capitalize(),
                              markerfacecolor='gray', markersize=10, markeredgecolor='k'))
    for emotion in emotions:
        handles.append(Line2D([0], [0], marker='o', color='w', label=emotion,
                              markerfacecolor=colors[emotion], markersize=10, markeredgecolor='k'))
    plt.legend(handles=handles, title='Emotion (color) / Speaker (shape)', loc='best', fontsize=10)
    plt.title('UMAP of Timbre Embeddings by Emotion and Speaker')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.tight_layout()
    plt.savefig("umap_timbre_3speakers_3emotions_Expresso.png", dpi=300)
    plt.show()
else:
    # t-SNE fallback
    tsne = TSNE(n_components=2, random_state=42)
    z_tsne = tsne.fit_transform(z_array)
    plt.figure(figsize=(10, 8))
    for emotion in emotions:
        for speaker in speakers:
            idxs = [i for i, (l, s) in enumerate(zip(label_list, speaker_list)) if l == emotion and s == speaker]
            if len(idxs) == 0:
                continue
            plt.scatter(z_tsne[idxs, 0], z_tsne[idxs, 1],
                        c=colors[emotion], marker=markers[speaker],
                        label=f"{emotion} ({speaker.capitalize()})", alpha=0.7, edgecolors='k', linewidths=0.5)
    handles = []
    from matplotlib.lines import Line2D
    for speaker in speakers:
        handles.append(Line2D([0], [0], marker=markers[speaker], color='w', label=speaker.capitalize(),
                              markerfacecolor='gray', markersize=10, markeredgecolor='k'))
    for emotion in emotions:
        handles.append(Line2D([0], [0], marker='o', color='w', label=emotion,
                              markerfacecolor=colors[emotion], markersize=10, markeredgecolor='k'))
    plt.legend(handles=handles, title='Emotion (color) / Speaker (shape)', loc='best', fontsize=10)
    plt.title('t-SNE of Timbre Embeddings by Emotion and Speaker')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.tight_layout()
    plt.savefig("tsne_timbre_3speakers_3emotions_Expresso.png", dpi=300)
    plt.show()