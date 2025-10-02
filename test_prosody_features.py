#!/usr/bin/env python3
"""
Test prosody features to see if they work better than timbre features.
"""

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

def test_prosody_features():
    """Test prosody features for emotion vs speaker classification."""
    print("=== TESTING PROSODY FEATURES ===")
    
    # Load prosody features
    prosody_embeddings = np.load("extracted_prosody_embeddings/facodec_prosody_embeddings.npy")
    emotion_labels = np.load("extracted_prosody_embeddings/emotion_labels.npy")
    speaker_labels = np.load("extracted_prosody_embeddings/speaker_labels.npy")
    
    print(f"Loaded {len(prosody_embeddings)} prosody samples")
    print(f"Prosody embeddings shape: {prosody_embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    
    # Test correlations
    print("\n=== CORRELATION ANALYSIS ===")
    emotion_correlations = []
    speaker_correlations = []
    
    for i in range(min(20, prosody_embeddings.shape[1])):
        emotion_corr, _ = pearsonr(prosody_embeddings[:, i], emotion_labels)
        speaker_corr, _ = pearsonr(prosody_embeddings[:, i], speaker_labels)
        emotion_correlations.append(abs(emotion_corr))
        speaker_correlations.append(abs(speaker_corr))
        
        if i < 10:  # Print first 10
            print(f"Dimension {i}: emotion_corr={emotion_corr:.4f}, speaker_corr={speaker_corr:.4f}")
    
    print(f"\nAverage emotion correlation: {np.mean(emotion_correlations):.4f}")
    print(f"Average speaker correlation: {np.mean(speaker_correlations):.4f}")
    print(f"Max emotion correlation: {np.max(emotion_correlations):.4f}")
    print(f"Max speaker correlation: {np.max(speaker_correlations):.4f}")
    
    # Test classification performance
    print("\n=== CLASSIFICATION PERFORMANCE ===")
    
    # Emotion classification (utility task)
    X_train, X_test, y_train, y_test = train_test_split(
        prosody_embeddings, emotion_labels, test_size=0.3, random_state=42
    )
    
    emotion_clf = LogisticRegression(random_state=42, max_iter=1000)
    emotion_clf.fit(X_train, y_train)
    emotion_acc = emotion_clf.score(X_test, y_test)
    
    print(f"Emotion classification accuracy: {emotion_acc:.3f}")
    
    # Speaker classification (privacy task)
    X_train, X_test, y_train, y_test = train_test_split(
        prosody_embeddings, speaker_labels, test_size=0.3, random_state=42
    )
    
    speaker_clf = LogisticRegression(random_state=42, max_iter=1000)
    speaker_clf.fit(X_train, y_train)
    speaker_acc = speaker_clf.score(X_test, y_test)
    
    print(f"Speaker classification accuracy: {speaker_acc:.3f}")
    
    # Compare with timbre features if available
    try:
        timbre_embeddings = np.load("extracted_embeddings/facodec_embeddings.npy")
        print(f"\n=== COMPARISON WITH TIMBRE FEATURES ===")
        print(f"Timbre embeddings shape: {timbre_embeddings.shape}")
        
        # Test timbre correlations
        timbre_emotion_correlations = []
        timbre_speaker_correlations = []
        
        for i in range(min(20, timbre_embeddings.shape[1])):
            emotion_corr, _ = pearsonr(timbre_embeddings[:, i], emotion_labels)
            speaker_corr, _ = pearsonr(timbre_embeddings[:, i], speaker_labels)
            timbre_emotion_correlations.append(abs(emotion_corr))
            timbre_speaker_correlations.append(abs(speaker_corr))
        
        print(f"Timbre - Average emotion correlation: {np.mean(timbre_emotion_correlations):.4f}")
        print(f"Timbre - Average speaker correlation: {np.mean(timbre_speaker_correlations):.4f}")
        
        # Test timbre classification
        X_train, X_test, y_train, y_test = train_test_split(
            timbre_embeddings, emotion_labels, test_size=0.3, random_state=42
        )
        
        timbre_emotion_clf = LogisticRegression(random_state=42, max_iter=1000)
        timbre_emotion_clf.fit(X_train, y_train)
        timbre_emotion_acc = timbre_emotion_clf.score(X_test, y_test)
        
        X_train, X_test, y_train, y_test = train_test_split(
            timbre_embeddings, speaker_labels, test_size=0.3, random_state=42
        )
        
        timbre_speaker_clf = LogisticRegression(random_state=42, max_iter=1000)
        timbre_speaker_clf.fit(X_train, y_train)
        timbre_speaker_acc = timbre_speaker_clf.score(X_test, y_test)
        
        print(f"Timbre - Emotion classification accuracy: {timbre_emotion_acc:.3f}")
        print(f"Timbre - Speaker classification accuracy: {timbre_speaker_acc:.3f}")
        
        print(f"\n=== SUMMARY ===")
        print(f"Prosody vs Timbre for Emotion: {emotion_acc:.3f} vs {timbre_emotion_acc:.3f}")
        print(f"Prosody vs Timbre for Speaker: {speaker_acc:.3f} vs {timbre_speaker_acc:.3f}")
        
        if emotion_acc > timbre_emotion_acc:
            print("✓ Prosody features are BETTER for emotion classification!")
        else:
            print("✗ Timbre features are better for emotion classification")
            
        if speaker_acc < timbre_speaker_acc:
            print("✓ Prosody features are BETTER for privacy (lower speaker accuracy)!")
        else:
            print("✗ Timbre features are better for privacy")
            
    except FileNotFoundError:
        print("Timbre features not found, skipping comparison")
    
    print("\n=== CONCLUSION ===")
    print("Prosody features should be better for emotion classification (utility)")
    print("and worse for speaker classification (privacy) compared to timbre.")
    print("This makes them ideal for the flipped task: emotion (utility) vs speaker (privacy)")

if __name__ == "__main__":
    test_prosody_features()
