# Multimodal Emotion and Sarcasm Detection using Hybrid Quantum Neural Networks (HQNN)

An end-to-end multimodal deep learning pipeline that combines classical feature extraction architectures with parameterized quantum variational circuits to perform joint emotion recognition and sarcasm classification from video data.

---

## 📌 Abstract & Motivation
Interpreting human communication often requires decoding subtle, cross-modal contradictions—such as incongruity between vocal tone, spoken text, and facial gestures. While classical deep learning networks handle high-dimensional sensory inputs effectively, parameterized quantum neural circuits provide high expressibility and novel optimization landscapes in mapped Hilbert feature spaces. 

This repository implements a hybrid quantum-classical architecture that extracts unimodal representations across text, audio, and visual streams, fuses them, and passes the fused states into a parameterized quantum circuit for dual-target downstream inference: **Emotion Recognition** and **Sarcasm Detection**.

---

## 🏗️ System Architecture

The pipeline consists of three classical modality-specific extractors, a fusion module, and a quantum variational classifier:

### 1. Classical Feature Extraction
* **Text Modality:** Extracts context-aware semantic tokens from aligned transcripts using a pre-trained **BERT** model.
* **Audio Modality:** Extracts acoustic dynamics, pitch variations, and Mel-Frequency Cepstral Coefficients (MFCCs) using **Librosa**.
* **Visual Modality:** Segments spatial video frames, isolates facial regions of interest, and captures dynamic expressions using **OpenCV** and classical convolutional backbones.

### 2. Intermediate Fusion & Dimension Reduction
* Unimodal vectors are concatenated and passed through fully connected classical projection layers to compress the dense multimodal representation into a dimension suitable for state preparation.

### 3. Quantum Layer (PennyLane)
* **Quantum State Preparation:** Classical continuous features are encoded into qubit rotation angles via parameterized single-qubit gates ($R_x, R_y, R_z$).
* **Entangling & Variational Layers:** Strongly entangling layers (CNOT / CZ gates) introduce multi-qubit correlations, followed by trainable variational rotation layers.
* **Measurement & Readout:** Expectation values of Pauli-Z observables ($\langle \sigma_z \rangle$) are measured and mapped to classical output heads for classification.

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3.8+
* **Quantum Computing Framework:** PennyLane
* **Classical Machine Learning / DL:** PyTorch / TensorFlow, Scikit-Learn
* **Audio Processing:** Librosa
* **Computer Vision:** OpenCV (`opencv-python`)
* **Natural Language Processing:** HuggingFace Transformers

---
