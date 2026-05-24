# Deep Learning Architectures (MLP, CNN, RNN/Seq2Seq) in PyTorch

This repository contains PyTorch implementations of foundational deep learning architectures. It demonstrates model design, training loops, optimization techniques, and evaluation metrics across three distinct data types: tabular, image, and sequence data.

---

## 🚀 Repository Structure

The project is structured into three main parts, coordinated by a global execution script:

```
├── main.py                # Main verification script executing all parts
├── part1_mlp.py           # Multi-Layer Perceptron (MLP) implementation
├── part2_cnn.py           # Convolutional Neural Network (CNN) implementation
├── part3_rnn.py           # Recurrent Neural Networks (RNN, LSTM, GRU) & Seq2Seq
├── best_mlp_model.pth     # Saved weights of the trained MLP model
├── data/                  # Local datasets directory (ignored in Git)
└── figures/               # Generated training curves and confusion matrices
```

---

## 🛠️ Implementations Overview

### Part 1: Tabular Data Classification (MLP)
* **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset (tabular, binary classification).
* **Key Features**:
  * Clean train/validation/test split with standard normalization (`StandardScaler`).
  * Custom `nn.Module` class implementing a Multi-Layer Perceptron (MLP).
  * Weight initialization comparison (Normal vs Constant vs Xavier Uniform).
  * Validation tracking and best weights checkpoint saving (`best_mlp_model.pth`).
  * Full metrics evaluation: Accuracy, Precision, Recall, F1-score, and confusion matrix visualization.

### Part 2: Image Classification (CNN LeNet vs MLP)
* **Dataset**: Fashion-MNIST (10-class grayscale fashion image classification).
* **Key Features**:
  * NumPy-like manual implementation of 2D cross-correlation and 2D max pooling with assertions verifying consistency against standard PyTorch layers (`nn.Conv2d` and `nn.MaxPool2d`).
  * Variation of the classical LeNet-5 architecture with optional 1x1 convolutions and pool-type switches.
  * Direct comparison of CNN spatial learning capabilities versus a standard dense MLP model.
  * Extraction and visualization of convolutional feature maps (filter activation tracking).

### Part 3: Sequence Modeling & Text Generation (RNN / LSTM / GRU / Seq2Seq)
* **Dataset**: Character-level sequence prediction.
* **Key Features**:
  * Sequence data generation (Next-token / Next-character prediction).
  * Custom sequence batch generator supporting Truncated Backpropagation Through Time (BPTT).
  * Implementation and perplexity analysis of standard RNN, LSTM, and GRU networks.
  * Gradient clipping to prevent exploding gradients.
  * Modular Encoder-Decoder architecture for Sequence-to-Sequence (Seq2Seq) learning.
  * Greedy decoding strategy implementation.

---

## 📈 Visualizations & Results

Training scripts generate several performance figures saved automatically in the `figures/` directory:
- **`figures/mlp_loss_curve.png`**: Training and validation cross-entropy loss over epochs.
- **`figures/confusion_matrix_mlp.png`**: Multi-class classification confusion matrix.
- **`figures/feature_maps.png`**: Visual representation of the first convolutional layer filter outputs.
- **`figures/rnn_loss_curves.png`**: Comparison curves highlighting training convergence speeds of RNN vs LSTM vs GRU.

---

## 🏃 Run the Project

### Prerequisites
Make sure PyTorch and other required libraries are installed:
```bash
pip install torch torchvision scikit-learn matplotlib seaborn numpy
```

### Run All Parts
To train and validate all models sequentially, run:
```bash
python main.py
```
This script will execute the models, output performance statistics, save checkpoints, and output summary confirmations.
