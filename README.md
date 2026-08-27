# FashionMNIST Classification using Convolutional Neural Networks (CNN)

A PyTorch implementation of a Convolutional Neural Network (CNN) for image classification on the **FashionMNIST** dataset. This repository includes modular scripts for dataset loading, training with a learning rate scheduler, evaluation, and visual performance reporting.

---

## 📌 Features

- **Custom CNN Architecture**: 3 Convolutional blocks followed by dense classification layers.
- **Dynamic Device Detection**: Automatic CUDA (GPU) acceleration with CPU fallback.
- **Validation Split & Scheduler**: Random split into Train (50,000), Validation (10,000), and Test (10,000) sets with dynamic learning rate adjustment via `ReduceLROnPlateau`.
- **Metrics Export**: Saves training loss, validation accuracy, and learning rate progress as high-resolution plots (`training_metrics.png`).
- **Visualization Suite**: Scripts to visualize dataset samples and plot model predictions with color-coded results (green for correct, red for incorrect).

---

## 🛠️ Architecture

| Layer | Type | Configuration | Output Shape |
|---|---|---|---|
| **Input** | Image | 1 Channel, 28x28 | `(1, 28, 28)` |
| **Conv Block 1** | Conv2D + ReLU + MaxPool2D | 32 Filters, Kernel 3x3, Padding 1, MaxPool 2x2 | `(32, 14, 14)` |
| **Conv Block 2** | Conv2D + ReLU + MaxPool2D | 64 Filters, Kernel 3x3, Padding 1, MaxPool 2x2 | `(64, 7, 7)` |
| **Conv Block 3** | Conv2D + ReLU | 128 Filters, Kernel 3x3, Padding 1 | `(128, 7, 7)` |
| **Flatten** | Reshape | Flatten feature map | `(6272)` |
| **FC 1** | Linear + ReLU | 6272 -> 128 | `(128)` |
| **FC 2 (Output)** | Linear | 128 -> 10 Classes | `(10)` |

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### 1. Train the CNN Model

Run the training script to train the model, evaluate on validation and test sets, save model weights (`model.pth`), and generate metric plots (`training_metrics.png`):

```bash
python cnn_fashion_mnist.py
```

### 2. Visualize Samples and Model Predictions

Run the visualization script to inspect dataset images (`fashion_mnist_samples.png`) and test model predictions against ground truth labels (`prediction_results.png`):

```bash
python visualize_fashion_mnist.py
```

---

## 📁 Repository Structure

```text
.
├── cnn_fashion_mnist.py        # Main CNN model definition, training, and evaluation script
├── visualize_fashion_mnist.py  # Dataset sample and prediction visualization script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git ignore rules
```

---

## 📊 Dataset Overview

The **FashionMNIST** dataset contains 70,000 grayscale images of 28x28 pixels across 10 categories:

1. `T-shirt/top`
2. `Trouser`
3. `Pullover`
4. `Dress`
5. `Coat`
6. `Sandal`
7. `Shirt`
8. `Sneaker`
9. `Bag`
10. `Ankle boot`

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more details.
