import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt
import random
from cnn_fashion_mnist import FashionCNN, device

# Class labels for FashionMNIST dataset in English
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


def visualize_dataset_samples(dataset, num_samples: int = 12, output_file: str = "fashion_mnist_samples.png"):
    """
    Displays a grid of random samples from the dataset with their corresponding class labels.
    """
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    fig.suptitle("FashionMNIST Dataset Samples", fontsize=16)

    indices = random.sample(range(len(dataset)), num_samples)

    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        ax = axes[i // 4, i % 4]
        # Remove channel dimension for grayscale plotting
        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(CLASS_NAMES[label], fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Dataset samples saved to '{output_file}'")
    plt.close()


def visualize_model_predictions(model_path: str = "model.pth", num_samples: int = 12, output_file: str = "prediction_results.png"):
    """
    Loads the trained model weights and plots test predictions with green/red titles for correct/incorrect predictions.
    """
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found. Run training first to generate model weights.")
        return

    # Load test dataset
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])
    test_dataset = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

    # Load model architecture and weights
    model = FashionCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle("FashionMNIST CNN Predictions (Green = Correct, Red = Incorrect)", fontsize=14)

    indices = random.sample(range(len(test_dataset)), num_samples)

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, actual_label = test_dataset[idx]
            input_tensor = image.unsqueeze(0).to(device)
            output = model(input_tensor)
            pred_label = output.argmax(1).item()

            ax = axes[i // 4, i % 4]
            ax.imshow(image.squeeze(), cmap="gray")
            ax.axis("off")

            is_correct = (pred_label == actual_label)
            color = "green" if is_correct else "red"
            title_text = f"Pred: {CLASS_NAMES[pred_label]}\nActual: {CLASS_NAMES[actual_label]}"
            ax.set_title(title_text, fontsize=10, color=color, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Model prediction visual saved to '{output_file}'")
    plt.close()


def main():
    print("Visualizing FashionMNIST Dataset...")
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])
    dataset = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    visualize_dataset_samples(dataset)

    print("\nVisualizing Model Predictions...")
    visualize_model_predictions()


if __name__ == "__main__":
    main()
