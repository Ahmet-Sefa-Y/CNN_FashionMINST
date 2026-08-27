import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt

# Device configuration (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FashionCNN(nn.Module):
    """
    Convolutional Neural Network for FashionMNIST Classification.
    Architecture:
      - Conv Layer 1: Conv2d(1 -> 32) + ReLU + MaxPool2d(2)
      - Conv Layer 2: Conv2d(32 -> 64) + ReLU + MaxPool2d(2)
      - Conv Layer 3: Conv2d(64 -> 128) + ReLU
      - Fully Connected Classifier: Linear(128*7*7 -> 128) + ReLU + Linear(128 -> 10)
    """
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        logits = self.classifier(x)
        return logits


def get_dataloaders(batch_size: int = 64, data_dir: str = "data"):
    """
    Downloads and splits the FashionMNIST dataset into Train, Validation, and Test dataloaders.
    """
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])

    full_train_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [50000, 10000],
        generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def train_epoch(dataloader: DataLoader, model: nn.Module, loss_fn: nn.Module, optimizer: torch.optim.Optimizer):
    """
    Trains the model for one epoch.
    """
    model.train()
    size = len(dataloader.dataset)
    
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            current = (batch + 1) * len(X)
            print(f"Loss: {loss.item():>7f} [{current:>5d}/{size:>5d}]")


def evaluate(dataloader: DataLoader, model: nn.Module, loss_fn: nn.Module, split_name: str = "Validation"):
    """
    Evaluates the model on validation or test dataset.
    Returns average loss and accuracy.
    """
    model.eval()
    size = len(dataloader.dataset)
    total_loss, correct = 0.0, 0.0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = loss_fn(pred, y)
            total_loss += loss.item() * X.size(0)
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    avg_loss = total_loss / size
    accuracy = (correct / size) * 100.0

    print(f"--- {split_name} Results ---")
    print(f"Accuracy: {accuracy:>0.2f}% | Avg Loss: {avg_loss:>8f}\n")
    return avg_loss, accuracy


def plot_metrics(epochs: int, accuracy_list: list, loss_list: list, lr_list: list,
                 learning_rate: float, batch_size: int, final_test_loss: float, final_test_acc: float,
                 output_file: str = "training_metrics.png"):
    """
    Plots training metrics (Accuracy, Loss, Learning Rate) and saves the figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Epochs vs Accuracy
    axes[0].plot(range(1, epochs + 1), accuracy_list, marker='o', color='b')
    axes[0].set_title("Epochs vs Validation Accuracy")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True)

    # Epochs vs Loss
    axes[1].plot(range(1, epochs + 1), loss_list, marker='o', color='r')
    axes[1].set_title("Epochs vs Validation Loss")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True)

    # Epochs vs Learning Rate
    axes[2].plot(range(1, epochs + 1), lr_list, marker='o', color='g')
    axes[2].set_title("Learning Rate Schedule")
    axes[2].set_xlabel("Epochs")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_yscale("log")
    axes[2].grid(True)

    fig.subplots_adjust(wspace=0.35, bottom=0.22)

    max_accuracy = max(accuracy_list) if accuracy_list else 0.0
    info_text = (
        f"Learning Rate: {learning_rate}\n"
        f"Epochs: {epochs}\n"
        f"Batch Size: {batch_size}\n"
        f"Max Val Accuracy: {max_accuracy:.2f}%\n"
        f"Final Test Accuracy: {final_test_acc:.2f}%\n"
        f"Final Test Loss: {final_test_loss:.4f}"
    )

    fig.text(0.98, 0.02, info_text, ha="right", va="bottom", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.5))

    plt.savefig(output_file, bbox_inches='tight')
    print(f"Metrics plot saved to '{output_file}'")
    plt.close()


def main():
    print(f"Using device: {device}")

    # Hyperparameters
    learning_rate = 15e-5
    batch_size = 64
    epochs = 5

    # Data Loaders
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size)
    print(f"Dataset split: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, Test={len(test_loader.dataset)}")

    # Model, Loss, Optimizer, Scheduler
    model = FashionCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5, min_lr=1e-6
    )

    accuracy_list = []
    loss_list = []
    lr_list = []

    # Training Loop
    for t in range(epochs):
        print(f"Epoch {t+1}/{epochs}\n-------------------------------")
        train_epoch(train_loader, model, loss_fn, optimizer)
        val_loss, val_acc = evaluate(val_loader, model, loss_fn, "Validation")

        scheduler.step(val_loss)

        loss_list.append(val_loss)
        accuracy_list.append(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]
        lr_list.append(current_lr)
        print(f"Current Learning Rate: {current_lr:.6f}\n")

    # Final Evaluation on Test Set
    final_test_loss, final_test_acc = evaluate(test_loader, model, loss_fn, "Final Test")

    # Save Model Weights
    model_save_path = "model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved successfully to '{model_save_path}'")

    # Plot Metrics
    plot_metrics(
        epochs=epochs,
        accuracy_list=accuracy_list,
        loss_list=loss_list,
        lr_list=lr_list,
        learning_rate=learning_rate,
        batch_size=batch_size,
        final_test_loss=final_test_loss,
        final_test_acc=final_test_acc,
        output_file="training_metrics.png"
    )

    print("Training process completed successfully!")


if __name__ == "__main__":
    main()
