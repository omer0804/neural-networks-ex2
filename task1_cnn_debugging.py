"""
Standalone script generated from neural_networks_ex2_final.ipynb.

Run example:
    python taskX_name.py --epochs 15 --batch-size 128

Outputs are saved under ./outputs/taskX by default.
"""

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_cifar10_loaders(data_dir="./data", batch_size=128, num_workers=2):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_dataset, test_dataset, train_loader, test_loader


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_one_epoch(model, loader, optimizer, criterion, device, collect_gradients=False):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    gradient_norms = {}

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        if collect_gradients:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    gradient_norms.setdefault(name, []).append(param.grad.norm().item())

        optimizer.step()

        running_loss += loss.item()
        _, pred = outputs.max(1)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / len(loader)
    acc = 100.0 * correct / total
    if collect_gradients:
        return avg_loss, acc, gradient_norms
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, pred = outputs.max(1)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / len(loader), 100.0 * correct / total


def save_learning_curves(path, title, epochs, train_losses, test_losses, train_accs, test_accs,
                         test_label="Test"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, test_losses, "r-o", label=f"{test_label} Loss", markersize=4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, "b-o", label="Train Accuracy", markersize=4)
    ax2.plot(epochs, test_accs, "r-o", label=f"{test_label} Accuracy", markersize=4)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_output_dir(path):
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


class InitialCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,   32,  3, padding=1)
        self.conv2 = nn.Conv2d(32,  64,  3, padding=1)
        self.conv3 = nn.Conv2d(64,  128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.fc1 = nn.Linear(256 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        # Original bug: sigmoid creates vanishing gradients in the deep CNN.
        x = torch.sigmoid(self.conv1(x)); x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = torch.sigmoid(self.conv4(x)); x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = torch.sigmoid(self.fc1(x))
        return self.fc2(x)


class ImprovedCNN(nn.Module):
    # Fix: sigmoid -> ReLU, and one added BatchNorm2d layer after conv1.
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,   32,  3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32,  64,  3, padding=1)
        self.conv3 = nn.Conv2d(64,  128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.fc1 = nn.Linear(256 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x)); x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_model(model, train_loader, test_loader, epochs, lr, device, collect_gradients=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    gradient_norms_per_epoch = []

    for epoch in range(epochs):
        if collect_gradients:
            tr_loss, tr_acc, grad_norms = train_one_epoch(
                model, train_loader, optimizer, criterion, device, collect_gradients=True
            )
            gradient_norms_per_epoch.append(grad_norms)
        else:
            tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)

        te_loss, te_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(tr_loss); test_losses.append(te_loss)
        train_accs.append(tr_acc); test_accs.append(te_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.1f}% | "
              f"Test Loss: {te_loss:.4f} Acc: {te_acc:.1f}%")

    return train_losses, test_losses, train_accs, test_accs, gradient_norms_per_epoch


def plot_gradient_magnitudes(path, title, gradient_norms_per_epoch):
    layer_names = [k for k in gradient_norms_per_epoch[0].keys() if "weight" in k]
    epochs_range = range(1, len(gradient_norms_per_epoch) + 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    for name in layer_names:
        avg_per_epoch = [np.mean(gradient_norms_per_epoch[e][name]) for e in range(len(gradient_norms_per_epoch))]
        ax.plot(epochs_range, avg_per_epoch, marker="o", markersize=3, label=name)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Gradient Norm")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(path, epochs, init_results, imp_results):
    init_train_losses, init_test_losses, init_train_accs, init_test_accs = init_results
    imp_train_losses, imp_test_losses, imp_train_accs, imp_test_accs = imp_results

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("InitialCNN vs ImprovedCNN", fontsize=14, fontweight="bold")

    axes[0].plot(epochs, init_train_accs, "b--", label="Initial Train", alpha=0.7)
    axes[0].plot(epochs, init_test_accs, "b-", label="Initial Test")
    axes[0].plot(epochs, imp_train_accs, "r--", label="Improved Train", alpha=0.7)
    axes[0].plot(epochs, imp_test_accs, "r-", label="Improved Test")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, init_train_losses, "b--", label="Initial Train", alpha=0.7)
    axes[1].plot(epochs, init_test_losses, "b-", label="Initial Test")
    axes[1].plot(epochs, imp_train_losses, "r--", label="Improved Train", alpha=0.7)
    axes[1].plot(epochs, imp_test_losses, "r-", label="Improved Test")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Task 1 - CNN debugging")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/task1")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    output_dir = make_output_dir(args.output_dir)
    print("Device:", device)

    _, _, train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    print("\nTraining InitialCNN")
    initial_model = InitialCNN().to(device)
    init_train_losses, init_test_losses, init_train_accs, init_test_accs, init_grads = train_model(
        initial_model, train_loader, test_loader, args.epochs, args.lr, device, collect_gradients=True
    )

    print("\nTraining ImprovedCNN")
    improved_model = ImprovedCNN().to(device)
    imp_train_losses, imp_test_losses, imp_train_accs, imp_test_accs, imp_grads = train_model(
        improved_model, train_loader, test_loader, args.epochs, args.lr, device, collect_gradients=True
    )

    epochs_range = range(1, args.epochs + 1)

    save_learning_curves(
        output_dir / "task1_initial_learning_curves.png",
        "InitialCNN - Learning Curves",
        epochs_range, init_train_losses, init_test_losses, init_train_accs, init_test_accs
    )
    plot_gradient_magnitudes(output_dir / "task1_initial_gradients.png",
                             "InitialCNN - Gradient Magnitudes", init_grads)

    save_learning_curves(
        output_dir / "task1_improved_learning_curves.png",
        "ImprovedCNN - Learning Curves",
        epochs_range, imp_train_losses, imp_test_losses, imp_train_accs, imp_test_accs
    )
    plot_gradient_magnitudes(output_dir / "task1_improved_gradients.png",
                             "ImprovedCNN - Gradient Magnitudes", imp_grads)

    plot_comparison(
        output_dir / "task1_initial_vs_improved.png",
        epochs_range,
        (init_train_losses, init_test_losses, init_train_accs, init_test_accs),
        (imp_train_losses, imp_test_losses, imp_train_accs, imp_test_accs)
    )

    torch.save(initial_model.state_dict(), output_dir / "initial_cnn_weights.pth")
    torch.save(improved_model.state_dict(), output_dir / "improved_cnn_weights.pth")

    print("\nSummary")
    print(f"InitialCNN:  Train Loss={init_train_losses[-1]:.4f}, Train Acc={init_train_accs[-1]:.2f}%, Test Acc={init_test_accs[-1]:.2f}%")
    print(f"ImprovedCNN: Train Loss={imp_train_losses[-1]:.4f}, Train Acc={imp_train_accs[-1]:.2f}%, Test Acc={imp_test_accs[-1]:.2f}%")
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
