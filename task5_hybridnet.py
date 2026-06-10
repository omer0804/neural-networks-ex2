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


class ImprovedCNN(nn.Module):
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


class HybridNet(nn.Module):
    # CNN feature extractor + deeper MLP classifier head.
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,   32,  3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32,  64,  3, padding=1)
        self.conv3 = nn.Conv2d(64,  128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)

        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x)); x = F.max_pool2d(x, 2)

        x = x.view(x.size(0), -1)

        x = self.dropout(F.relu(self.bn_fc1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn_fc2(self.fc2(x))))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


def train_model(model, train_loader, test_loader, epochs, lr, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    for epoch in range(epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(tr_loss); test_losses.append(te_loss)
        train_accs.append(tr_acc); test_accs.append(te_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.1f}% | "
              f"Test Loss: {te_loss:.4f} Acc: {te_acc:.1f}%")

    return train_losses, test_losses, train_accs, test_accs


def plot_comparison(path, epochs, cnn_results, hybrid_results):
    cnn_train_losses, cnn_test_losses, cnn_train_accs, cnn_test_accs = cnn_results
    h_train_losses, h_test_losses, h_train_accs, h_test_accs = hybrid_results

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("ImprovedCNN vs HybridNet", fontsize=14, fontweight="bold")

    ax1.plot(epochs, cnn_train_accs, "b--", label="CNN Train", alpha=0.7)
    ax1.plot(epochs, cnn_test_accs, "b-", label="CNN Test")
    ax1.plot(epochs, h_train_accs, "r--", label="Hybrid Train", alpha=0.7)
    ax1.plot(epochs, h_test_accs, "r-", label="Hybrid Test")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, cnn_train_losses, "b--", label="CNN Train", alpha=0.7)
    ax2.plot(epochs, cnn_test_losses, "b-", label="CNN Test")
    ax2.plot(epochs, h_train_losses, "r--", label="Hybrid Train", alpha=0.7)
    ax2.plot(epochs, h_test_losses, "r-", label="Hybrid Test")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Task 5 - Hybrid CNN-MLP network")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/task5")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    output_dir = make_output_dir(args.output_dir)
    print("Device:", device)

    _, _, train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    print("\nTraining ImprovedCNN baseline")
    cnn_model = ImprovedCNN().to(device)
    cnn_results = train_model(cnn_model, train_loader, test_loader, args.epochs, args.lr, device)

    print("\nTraining HybridNet")
    hybrid_model = HybridNet().to(device)
    hybrid_results = train_model(hybrid_model, train_loader, test_loader, args.epochs, args.lr, device)

    epochs_range = range(1, args.epochs + 1)
    plot_comparison(output_dir / "task5_comparison.png", epochs_range, cnn_results, hybrid_results)

    summary_path = output_dir / "task5_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Task 5 - HybridNet Summary\n")
        f.write("==========================\n")
        f.write(f"ImprovedCNN params: {count_params(cnn_model):,}\n")
        f.write(f"HybridNet params: {count_params(hybrid_model):,}\n")
        f.write(f"ImprovedCNN final test acc: {cnn_results[3][-1]:.2f}%\n")
        f.write(f"HybridNet final test acc: {hybrid_results[3][-1]:.2f}%\n")
        f.write(f"ImprovedCNN peak test acc: {max(cnn_results[3]):.2f}%\n")
        f.write(f"HybridNet peak test acc: {max(hybrid_results[3]):.2f}%\n")
        f.write("\nArchitecture intuition:\n")
        f.write("HybridNet uses CNN layers as a feature extractor and a deeper MLP classifier head for final classification.\n")

    torch.save(cnn_model.state_dict(), output_dir / "improved_cnn_weights.pth")
    torch.save(hybrid_model.state_dict(), output_dir / "hybrid_weights.pth")

    print(f"\nSaved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
