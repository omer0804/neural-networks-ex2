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


class LargeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,   64,  3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64,  128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 512, 3, padding=1)
        self.fc1 = nn.Linear(512 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x)); x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CNNWithDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(3,   64,  3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64,  128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 512, 3, padding=1)
        self.fc1 = nn.Linear(512 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 10)
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x)); x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def train_model(model, train_loader, val_loader, epochs, lr, device, weight_decay=0.0):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        train_losses.append(tr_loss); val_losses.append(val_loss)
        train_accs.append(tr_acc); val_accs.append(val_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}%")

    return train_losses, val_losses, train_accs, val_accs


def plot_overfitting(path, epochs, train_losses, val_losses, train_accs, val_accs):
    save_learning_curves(
        path,
        "LargeCNN - Overfitting Analysis",
        epochs,
        train_losses, val_losses,
        train_accs, val_accs,
        test_label="Val",
    )


def plot_solutions(path, epochs, no_reg, dropout, weight_decay):
    no_train_losses, no_val_losses, no_train_accs, no_val_accs = no_reg
    do_train_losses, do_val_losses, do_train_accs, do_val_accs = dropout
    wd_train_losses, wd_val_losses, wd_train_accs, wd_val_accs = weight_decay

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Overfitting Solutions Comparison", fontsize=14, fontweight="bold")

    axes[0].plot(epochs, no_val_accs, label="No Regularization")
    axes[0].plot(epochs, do_val_accs, label="Dropout")
    axes[0].plot(epochs, wd_val_accs, label="Weight Decay")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Accuracy (%)")
    axes[0].set_title("Validation Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, no_val_losses, label="No Regularization")
    axes[1].plot(epochs, do_val_losses, label="Dropout")
    axes[1].plot(epochs, wd_val_losses, label="Weight Decay")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Loss")
    axes[1].set_title("Validation Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def detect_overfitting_epoch(train_accs, val_accs, val_losses, patience=2):
    # Simple heuristic: validation loss rises for several epochs while train accuracy keeps improving.
    for i in range(patience, len(val_losses)):
        loss_rising = all(val_losses[j] > val_losses[j - 1] for j in range(i - patience + 1, i + 1))
        train_improving = train_accs[i] > train_accs[i - patience]
        val_not_improving = val_accs[i] <= max(val_accs[:i])
        if loss_rising and train_improving and val_not_improving:
            return i + 1
    return None


def main():
    parser = argparse.ArgumentParser(description="Task 3 - Overfitting analysis")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/task3")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    output_dir = make_output_dir(args.output_dir)
    print("Device:", device)

    train_dataset, _, _, _ = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    val_size = 10000
    train_size = len(train_dataset) - val_size
    train_sub, val_sub = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_sub, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print("\nTraining LargeCNN without regularization")
    large_model = LargeCNN().to(device)
    no_reg = train_model(large_model, train_loader, val_loader, args.epochs, args.lr, device)

    print("\nTraining LargeCNN with Dropout")
    dropout_model = CNNWithDropout(p=args.dropout).to(device)
    dropout = train_model(dropout_model, train_loader, val_loader, args.epochs, args.lr, device)

    print("\nTraining LargeCNN with Weight Decay")
    wd_model = LargeCNN().to(device)
    weight_decay = train_model(wd_model, train_loader, val_loader, args.epochs, args.lr, device,
                               weight_decay=args.weight_decay)

    epochs_range = range(1, args.epochs + 1)
    plot_overfitting(output_dir / "task3_overfitting.png", epochs_range, *no_reg)
    plot_solutions(output_dir / "task3_solutions.png", epochs_range, no_reg, dropout, weight_decay)

    overfit_epoch = detect_overfitting_epoch(no_reg[2], no_reg[3], no_reg[1])
    summary_path = output_dir / "task3_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Task 3 - Overfitting Summary\n")
        f.write("============================\n")
        f.write(f"Estimated overfitting start epoch: {overfit_epoch}\n")
        f.write(f"No regularization final train acc: {no_reg[2][-1]:.2f}% | val acc: {no_reg[3][-1]:.2f}%\n")
        f.write(f"Dropout final train acc: {dropout[2][-1]:.2f}% | val acc: {dropout[3][-1]:.2f}%\n")
        f.write(f"Weight decay final train acc: {weight_decay[2][-1]:.2f}% | val acc: {weight_decay[3][-1]:.2f}%\n")

    torch.save(large_model.state_dict(), output_dir / "large_cnn_weights.pth")
    torch.save(dropout_model.state_dict(), output_dir / "dropout_cnn_weights.pth")
    torch.save(wd_model.state_dict(), output_dir / "weight_decay_cnn_weights.pth")

    print(f"\nEstimated overfitting start epoch: {overfit_epoch}")
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
