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


class InitialMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32 * 32 * 3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def train_model(model, train_loader, test_loader, epochs, lr, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    start = time.time()
    for epoch in range(epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)

        train_losses.append(tr_loss); test_losses.append(te_loss)
        train_accs.append(tr_acc); test_accs.append(te_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.1f}% | "
              f"Test Loss: {te_loss:.4f} Acc: {te_acc:.1f}%")

    elapsed = time.time() - start
    return train_losses, test_losses, train_accs, test_accs, elapsed


def plot_cnn_vs_mlp(path, epochs, cnn_results, mlp_results):
    cnn_train_losses, cnn_test_losses, cnn_train_accs, cnn_test_accs = cnn_results
    mlp_train_losses, mlp_test_losses, mlp_train_accs, mlp_test_accs = mlp_results

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("ImprovedCNN vs MLP - Comparison", fontsize=14, fontweight="bold")

    ax1.plot(epochs, cnn_train_accs, "b--", label="CNN Train", alpha=0.7)
    ax1.plot(epochs, cnn_test_accs, "b-", label="CNN Test")
    ax1.plot(epochs, mlp_train_accs, "r--", label="MLP Train", alpha=0.7)
    ax1.plot(epochs, mlp_test_accs, "r-", label="MLP Test")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, cnn_train_losses, "b--", label="CNN Train", alpha=0.7)
    ax2.plot(epochs, cnn_test_losses, "b-", label="CNN Test")
    ax2.plot(epochs, mlp_train_losses, "r--", label="MLP Train", alpha=0.7)
    ax2.plot(epochs, mlp_test_losses, "r-", label="MLP Test")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def visualize_cnn_filters(path, model):
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    fig.suptitle("ImprovedCNN - conv1 Filters", fontsize=14, fontweight="bold")

    weights = model.conv1.weight.detach().cpu()
    w_min, w_max = weights.min(), weights.max()
    weights = (weights - w_min) / (w_max - w_min + 1e-8)

    for i, ax in enumerate(axes.flat):
        filt = weights[i].permute(1, 2, 0).numpy()
        ax.imshow(filt)
        ax.axis("off")
        ax.set_title(f"F{i+1}", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def visualize_mlp_weights(path, model):
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    fig.suptitle("MLP - fc1 Weights (first 32 neurons as images)", fontsize=14, fontweight="bold")

    weights = model.fc1.weight.detach().cpu()

    for i, ax in enumerate(axes.flat):
        w = weights[i].view(3, 32, 32).permute(1, 2, 0)
        w = (w - w.min()) / (w.max() - w.min() + 1e-8)
        ax.imshow(w.numpy())
        ax.axis("off")
        ax.set_title(f"N{i+1}", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def estimate_model_memory_mb(model):
    return count_params(model) * 4 / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser(description="Task 2 - Comparison to MLP")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/task2")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.005, 0.001, 0.0005])
    parser.add_argument("--cnn-lr", type=float, default=0.001)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    output_dir = make_output_dir(args.output_dir)
    print("Device:", device)

    _, _, train_loader, test_loader = get_cifar10_loaders(args.data_dir, args.batch_size, args.num_workers)

    print("\nTraining ImprovedCNN baseline")
    cnn_model = ImprovedCNN().to(device)
    cnn_train_losses, cnn_test_losses, cnn_train_accs, cnn_test_accs, cnn_time = train_model(
        cnn_model, train_loader, test_loader, args.epochs, args.cnn_lr, device
    )

    print("\nMLP learning-rate grid search")
    best_lr = None
    best_acc = -1
    best_state = None
    lr_results = {}

    for lr in args.learning_rates:
        print(f"\nTraining MLP with lr={lr}")
        mlp = InitialMLP().to(device)
        tr_losses, te_losses, tr_accs, te_accs, elapsed = train_model(
            mlp, train_loader, test_loader, args.epochs, lr, device
        )
        lr_results[lr] = {
            "train_losses": tr_losses,
            "test_losses": te_losses,
            "train_accs": tr_accs,
            "test_accs": te_accs,
            "time_seconds": elapsed,
            "final_test_acc": te_accs[-1],
        }

        if te_accs[-1] > best_acc:
            best_acc = te_accs[-1]
            best_lr = lr
            best_state = copy.deepcopy(mlp.state_dict())

    mlp_model = InitialMLP().to(device)
    mlp_model.load_state_dict(best_state)
    mlp_results = lr_results[best_lr]

    epochs_range = range(1, args.epochs + 1)

    save_learning_curves(
        output_dir / "task2_mlp_learning_curves.png",
        f"InitialMLP - Learning Curves (best lr={best_lr})",
        epochs_range,
        mlp_results["train_losses"], mlp_results["test_losses"],
        mlp_results["train_accs"], mlp_results["test_accs"],
    )

    plot_cnn_vs_mlp(
        output_dir / "task2_cnn_vs_mlp.png",
        epochs_range,
        (cnn_train_losses, cnn_test_losses, cnn_train_accs, cnn_test_accs),
        (mlp_results["train_losses"], mlp_results["test_losses"], mlp_results["train_accs"], mlp_results["test_accs"]),
    )

    visualize_cnn_filters(output_dir / "task2_cnn_filters.png", cnn_model)
    visualize_mlp_weights(output_dir / "task2_mlp_weights.png", mlp_model)

    summary_path = output_dir / "task2_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Task 2 - CNN vs MLP Summary\n")
        f.write("===========================\n")
        f.write(f"Best MLP LR: {best_lr}\n")
        f.write(f"CNN params: {count_params(cnn_model):,}\n")
        f.write(f"MLP params: {count_params(mlp_model):,}\n")
        f.write(f"CNN estimated parameter memory: {estimate_model_memory_mb(cnn_model):.2f} MB\n")
        f.write(f"MLP estimated parameter memory: {estimate_model_memory_mb(mlp_model):.2f} MB\n")
        f.write(f"CNN training time: {cnn_time:.1f} seconds\n")
        f.write(f"Best MLP training time: {mlp_results['time_seconds']:.1f} seconds\n")
        f.write(f"CNN final test accuracy: {cnn_test_accs[-1]:.2f}%\n")
        f.write(f"MLP final test accuracy: {mlp_results['test_accs'][-1]:.2f}%\n\n")
        f.write("Learning-rate results:\n")
        for lr, res in lr_results.items():
            f.write(f"  lr={lr}: final test acc={res['final_test_acc']:.2f}%, time={res['time_seconds']:.1f}s\n")

    torch.save(cnn_model.state_dict(), output_dir / "improved_cnn_weights.pth")
    torch.save(mlp_model.state_dict(), output_dir / "mlp_weights.pth")

    print(f"\nBest MLP LR: {best_lr}")
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
