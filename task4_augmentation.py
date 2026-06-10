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


from PIL import Image
from sklearn.metrics import confusion_matrix


def denormalize_image(tensor):
    img = tensor.detach().cpu() / 2 + 0.5
    return img.clamp(0, 1)


def show_augmentation_demo(data_dir, output_path):
    raw_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transforms.ToTensor())
    idx = next(i for i, (_, label) in enumerate(raw_dataset) if label == 0)
    orig_img, _ = raw_dataset[idx]

    aug_transforms = {
        "Original": lambda x: x,
        "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
        "Random Crop": transforms.RandomCrop(32, padding=4),
        "Rotation": transforms.RandomRotation(20),
        "Resize/Zoom": transforms.Compose([
            transforms.Resize(40),
            transforms.CenterCrop(32),
        ]),
    }

    fig, axes = plt.subplots(1, len(aug_transforms), figsize=(15, 3))
    fig.suptitle("Augmentation Demonstration", fontsize=14, fontweight="bold")

    for ax, (name, transform) in zip(axes, aug_transforms.items()):
        img = transform(orig_img)
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title(name, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def get_class_subset(dataset, selected_classes):
    indices = [i for i, (_, label) in enumerate(dataset) if label in selected_classes]
    return Subset(dataset, indices)


class CNN2Class(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,  32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels_all = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, batch_preds = outputs.max(1)
        preds.extend(batch_preds.cpu().numpy())
        labels_all.extend(labels.numpy())
    return np.array(preds), np.array(labels_all)


def plot_confusion_matrix(ax, cm, title, labels):
    im = ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    return im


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


def plot_augmentation_results(path, epochs, base_test_accs, aug_test_accs,
                              base_cm, aug_cm, labels=("airplane", "automobile")):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Task 4 - Augmentation Analysis", fontsize=14, fontweight="bold")

    axes[0].plot(epochs, base_test_accs, "b-o", label="No Augmentation", markersize=4)
    axes[0].plot(epochs, aug_test_accs, "r-o", label="With Augmentation", markersize=4)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Test Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    plot_confusion_matrix(axes[1], base_cm, "No Augmentation", labels)
    plot_confusion_matrix(axes[2], aug_cm, "With Augmentation", labels)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Task 4 - Data augmentation")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./outputs/task4")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    output_dir = make_output_dir(args.output_dir)
    print("Device:", device)

    show_augmentation_demo(args.data_dir, output_dir / "task4_augmentation_demo.png")

    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    aug_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(15),
        transforms.Resize(36),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_base = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=base_transform)
    train_aug = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=aug_transform)
    test_dataset = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=base_transform)

    selected_classes = [0, 1]  # airplane, automobile
    train_base_sub = get_class_subset(train_base, selected_classes)
    train_aug_sub = get_class_subset(train_aug, selected_classes)
    test_sub = get_class_subset(test_dataset, selected_classes)

    train_base_loader = DataLoader(train_base_sub, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    train_aug_loader = DataLoader(train_aug_sub, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print("\nTraining without augmentation")
    base_model = CNN2Class().to(device)
    base_train_losses, base_test_losses, base_train_accs, base_test_accs = train_model(
        base_model, train_base_loader, test_loader, args.epochs, args.lr, device
    )

    print("\nTraining with augmentation")
    aug_model = CNN2Class().to(device)
    aug_train_losses, aug_test_losses, aug_train_accs, aug_test_accs = train_model(
        aug_model, train_aug_loader, test_loader, args.epochs, args.lr, device
    )

    base_preds, true_labels = predict_all(base_model, test_loader, device)
    aug_preds, _ = predict_all(aug_model, test_loader, device)

    base_cm = confusion_matrix(true_labels, base_preds)
    aug_cm = confusion_matrix(true_labels, aug_preds)

    epochs_range = range(1, args.epochs + 1)
    plot_augmentation_results(
        output_dir / "task4_results.png",
        epochs_range, base_test_accs, aug_test_accs, base_cm, aug_cm
    )

    summary_path = output_dir / "task4_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Task 4 - Augmentation Summary\n")
        f.write("=============================\n")
        f.write(f"No augmentation final test acc: {base_test_accs[-1]:.2f}%\n")
        f.write(f"With augmentation final test acc: {aug_test_accs[-1]:.2f}%\n")
        f.write(f"No augmentation peak test acc: {max(base_test_accs):.2f}%\n")
        f.write(f"With augmentation peak test acc: {max(aug_test_accs):.2f}%\n")
        f.write("Classes: airplane vs automobile\n")
        f.write("Transforms: horizontal flip, random crop, rotation, resize/zoom\n")

    torch.save(base_model.state_dict(), output_dir / "cnn2class_no_aug_weights.pth")
    torch.save(aug_model.state_dict(), output_dir / "cnn2class_aug_weights.pth")

    print(f"\nSaved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
