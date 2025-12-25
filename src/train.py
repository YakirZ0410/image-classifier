import os
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# CIFAR-10 class names in the same order as the dataset labels (0..9).
# We save this list into the checkpoint so inference can map predicted indices -> human-readable labels.
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


class SimpleCNN(nn.Module):
    """
    A small CNN for CIFAR-10 (32x32 RGB images).

    Architecture (high-level):
    - Conv(3 -> 16) + ReLU + MaxPool
    - Conv(16 -> 32) + ReLU + MaxPool
    - Flatten
    - Linear -> 10 logits (one score per class)

    Notes:
    - This model is intentionally simple and easy to understand.
    - It outputs raw logits (not probabilities). For prediction we typically use argmax over logits.
    """
    def __init__(self):
        super().__init__()
        # First feature extractor: learn basic low-level patterns (edges/colors) from RGB input.
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)

        # Second feature extractor: learn higher-level patterns from the first feature maps.
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        # After two 2x2 max-pools, spatial size goes: 32 -> 16 -> 8, so final tensor is (B, 32, 8, 8).
        # We flatten 32*8*8 = 2048 features into a classifier producing 10 outputs (CIFAR-10 classes).
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Tensor of shape (B, 3, 32, 32)

        Returns:
            logits: Tensor of shape (B, 10) containing raw class scores.
        """
        # Conv -> ReLU: apply learned filters + non-linearity
        x = F.relu(self.conv1(x))   # (B,16,32,32)

        # MaxPool: downsample spatially (keeps strongest activations; reduces compute and adds some invariance)
        x = F.max_pool2d(x, 2)      # (B,16,16,16)

        # Second conv block
        x = F.relu(self.conv2(x))   # (B,32,16,16)
        x = F.max_pool2d(x, 2)      # (B,32,8,8)

        # Flatten feature maps -> vector per sample
        x = x.view(x.size(0), -1)   # flatten -> (B, 32*8*8)

        # Final linear layer produces logits for 10 classes
        x = self.fc(x)              # (B,10) logits
        return x


@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    """
    Compute classification accuracy over a dataloader.

    This function:
    - Switches the model to eval mode (disables dropout, uses running stats in batchnorm if present)
    - Disables gradient tracking (faster + lower memory)
    - Iterates over the loader and counts correct predictions

    Args:
        model: PyTorch model that returns logits of shape (B, num_classes)
        loader: DataLoader providing (images, labels)
        device: "cpu" or "cuda"

    Returns:
        Accuracy as a float in [0, 1].
    """
    model.eval()
    correct = 0
    total = 0

    for xb, yb in loader:
        # Move batch to the same device as the model
        xb = xb.to(device)
        yb = yb.to(device)

        # Predicted class = index of the highest logit per sample
        preds = model(xb).argmax(dim=1)

        # Count matches
        correct += (preds == yb).sum().item()
        total += yb.size(0)

    # Restore train mode so the training loop that calls this function continues normally
    model.train()
    return correct / total


def main():
    """
    Train SimpleCNN on CIFAR-10 and save the best checkpoint.

    What this script does:
    1) Parse CLI arguments (epochs, batch size, lr, output path)
    2) Build train/test transforms (augmentation for train, deterministic for test)
    3) Download/load CIFAR-10 and create DataLoaders
    4) Train for N epochs
    5) Evaluate on the test set after each epoch
    6) Save a checkpoint when test accuracy improves ("best model")

    The saved checkpoint contains:
    - model_state: model weights (state_dict)
    - classes: CIFAR-10 label names (for inference)
    """
    ap = argparse.ArgumentParser()
    # CLI arguments make the script reusable without editing code
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="models/simplecnn_cifar10.pt")
    args = ap.parse_args()

    # Choose GPU if available, otherwise fall back to CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1) Transforms
    # Train: augmentation + normalization (helps generalization)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # Test: deterministic preprocessing (no augmentation), only normalization
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # 2) Datasets + Loaders
    # CIFAR-10 returns (image_tensor, label_index)
    train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=train_transform)
    test_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=test_transform)

    # Shuffle only the training loader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # 3) Model + Loss + Optimizer
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()  # standard loss for multi-class classification with logits
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 4) Train loop
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            # Standard training step:
            # 1) clear old gradients
            # 2) forward pass -> logits
            # 3) compute loss vs labels
            # 4) backward pass -> gradients
            # 5) optimizer step -> update weights
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            # Accumulate loss weighted by batch size, so we can compute average loss over the dataset
            running_loss += loss.item() * yb.size(0)

        # Average training loss per sample
        train_loss = running_loss / len(train_loader.dataset)

        # Evaluate on the test set
        test_acc = accuracy(model, test_loader, device)

        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | test_acc={test_acc:.4f}")

        # 5) Save best checkpoint (based on test accuracy)
        if test_acc > best_acc:
            best_acc = test_acc

            # Ensure the output directory exists (e.g., models/)
            os.makedirs(os.path.dirname(args.out), exist_ok=True)

            # Save weights + class names (useful for inference scripts)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": CIFAR10_CLASSES,
                },
                args.out
            )

    print(f"Done. Best test_acc={best_acc:.4f}")
    print(f"Saved to: {args.out}")


if __name__ == "__main__":
    # Entry point when running: python src/train.py ...
    main()
