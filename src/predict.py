import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class SimpleCNN(nn.Module):
    """
    The same CNN architecture used during training.

    We keep the model definition here so we can:
    - Recreate the architecture
    - Load the saved weights (state_dict)
    - Run inference on a single image
    """
    def __init__(self):
        super().__init__()
        # Feature extractor layers
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)

        # Classifier head (expects features shaped (B, 32, 8, 8) after pooling)
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Tensor of shape (B, 3, 32, 32)

        Returns:
            logits: Tensor of shape (B, 10) - raw class scores.
        """
        x = F.relu(self.conv1(x))    # (B, 16, 32, 32)
        x = F.max_pool2d(x, 2)       # (B, 16, 16, 16)

        x = F.relu(self.conv2(x))    # (B, 32, 16, 16)
        x = F.max_pool2d(x, 2)       # (B, 32, 8, 8)

        x = x.view(x.size(0), -1)    # flatten -> (B, 32*8*8)
        x = self.fc(x)               # (B, 10) logits
        return x


def main():
    """
    CLI inference script.

    What this script does:
    1) Parse CLI arguments (model path + input image path)
    2) Load the checkpoint (weights + class names)
    3) Rebuild the model and load weights
    4) Preprocess the image to match training preprocessing
    5) Run inference (no gradients) and print predicted class

    Example:
        python src/predict.py --image images/dog.jpg
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/simplecnn_cifar10.pt")  # path to saved checkpoint
    ap.add_argument("--image", required=True)                         # path to input image
    args = ap.parse_args()

    # Use GPU if available, otherwise CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load checkpoint (stored by train.py)
    ckpt = torch.load(args.model, map_location=device)
    classes = ckpt["classes"]  # list mapping index -> class name

    # Recreate the model and load the trained weights
    model = SimpleCNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()  # important: inference mode

    # Preprocessing:
    # - Resize to 32x32 (CIFAR-10 size)
    # - Convert to tensor
    # - Normalize with CIFAR-10 mean/std (must match training)
    tf = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # Load image from disk and force RGB (ensures 3 channels)
    img = Image.open(args.image).convert("RGB")

    # Apply transforms and add batch dimension:
    # (3,32,32) -> (1,3,32,32)
    x = tf(img).unsqueeze(0).to(device)

    # Inference only (no gradients for speed/memory)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1).item()

    # Print predicted class name and label index
    print(f"Prediction: {classes[pred]} (label={pred})")


if __name__ == "__main__":
    # Entry point when running: python src/predict.py ...
    main()
