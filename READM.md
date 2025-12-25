# Image Classification with CNN (CIFAR-10)

End-to-end image classification project using PyTorch.

The project demonstrates:
- Building a CNN from scratch
- Training on CIFAR-10
- Data augmentation & normalization
- Model checkpointing
- Inference on real images via CLI

---

## Project Structure
```
image-classifier/
├── src/
│   ├── train.py
│   └── predict.py
├── models/
│   └── simplecnn_cifar10.pt
├── images/
│   └── dog.jpg
├── requirements.txt
└── README.md
```

---

## Setup
```bash
pip install -r requirements.txt
```
## Train
```bash
python src/train.py --epochs 10 --batch_size 64
```
## Predict
```bash
python src/predict.py --image images/dog.jpg
```
## Example output:
```
Prediction: dog (label=5)
```

---

## Dataset
CIFAR-10 (10 classes, 32×32 RGB images)

## Model
Custom CNN with:

- 2 convolutional layers
- ReLU + MaxPooling
- Fully connected classifier

Achieves ~70% test accuracy after 10 epochs.