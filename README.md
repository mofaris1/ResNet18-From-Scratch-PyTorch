# ResNet-18 Implementation from Scratch using PyTorch

## Overview
This project features a manual implementation of the ResNet-18 architecture to perform image classification on the CIFAR-10 dataset. Instead of using pre-defined models, this implementation builds the residual blocks and the full 18-layer network from the ground up using PyTorch, demonstrating a deep understanding of modern Convolutional Neural Network (CNN) architectures.

## Key Technical Features
- **Manual Residual Blocks:** Implemented `ResidualBlock` class with identity shortcuts (skip connections) to enable training of deeper networks.
- **Architecture Details:** Includes 2D Convolutions, Batch Normalization, Max Pooling, and Adaptive Average Pooling layers.
- **Data Pipeline:** Utilized `torchvision` for data augmentation (Random Crop, Horizontal Flip) and normalization.
- **Optimization:** Trained using the Adam optimizer and Cross-Entropy Loss, with tracking for both training and validation accuracies.

## Performance
- **Dataset:** CIFAR-10 (60,000 32x32 color images in 10 classes).
- **Visualization:** Includes loss and accuracy plots demonstrating model convergence over 20 epochs.

## Technologies Used
- PyTorch
- Torchvision
- Matplotlib (for visualization)
- Python
