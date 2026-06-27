import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import numpy as np
import random
import matplotlib.pyplot as plt


def main():

    print("Hello from vision-transformer-from-scratch!")
    # check torch and torchvision version
    print(f"torch version : {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")

    # set a device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # set a seed
    torch.manual_seed(42) # random number on cpou
    torch.cuda.manual_seed(42) # random number on GPU/CUDA
    random.seed(42) # python built-in module

    # Setting the hyperparameteres
    BATCH_SIZE = 128
    EPOCHS = 10
    LEARNING_RATE = 3e-4
    PATCH_SIZE = 4
    NUM_CLASSES = 10 # CIFAR dataset have 10 classes
    IMAGE_SIZE = 32
    CHANNELS = 3
    EMBED_DIM = 256
    NUM_HEADS = 8
    DEPTH = 6 # number of encoder blocks
    MLP_DIM = 512
    CROP_RATE = 0.1

    # Define Image Transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5), (0.5))
        # 1. Helps the model to converge faster
        # 2. Helps to make the numerical computations stable
    ])

    # Getting a dataset
    train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=transform) # load testing version from CIFAR10

    print(train_dataset, test_dataset)
    print(len(train_dataset), len(test_dataset))

    # Converting our datasets into dataloaders
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    # Let's check out what we're created
    print(f"DataLoader: {train_loader, test_loader}")
    print(f"Length of train_loader: {len(train_loader)} batches of {BATCH_SIZE}...")
    print(f"Length of test_loader: {len(test_loader)} batches of {BATCH_SIZE}...")

    ### Building Vision Transformer from Scratch


    
if __name__ == "__main__":
    main()