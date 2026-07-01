import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from model import VisionTransFormer
from train import evaluate, train
from visual import predict_and_plot_grid


def main():

    print("Hello from vision-transformer-from-scratch!")
    # check torch and torchvision version
    print(f"torch version : {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")

    # set a device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # set a seed
    torch.manual_seed(42)  # random number on cpu
    torch.cuda.manual_seed(42)  # random number on GPU/CUDA
    random.seed(42)  # python built-in module

    # Setting the hyperparameteres
    BATCH_SIZE = 128
    EPOCHS = 10 # try increasing to 30
    LEARNING_RATE = 3e-4
    PATCH_SIZE = 4
    NUM_CLASSES = 10  # CIFAR dataset have 10 classes
    IMAGE_SIZE = 32 # try increase to 224
    CHANNELS = 3
    EMBED_DIM = 256
    NUM_HEADS = 8
    DEPTH = 6  # number of encoder blocks
    MLP_DIM = 512
    DROP_RATE = 0.1

    # Define Image Transformations
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5), (0.5)),
            # 1. Helps the model to converge faster
            # 2. Helps to make the numerical computations stable
        ]
    )

    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5), (0.5)),
        ]
    )

    # Getting a dataset
    train_dataset = datasets.CIFAR10(
        root="data", train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root="data", train=False, download=True, transform=transform
    )  # load testing version from CIFAR10

    print(train_dataset, test_dataset)
    print(len(train_dataset), len(test_dataset))

    # Converting our datasets into dataloaders
    train_loader = DataLoader(
        dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    # Let's check out what we're created
    print(f"DataLoader: {train_loader, test_loader}")
    print(f"Length of train_loader: {len(train_loader)} batches of {BATCH_SIZE}...")
    print(f"Length of test_loader: {len(test_loader)} batches of {BATCH_SIZE}...")

    # Instatiate a model
    model = VisionTransFormer(
        IMAGE_SIZE,
        PATCH_SIZE,
        CHANNELS,
        NUM_CLASSES,
        EMBED_DIM,
        DEPTH,
        NUM_HEADS,
        MLP_DIM,
        DROP_RATE,
    ).to(device)
    print("Load Model Succesful.")
    print(model)

    # Defining a Loss function and an optimizer
    criterion = nn.CrossEntropyLoss()  # Measure how wrong our model is
    optimizer = torch.optim.Adam(
        params=model.parameters(),  # update our's model parameters to try and reduce the loss
        lr=LEARNING_RATE,
    )

    print(criterion)
    print(optimizer)

    # Training
    train_accuracies, test_accuracies = [], []

    for epoch in tqdm(range(EPOCHS)):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        test_acc = evaluate(model, test_loader, device)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        print(
            f"Epoch: {epoch}/{EPOCHS}, Train Loss: {train_loss:.4f}, Train acc: {train_acc:.4f}, Test acc: {test_acc}"
        )

    print(test_accuracies)  # print a list of test_acc for each epochs

    # Plot accuracy
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(test_accuracies, label="Test Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Training and Test Accuracy")
    plt.show()

    predict_and_plot_grid(
        model=model, dataset=test_dataset, classes=train_dataset.classes
    )


if __name__ == "__main__":
    main()
