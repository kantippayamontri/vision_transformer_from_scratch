import torch


def train(model, loader, optimizer, criterion, device):
    # Set the model of the model into training
    model.train()

    total_loss, correct = 0, 0

    for x, y in loader:
        # Moving (Sending) our data into the target device
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        # 1. Forward pass (model outputs raw logits)
        out = model(x)
        # 2. Calculate loss (per batch)
        loss = criterion(out, y)
        # 3. Perform backpropagation
        loss.backward()
        # 4. Perform Gradient Descent
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
    # You have to scale the loss (Normalization step to make the loss general across all batches)
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()  # Set the model of the model into evaluation
    correct = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            correct += (out.argmax(dim=1) == y).sum().item()

    return correct / len(loader.dataset)
