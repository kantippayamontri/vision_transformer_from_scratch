import random

import matplotlib.pyplot as plt
import numpy as np
import torch


def predict_and_plot_grid(
    model,
    dataset,
    classes,
    grid_size=3,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    model.eval()
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(9, 9))
    for i in range(grid_size):
        for j in range(grid_size):
            idx = random.randint(0, len(dataset) - 1)
            img, true_label = dataset[idx]
            input_tensor = img.unsqueeze(dim=0).to(device)
            with torch.inference_mode():  # make inference time faster
                output = model(input_tensor)  # model make prediction
                _, predicted = torch.max(output.data, 1)
            img = (
                img / 2 + 0.5
            )  # Unormalize our images to be able to plot them with matplotlib
            npimg = img.cpu().numpy()  # need to move to cpu -> np always work on cpu
            axes[i, j].imshow(np.transpose(npimg, (1, 2, 0)))
            truth = classes[true_label] == classes[predicted.item()]
            if truth:
                color = "g"
            else:
                color = "r"
            axes[i, j].set_title(
                f"Truth: {classes[true_label]}\n, Predicted: {classes[predicted.item()]}",
                fontsize=10,
                color=color,
            )
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.show()
