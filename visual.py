import random
import matplotlib.pyplot as plt

def predict_and_plot_gride(model, dataset, classes, grid_size=3):
    model.eval()
    fig, axes = plt.subplot()