import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from ucimlrepo import fetch_ucirepo
from PIL import Image
import matplotlib.pyplot as plt

def show(digit, save_path):
    img = Image.fromarray(((digit / 16) * 255).reshape(8, 8).astype(np.uint8))
    img.resize((160, 160), Image.Resampling.NEAREST).save(save_path)

def save_digit_samples(X, y, path="assets/handwritten_digits.png"):
    fig, axes = plt.subplots(2, 5, figsize=(8, 3.8), facecolor="black")
    for digit, ax in enumerate(axes.flat):
        idx = np.flatnonzero(y == digit)[0]   # first example of this digit
        ax.imshow(X[idx].reshape(8, 8), cmap="gray", vmin=0, vmax=16, interpolation="nearest")
        ax.set_title(str(digit), color="white")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="black")
    plt.close(fig)


def main():
    # digits contains 5620 8x8 images of digits 0-9 (pixel values 0-16)
    optical_recognition_of_handwritten_digits = fetch_ucirepo(id=80) 
      
    # data (as pandas dataframes) 
    digits = optical_recognition_of_handwritten_digits.data
    X = digits.features.to_numpy()
    y = digits.targets.to_numpy()
    
#    numbers = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
#    for i in range(len(numbers)):
#        show(digit=X[i], save_path=f"assets/handwritten_{numbers[i]}.png")

    save_digit_samples(X, y, path="assets/handwritten_digits.png")
    


if __name__ == "__main__":
    main()
