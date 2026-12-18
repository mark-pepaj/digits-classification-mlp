import torch
import torch.optim as optim
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt

from model import MLP
from plot import plot_history, plot_confusion_matrix


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_neurons = [16]
    num_classes = 10

    digits = fetch_ucirepo(id=80).data
    X = digits.features.to_numpy()
    y = digits.targets.to_numpy().ravel()
    X_test = torch.tensor(X[3823:], dtype=torch.float32) / 16
    y_test = torch.tensor(y[3823:], dtype=torch.long)

    model = MLP(in_features=X.shape[1], out_features=num_classes, hidden_neurons=hidden_neurons)
    model.load_state_dict(torch.load("trained_weights.pt", map_location=device))
    model.to(device)
    model.eval()

    cm = model.evaluate(X_test, y_test)
    plot_confusion_matrix(cm)
    plt.show()


if __name__ == "__main__":
    main()
