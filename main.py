import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt

from model import MLP
from plot import plot_history, plot_confusion_matrix

# metadata 
#print(optical_recognition_of_handwritten_digits.metadata) 
# variable information 
#print(optical_recognition_of_handwritten_digits.variables) 

def show(digit):
    Image.fromarray(((digit / 16) * 255).reshape(8, 8).astype(np.uint8)).show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_neurons = [16]
    lr = 1e-3
    num_epochs=250
    batch_size=64
    log_interval = 10
    loss_threshold = 1e-4
    num_classes = 10


    # digits contains 5620 8x8 images of digits 0-9 (pixel values 0-16)
    optical_recognition_of_handwritten_digits = fetch_ucirepo(id=80) 
      
    # data (as pandas dataframes) 
    digits = optical_recognition_of_handwritten_digits.data
    X = digits.features.to_numpy()
    y = digits.targets.to_numpy().ravel()

    X_train, X_val, X_test = X[:2867], X[2867:3823], X[3823:]
    y_train, y_val, y_test = y[:2867], y[2867:3823], y[3823:]

    # divide by 16 since pixels have values in the range [0, 16]
    # this normalizes all the values so that they are between [0, 1]
    X_train = torch.tensor(X_train, dtype=torch.float32) / 16
    X_val   = torch.tensor(X_val,   dtype=torch.float32) / 16
    X_test  = torch.tensor(X_test,  dtype=torch.float32) / 16

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val   = torch.tensor(y_val,   dtype=torch.long)
    y_test  = torch.tensor(y_test,  dtype=torch.long)

    X_val, y_val = X_val.to(device), y_val.to(device)
    X_test = X_test.to(device)

    train_ds = TensorDataset(X_train, y_train)
    model = MLP(in_features=X_train.shape[1], out_features=num_classes, hidden_neurons=hidden_neurons).to(device)

    history = model.fit(train_ds=train_ds, X_val=X_val, y_val=y_val, num_epochs=num_epochs, device=device)
    torch.save(model.state_dict(), "trained_weights.pt")
    cm = model.evaluate(X_test, y_test)


    plot_history(history,     save_path="assets/training_graph.png")
    plot_confusion_matrix(cm, save_path="assets/confusion_matrix.png")


if __name__ == "__main__":
    main()
