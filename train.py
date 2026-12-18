import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from ucimlrepo import fetch_ucirepo # to import the dataset
#from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split # to split the dataset
from sklearn.metrics import confusion_matrix
from PIL import Image

from model import MLP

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
    num_epochs=100
    batch_size=32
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
      
   
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = MLP(in_features=X_train.shape[1], out_features=num_classes, hidden_neurons=hidden_neurons).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    print(f"Using device:   {device}")
    print(f"Hidden Neurons: {hidden_neurons}")
    print(f"Learning Rate:  {lr}")
    print(f"Max Epochs:     {num_epochs}")
    print(f"Batch Size:     {batch_size}")
          
    for epoch in range(num_epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if loss.item() <= loss_threshold:
            break
        
        if epoch % log_interval == 0:
            with torch.no_grad():
                preds = model(X_val)
                preds = torch.argmax(preds, dim=1)
                accuracy = (preds == y_val).float().mean()
                print(f"Epoch {epoch}: loss = {loss.item():.4f}  val_accuracy = {accuracy.item():.4f}")
                

    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).cpu()

    cm = confusion_matrix(y_test, preds, labels=list(range(10)))
    print(cm)
    print(f"Final accuracy: {(preds == y_test).float().mean():.4f} at epoch {epoch}")


if __name__ == "__main__":
    main()
