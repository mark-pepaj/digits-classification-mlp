import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix
import copy


class MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_neurons):
        super().__init__()

        layers = []
        prev = in_features
        for h in hidden_neurons:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        layers.append(nn.Linear(prev, out_features))

        self.model = nn.Sequential(*layers)

        self.hidden_neurons = hidden_neurons
        self.num_classes = out_features

    def forward(self, x):
        return self.model(x)

    def fit(self, train_ds, X_val=None, y_val=None, batch_size=32, num_epochs=100, lr=1e-3, log_interval=10, loss_threshold=1e-4, optimizer=None, device="cpu"):
        self.to(device)

        print(f"Using device:   {device}")
        print(f"Hidden Neurons: {self.hidden_neurons}")
        print(f"Learning Rate:  {lr}")
        print(f"Max Epochs:     {num_epochs}")
        print(f"Batch Size:     {batch_size}")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        if optimizer is None:
            optimizer = optim.AdamW(self.model.parameters(), lr=lr)

        if X_val is not None and y_val is not None:
            X_val, y_val = X_val.to(device), y_val.to(device)
        best_val_acc = -1.0
        best_epoch = None
        best_state = None

        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        for epoch in range(num_epochs):
            total_loss = 0.0
            correct = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = self(xb)
                loss = F.cross_entropy(out, yb)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.detach() * len(xb)
                correct += (out.argmax(dim=1) == yb).sum()

            train_acc = (correct / len(train_ds)).item()
            avg_loss  = (total_loss / len(train_ds)).item()
            history["train_acc"].append(train_acc)
            history["train_loss"].append(avg_loss)

            if X_val is not None and y_val is not None:
                with torch.no_grad():
                    val_out = self(X_val)

                    val_loss = F.cross_entropy(val_out, y_val).item()
                    val_acc = (val_out.argmax(dim=1) == y_val).float().mean().item()
                    
                    history["val_loss"].append(val_loss)
                    history["val_acc"].append(val_acc)
                    
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch   = epoch
                    best_state = copy.deepcopy(self.state_dict())

            done = avg_loss <= loss_threshold
            
            if epoch % log_interval == 0 or epoch == num_epochs -1 or done:
                msg = f"Epoch {epoch}: train_accuracy = {train_acc:.4f} | train_loss = {avg_loss:.4f}"
                if X_val is not None and y_val is not None:
                    msg += f" | val_accuracy = {val_acc:.4f} | val_loss = {val_loss:.4f}"
                print(msg)

            if done:
                break
        
        if best_state is not None:
            self.load_state_dict(best_state)
            print(f"Restored best weights: epoch {best_epoch}, val_accuracy = {best_val_acc:.4f}")

        return history


    @torch.no_grad()
    def predict(self, X):
        device = next(self.parameters()).device
        return self(X.to(device)).argmax(dim=1).cpu()

    
    def accuracy(self, X, y):
        return (self.predict(X) == y.cpu()).float().mean().item()

    
    def evaluate(self, X, y):
        cm = confusion_matrix(y.cpu(), self.predict(X), labels=list(range(self.num_classes)))
        print(f"test_accuracy: {cm.trace() / cm.sum():.4f}")
        return cm

