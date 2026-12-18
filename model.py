import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, x):
        return self.model(x)
