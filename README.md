# Handwritten Digits Classification using MLP in PyTorch

## Dataset and Data Preparation
The dataset used here is the "Optical Recognition of Handwritten Digits" dataset taken from the UC Irvine Machine Learning Repository.
The dataset is loaded using the ucimlrepo library in python, and then split into training, validation, and testing sets (2867, 956, 1797).
Link to dataset page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

## Model Configuration
The model is a basic multi-layer perceptron written as a class called MLP which can be found in model.py.
It takes parameters: in_features which is the number of features per sample, out_features which is the number of output neurons and in this case the number of classes, and hidden_neurons (a python list where each element corresponds to a hidden layer and the number of elements is the number of hidden layers).


![Training history](assets/training_graph.png)
![Confusion Matrix](assets/confusion_matrix.png)
