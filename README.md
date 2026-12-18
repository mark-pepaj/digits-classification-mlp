# Handwritten Digits Classification using MLP in PyTorch

## Dataset and Data Preparation
The dataset used here is the "Optical Recognition of Handwritten Digits" dataset taken from the UC Irvine Machine Learning Repository.
The dataset is loaded using the ucimlrepo library in python, and then split into training, validation, and testing sets (2867, 956, 1797).

Link to dataset page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

Below is a look at some samples from the dataset:
<p align="center">
  <img src="assets/handwritten_digits.png" alt="handwritten zero" width="500">
</p>



## Model Configuration
The model is a basic multi-layer perceptron written as a class called MLP which can be found in model.py.
It takes parameters: in_features which is the number of features per sample, out_features which is the number of output neurons and in this case the number of classes, and hidden_neurons (a python list where each element corresponds to a hidden layer and the number of elements is the number of hidden layers).

## Results
With a single hidden layer containing 16 neurons, the model achieves a best validation accuracy of 98.43% and a testing accuracy of 95.49%.

The graph below shows the training/validation loss and accuracy during training.
<p align="center">
  <img src="assets/training_graph.png" alt="Training history" width="500">
</p>

Below is the confusion matrix of the model's predictions on the test set.
It's interesting to take a look at which images the model got confused on and how often it got confused.
For example, class 7 was confused for class 9 on nine occasions.
This makes sense since the digits 7 and 9 are fairly similar, especially when writen by hand.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="confusion_matrix" width="500">
</p>



## Conclusions
Handwritten digit classification is a problem from the early days of machine learning and aritificial intelligence and for that reason I think it can be a good place to start.
This project helped me get a little more familiar with PyTorch and preparing datasets for training.
