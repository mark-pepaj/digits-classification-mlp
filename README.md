# Handwritten Digits Classification using MLP in PyTorch

## Quick Start
Before I go into the details, below are instructions on how to train and test the model out yourself:
1. Clone the repo
- `git clone https://github.com/mark-pepaj/digits-classification-mlp.git`
- `cd digits-classification-mlp`
2. Create and activate a python virtual environment
- `python -m venv .venv`
- `source .venv/bin/activate`
- `pip install -r requirements.txt`
3. Train the model
- `python train.py`
4. Test the model and view the confusion matrix
- `python test.py`
5. You can change the hyper-paremeters used for training in `train.py` such as hidden_neurons, batch_size, num_epochs, lr (learning rate), log_interval, etc.


## Dataset and Data Preparation
The dataset used here is the "Optical Recognition of Handwritten Digits" dataset taken from the UC Irvine Machine Learning Repository.
The dataset is loaded using the ucimlrepo library in python, and then split into training, validation, and testing sets (2867, 956, 1797).

Link to dataset page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

Below is a look at some samples from the dataset:
<p align="center">
  <img src="assets/handwritten_digits.png" alt="handwritten zero" width="600">
</p>


## The Model
The model is a basic multi-layer perceptron written as a class called MLP which can be found in model.py.
It takes parameters: in_features which is the number of features per sample, out_features which is the number of output neurons and in this case the number of classes, and hidden_neurons (a python list where each element corresponds to a hidden layer and the number of elements is the number of hidden layers).

## Training
After testing various configurations for the model, the best results were achieved using the following setup:
- Hidden layers:  1 
- Hidden neurons: 16 
- Batch size:     32
- Learning rate:  1e-3
- Loss threshold: 1e-4
- Max Epochs:     250

These hyper-parameters were not chosen arbitrarily but on the considerations that the data is fairly small and shouldn't require a large model or many iterations to learn it.

(note about hardware: most of training was done using a CUDA enabled GPU (RTX 3060) but I also did some training on a 2012 Thinkpad X230 with no issues)

Below is a screenshot taken from the training log:
<p align="center">
  <img src="assets/training_log.png" alt="training log" width="600">
</p>

The training log shows the training accuracy and loss, and validation accuracy and loss (if validation set is provided) for every epoch.
When training finishes, the best validation accuracy is shown and the weights from that epoch are restored.
Lastly, the model's testing accuracy is shown.


## Results
With a single hidden layer containing 16 neurons, the model achieved a best validation accuracy of 98.22% at epoch 120 and a testing accuracy of 95.83%.

The graph below shows the training/validation loss and accuracy during training.
It is clear that even with a basic model, the dataset can be learned rather quickly and with a steady curve.
To be fair, images here are only 8x8 pixels big and each digit is represented equally in the dataset.
That is to say, that this is not a difficult dataset for the model to learn.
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
While training the model to get a good classification accuracy isn't difficult, this project helped me get a little more familiar with PyTorch and preparing datasets for training.
Moreover, it is useful to view graphs of the model's training history and confusion matrix after testing to understand where the model may have trouble learning, and what can be done to help it.
For future work I'd like to experiment with more complicated architectures, such as the CNN, with larger datasets of images.
