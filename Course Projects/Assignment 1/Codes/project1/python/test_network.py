import numpy as np
from utils import get_lenet
from load_mnist import load_mnist
from scipy.io import loadmat
from conv_net import convnet_forward
from init_convnet import init_convnet
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load the model architecture
layers = get_lenet()
params = init_convnet(layers)

# Load the network
data = loadmat('../results/lenet.mat')
params_raw = data['params']

for params_idx in range(len(params)):
    raw_w = params_raw[0,params_idx][0,0][0]
    raw_b = params_raw[0,params_idx][0,0][1]
    assert params[params_idx]['w'].shape == raw_w.shape, 'weights do not have the same shape'
    assert params[params_idx]['b'].shape == raw_b.shape, 'biases do not have the same shape'
    params[params_idx]['w'] = raw_w
    params[params_idx]['b'] = raw_b

# Load data
fullset = False
xtrain, ytrain, xvalidate, yvalidate, xtest, ytest = load_mnist(fullset)


# Testing the network
all_preds = []
for i in range(0, xtest.shape[1], 100):
    cptest, P = convnet_forward(params, layers, xtest[:,i:i+100], test=True)
    # The prediction is the class with the highest probability
    preds = np.argmax(P, axis = 0)
    all_preds.extend(preds)

# Convert to numpy array
all_preds = np.array(all_preds)

# Flatten ytest if it's 2D
y_true = np.array(ytest).flatten()

# Generate confusion matrix
cm = confusion_matrix(y_true, all_preds)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = np.arange(10))
disp.plot(cmap = plt.cm.Blues, xticks_rotation = 'horizontal')
plt.title("Confusion Matrix for LeNet on MNIST Test Set")
plt.show()

# Compute and print accuracy
accuracy = np.mean(all_preds == y_true)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Testing the network for real-world digit examples

from load_image import load_image

# Loading the images
test_data = []
test_data.append(load_image('../images/0.png'))
test_data.append(load_image('../images/2.png'))
test_data.append(load_image('../images/3.png'))
test_data.append(load_image('../images/4.png'))
test_data.append(load_image('../images/5.png'))
test_data.append(load_image('../images/6.png'))
test_data.append(load_image('../images/8.png'))
test_data.append(load_image('../images/9.png'))

# Adding the true label for each image
true_labels = []
true_labels.append(0)
true_labels.append(2)
true_labels.append(3)
true_labels.append(4)
true_labels.append(5)
true_labels.append(6)
true_labels.append(8)
true_labels.append(9)

# Passing images to the network
LeNet_Predictions = []
for i in range(len(test_data)):
    cptest, P = convnet_forward(params, layers, np.tile(test_data[i], (1, 100)), test=True)
    # The prediction is the class with the highest probability
    Predict = np.argmax(P[: , 0])
    LeNet_Predictions.append(Predict)

# Convert to numpy array
LeNet_Predictions = np.array(LeNet_Predictions)

# Print the LeNet prediction and compare it with true label
for i in range(len(LeNet_Predictions)):
    print(f"LeNet Prediction: {LeNet_Predictions[i]}, True Label: {true_labels[i]}")