import numpy as np
from utils import get_lenet
from load_mnist import load_mnist
from scipy.io import loadmat
from conv_net import convnet_forward
from init_convnet import init_convnet
import matplotlib.pyplot as plt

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
m_train = xtrain.shape[1]

batch_size = 1
layers[0]['batch_size'] = batch_size

img = xtest[:,0]
img = np.reshape(img, (28, 28), order='F')
plt.imshow(img.T, cmap='gray')
plt.show()

output = convnet_forward(params, layers, xtest[:,0:1])
output_1 = np.reshape(output[0]['data'], (28,28), order='F')

# Extract features from convolution layer (first layer)
conv_output = output[1]['data']

# Extract features from relu layer (second layer)
relu_output = output[2]['data']

# Visualization helper function
def visualize_features(feature_data, title):

    if feature_data.ndim == 2:
        H, W, num_filters = 24, 24, 20
        feature_data = feature_data.reshape(H, W, num_filters, order='F')

    elif feature_data.ndim == 4:
        feature_data = feature_data[:, :, :, 0]

    plt.figure(figsize=(10, 8))
    for i in range(20):
        plt.subplot(4, 5, i + 1)
        plt.imshow(feature_data[:, :, i], cmap='gray')            
        plt.axis('off')
        plt.title(f'F{i+1}', fontsize=8)
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

visualize_features(conv_output, 'Features from CONV Layer')
visualize_features(relu_output, 'Features from ReLU Layer')