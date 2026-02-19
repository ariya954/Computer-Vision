import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from conv_net import convnet_forward
from init_convnet import init_convnet
from scipy.io import loadmat
from utils import get_lenet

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

def preprocess_image(image_path):
    """Reads and converts an image to grayscale."""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, img

def segment_digits(gray_image):
    """Find and return bounding boxes of digits in the grayscaled image."""

    # Threshold to get binary image
    _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  

    # Find contours (each countour corresponds to a potential digit)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours left-to-right
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    bounding_boxes = sorted(bounding_boxes, key = lambda x: x[0])
    
    return binary, bounding_boxes

def extract_and_prepare_digit(binary, bounding_box):
    """Extract digit region, pad, resize to 28x28, and normalize for CNN."""

    x, y, w, h = bounding_box
    digit = binary[y:y+h, x:x+w]

    # Add padding to make it square
    pad = abs(h - w) // 2
    if h > w:
        digit = cv2.copyMakeBorder(digit, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    else:
        digit = cv2.copyMakeBorder(digit, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)

    # Resize to 28x28
    digit = cv2.resize(digit, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize and reshape to (28*28, 1)
    digit = digit.astype(np.float32) / 255.0
    digit = digit.reshape(-1, 1, order='F')

    return digit

def recognize_digits(image_path): 
    gray_image, original_image = preprocess_image(image_path)
    binary, bounding_boxes = segment_digits(gray_image)

    # Passing images to the network
    LeNet_Predictions = []
    for i, bounding_box in enumerate(bounding_boxes):
        digit = extract_and_prepare_digit(binary, bounding_box)
        _, P = convnet_forward(params, layers, np.tile(digit, (1, 100)), test=True)
        # The prediction is the class with the highest probability
        Predict = np.argmax(P[: , 0])
        LeNet_Predictions.append(Predict)

    plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Predicted Digits: {LeNet_Predictions}")
    plt.axis('off')
    plt.show()

for file_name in os.listdir('../images/'):
    if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        LeNet_Predictions = recognize_digits('../images/' + file_name)