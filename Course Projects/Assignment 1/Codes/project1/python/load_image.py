import numpy as np
from PIL import Image

def load_image(img_path):
    """
    Load and preprocess an image for LeNet / MNIST-style CNN.
    - Converts to grayscale
    - Resizes to 28x28
    - Normalizes to [0, 1]
    - Reshapes to match network input shape: (784, 1)
    """
    # Load and convert to grayscale
    img = Image.open(img_path).convert('L')

    # Resize to 28x28 (MNIST format)
    img = img.resize((28, 28))

    # Convert to numpy and normalize
    img = np.array(img).astype(np.float32) / 255.0

    # Invert colors if needed (MNIST digits are white on black)
    if np.mean(img) > 0.5:  # heuristic: image is white background, dark digit
        img = 1.0 - img

    # Flatten to (784, 1)
    img = img.reshape(-1, 1)

    return img