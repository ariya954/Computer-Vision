import numpy as np

def relu_forward(input_data):
    output = {
        'height': input_data['height'],
        'width': input_data['width'],
        'channel': input_data['channel'],
        'batch_size': input_data['batch_size'],
    }

    output['data'] = np.maximum(0, input_data['data'])
    
    return output

def relu_backward(output, input_data, layer):

    # Gradient from next layer
    d_out = output['diff']

    # Create mask where input was > 0
    relu_mask = (input_data['data'] > 0).astype(getattr(d_out, 'dtype', None))

    # Ensure same shape
    if d_out.shape != relu_mask.shape:
        d_out = d_out.reshape(relu_mask.shape)

    # Back propagate only where input > 0
    input_od = d_out * relu_mask

    return input_od