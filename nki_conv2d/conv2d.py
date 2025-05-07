import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal


"""
Performs a 2D convolution operation using NKI.
Args:
    X: Input tensor of shape (batch_size, in_channels, input_height, input_width).
    W: Weight tensor of shape (out_channels, in_channels, filter_height, filter_width).
    bias: Bias tensor of shape (out_channels).
Returns:
    out_tensor: The result of the 2D convolution operation, with shape 
                (batch_size, out_channels, output_height, output_width).
Note:
    For ease of implementation, you can expect the inputs to abide by the following restrictions
    - filter_height == filter_width
    - input_channels % 128 == 0
    - output_channels % 128 == 0
"""
@nki.jit
def conv2d_nki(X, W, bias):
    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, in_channels_, filter_height, filter_width = W.shape
    out_channels_ = bias.shape[0]

    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1

    # Initialize output array
    X_out = nl.ndarray(
        shape=(batch_size, out_channels, out_height, out_width),
        dtype=nl.bfloat16,
        buffer=nl.hbm,
    )

    # YOUR CODE HERE

    max_p = nl.tile_size.pmax

    i_b, i_oc, i_ic, i_kh, i_kw, i_oh, i_ow = np.mgrid[
        0:batch_size,
        0:out_channels,
        0:in_channels,
        0:filter_height,
        0:filter_width,
        0:out_height,
        0:out_width
    ]
    
    X_tile = nl.load(X[i_b, i_ic, i_oh + i_kh, i_ow + i_kw], dtype=nl.bfloat16)
    W_tile = nl.load(W[i_oc, i_ic, i_kh, i_kw], dtype=nl.bfloat16)

    out = np.sum(X_tile * W_tile, axis=[2,3,4])

    out += bias[i_oc]

    nl.store(X_out[i_b, i_oc, i_oh, i_ow], out)

    return X_out



"""
    X_reshaped = X.reshape(in_channels, batch_size, input_height, input_width)
    W_reshaped = W.reshape(in_channels, filter_height * filter_width, out_channels)

    for i_c in nl.affine_range(0, in_channels, max_p):
        for i in nl.affine_range(out_height):
            for j in nl.affine_range(out_width):
                x_tile = nl.load(X[i_c: i_c + max_p, :, i : i + filter_height, j : j + filter_width])
                w_tile = nl.load(W[i_c: i_c + max_p])
                x_tile = nl.reshape
                c_tile = nl.dot(x_tile, w_tile)
                nl.store(X_out[:, :, i, j], c_tile)

"""

    