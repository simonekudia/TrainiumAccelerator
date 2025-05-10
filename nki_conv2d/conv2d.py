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

  filter_size = filter_height * filter_width

    # Initialize output array
  X_out = nl.ndarray(
    shape=(batch_size, out_channels, out_height, out_width),
    dtype=X.dtype,
    buffer=nl.hbm,
  )

  c_in_pmax = nl.tile_size.pmax
  n_tiles_c_in = in_channels // c_in_pmax
  c_out_pmax = nl.tile_size.pmax
  n_tiles_c_out = out_channels // c_out_pmax

  tiles_test = in_channels * input_height // c_in_pmax


  free_dim_max = input_height // 2

  #in_free_dim = input_height * input_width
  #tile_in = c_in_pmax * in_free_dim
  #blocks_in = in_channels * in_free_dim // tile_in

  X_reshaped = X.reshape((batch_size, in_channels, input_height, input_width))
  W_reshaped = W.reshape((filter_height, filter_width, in_channels, out_channels))

  for b in nl.affine_range(batch_size):
    #X[b].reshape((blocks_in, nl.par_dim(tile_in), in_free_dim))
    for bl_out in nl.affine_range(n_tiles_c_out):
      b_t = nl.load(bias[bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax])
      b_t = b_t.reshape((c_out_pmax, 1))
      #out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
      for o_r in nl.affine_range(out_height):
        out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
        res_psum = nl.zeros((c_out_pmax, out_width), dtype = nl.float32, buffer = nl.psum)
        for bl_in in nl.affine_range(n_tiles_c_in):
            input_tile = nl.ndarray(shape = (c_in_pmax, filter_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
            input_tile[...] = nl.load(X_reshaped[b, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, o_r: o_r + filter_height]) 
            for i in nl.affine_range(filter_height):
              for j in nl.affine_range(filter_width):
                filter_tile = nl.ndarray(shape = (c_in_pmax, c_out_pmax),dtype = W.dtype,buffer = nl.sbuf)
                filter_tile[...] = nl.load(W_reshaped[i, j, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax])
                img_tile = nl.ndarray(shape = (c_in_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
                img_tile[...] = input_tile[:, i, j:j + out_width]
                res_psum += nisa.nc_matmul(filter_tile, img_tile).reshape((c_out_pmax, out_width))
        res_sbuf = nl.copy(res_psum)
        res_sbuf = res_sbuf.reshape((c_out_pmax, out_width))
        #out_t = nl.load(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r])
        out_sbuf[:, :] = nl.add(out_sbuf[:, :], res_sbuf)
        out_sbuf = nl.add(out_sbuf, b_t)
        nl.store(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r], value = out_sbuf)

  return X_out  