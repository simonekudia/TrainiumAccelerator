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
    dtype=X.dtype,
    buffer=nl.hbm,
  )

  c_in_pmax = nl.tile_size.pmax
  n_tiles_c_in = in_channels // c_in_pmax
  c_out_pmax = nl.tile_size.pmax
  n_tiles_c_out = out_channels // c_out_pmax

  X_reshaped = X.reshape((batch_size, in_channels, input_height, input_width))

  # loop over batch dimension first to reuse weights and bias data loaded in from HBM
  for b in nl.affine_range(batch_size):
    b_tile = nl.ndarray(shape = (n_tiles_c_out, nl.par_dim(c_out_pmax),1), dtype = bias.dtype, buffer = nl.sbuf)
    filter_t = nl.ndarray(shape= (n_tiles_c_out, nl.par_dim(c_out_pmax), n_tiles_c_in, c_in_pmax, filter_height, filter_width), dtype = W.dtype, buffer = nl.sbuf)
    for bl_out in nl.affine_range(n_tiles_c_out):
      # load bias tile for current output channel tile
      b_tile[bl_out, :] = nl.load(bias[bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax], dtype = X.dtype)
      for o_r in nl.affine_range(out_height):
        # initialize psum buffer to accumulate convolution for current output row tile
        res_psum = nl.zeros((c_out_pmax, out_width), dtype = nl.float32, buffer = nl.psum)
        input_tile = nl.ndarray(shape = (n_tiles_c_in, nl.par_dim(c_in_pmax), filter_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
        for bl_in in nl.affine_range(n_tiles_c_in):
            # load input tile for current input channel tile and output row tile
            input_tile[bl_in] = nl.load(X_reshaped[b, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, o_r: o_r + filter_height], dtype = X.dtype) 
            # load filter tile for current output and input channel tile
            filter_t[bl_out, :, bl_in, :, :] = nl.load(W[ bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,], dtype = W.dtype)
            for i in nl.affine_range(filter_height):
              for j in nl.affine_range(filter_width):
                filter_tile = nl.ndarray(shape = (c_in_pmax, c_out_pmax),dtype = W.dtype,buffer = nl.sbuf)
                # get filter for current i,j position, transpose it to prepare for matmul
                filter_tile[...] = filter_t[bl_out,:,bl_in, :, i, j]
                filter_tile_transpose = nisa.nc_transpose(filter_tile)

                img_tile = input_tile[bl_in, :, i, j: j + out_width]
                res_psum += nisa.nc_matmul(filter_tile_transpose, img_tile).reshape((c_out_pmax, out_width))
        # add bias to convolution result
        out_sbuf = nl.add(nl.copy(res_psum), b_tile[bl_out, :])
        # store output tile for current output channel and output row tile
        nl.store(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r], value = out_sbuf)

  return X_out  