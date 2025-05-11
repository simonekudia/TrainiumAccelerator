import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal

# NKI_EXAMPLE_21_BEGIN
@nki.jit
def nki_matmul_fully_optimized_(
    lhsT,
    rhs,
    # Meta-parameters
    TILES_IN_BLOCK_M=16,
    TILES_IN_BLOCK_N=2,
    TILES_IN_BLOCK_K=8,
):
  """NKI kernel to compute a large matrix multiplication efficiently by
     blocking all dimensions and doing layout optimization.

  Args:
      lhsT: an input tensor of shape [K,M], where K is a multiple of 128 *
        TILES_IN_BLOCK_K and M is a multiple of 128 * TILES_IN_BLOCK_M.  It is the
        left-hand-side argument of the matrix multiplication, delivered transposed
        for optimal performance.
      rhs: an input tensor of shape [K,N],  where K is a multiple of 128 *
        TILES_IN_BLOCK_K and N is a multiple of 512 * TILES_IN_BLOCK_N.  It is
        the right-hand-side argument of the matrix multiplication.
      TILES_IN_BLOCK_*: meta parameters to control blocking dimensions
  Returns:
      result: the resulting output tensor of shape [M,N]
  """

  K, M = lhsT.shape
  K_, N = rhs.shape
  assert K == K_, "lhsT and rhs must have the same contraction dimension"
  result = nl.ndarray((M, N), dtype=lhsT.dtype, buffer=nl.hbm)

  TILE_M = nl.tile_size.gemm_stationary_fmax  # 128
  TILE_K = nl.tile_size.pmax  # 128
  TILE_N = nl.tile_size.gemm_moving_fmax  # 512

  BLOCK_M = TILE_M * TILES_IN_BLOCK_M
  BLOCK_N = TILE_N * TILES_IN_BLOCK_N
  BLOCK_K = TILE_K * TILES_IN_BLOCK_K

  # the size has to be multiple of block size
  assert M % BLOCK_M == 0, f'{M} % {BLOCK_M} != 0'
  assert N % BLOCK_N == 0, f'{N} % {BLOCK_N} != 0'
  assert K % BLOCK_K == 0, f'{K} % {BLOCK_K} != 0'

  NUM_BLOCK_M = M // BLOCK_M
  NUM_BLOCK_N = N // BLOCK_N
  NUM_BLOCK_K = K // BLOCK_K

  # Blocking N dimension (the RHS free dimension)
  for n in nl.affine_range(NUM_BLOCK_N):
    result_tiles = nl.zeros((NUM_BLOCK_M, TILES_IN_BLOCK_M, TILES_IN_BLOCK_N,
                             nl.par_dim(TILE_M), TILE_N),
                            dtype=lhsT.dtype,
                            buffer=nl.sbuf)

    # Blocking K dimension (the contraction dimension)
    # Use `sequential_range` because we do not want the compiler to change this loop by, 
    # for example, vectorizing it
    for k in nl.sequential_range(NUM_BLOCK_K):
      # Loading tiles from rhs
      # setting the load tile to `TILE_K x BLOCK_SIZE_N` to optimize DMA performance
      i_rhs = nl.mgrid[0:TILE_K, 0:BLOCK_N]
      rhs_tiles = nl.ndarray((TILES_IN_BLOCK_K, nl.par_dim(TILE_K), BLOCK_N),
                             dtype=rhs.dtype,
                             buffer=nl.sbuf)

      for bk_r in nl.affine_range(TILES_IN_BLOCK_K):
        rhs_tiles[bk_r, i_rhs.p, i_rhs.x] = nl.load(
            rhs[(TILES_IN_BLOCK_K * k + bk_r) * TILE_K + i_rhs.p,
                BLOCK_N * n + i_rhs.x])

      # Blocking M dimension (the LHS free dimension)
      for m in nl.affine_range(NUM_BLOCK_M):
        # Loading tiles from lhsT
        i_lhsT = nl.mgrid[0:TILE_K, 0:BLOCK_M]
        lhsT_tiles = nl.ndarray((TILES_IN_BLOCK_K, nl.par_dim(TILE_K), BLOCK_M),
                                dtype=lhsT.dtype,
                                buffer=nl.sbuf)
        for bk_l in nl.affine_range(TILES_IN_BLOCK_K):
          lhsT_tiles[bk_l, i_lhsT.p, i_lhsT.x] = nl.load(
              lhsT[(TILES_IN_BLOCK_K * k + bk_l) * TILE_K + i_lhsT.p,
                   BLOCK_M * m + i_lhsT.x])

        # Do matmul with all tiles in the blocks
        i_lhsT_mm = nl.mgrid[0:TILE_K, 0:TILE_M]
        i_rhs_mm = nl.mgrid[0:TILE_K, 0:TILE_N]
        i_res_mm = nl.mgrid[0:TILE_M, 0:TILE_N]
        for bn in nl.affine_range(TILES_IN_BLOCK_N):
          for bm in nl.affine_range(TILES_IN_BLOCK_M):
            res_tile = nl.zeros((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)

            for bk in nl.affine_range(TILES_IN_BLOCK_K):
              res_tile[...] += nisa.nc_matmul(
                  lhsT_tiles[bk, i_lhsT_mm.p, bm * TILE_M + i_lhsT_mm.x],
                  rhs_tiles[bk, i_rhs_mm.p, bn * TILE_N + i_rhs_mm.x])

            # Accumulate on corresponding SBUF tile
            result_tiles[m, bm, bn, i_res_mm.p,
                         i_res_mm.x] += res_tile[i_res_mm.p, i_res_mm.x]

    # Copying the result from SBUF to HBM
    for m in nl.affine_range(NUM_BLOCK_M):
      for bm in nl.affine_range(TILES_IN_BLOCK_M):
        i_res = nl.mgrid[0:TILE_K, 0:TILE_N]
        i_res_packed = nl.mgrid[0:TILE_K, 0:BLOCK_N]
        result_packed = nl.ndarray((TILE_K, BLOCK_N),
                                   dtype=result_tiles.dtype,
                                   buffer=nl.sbuf)

        # coalesce result tiles for better DMA performance
        for bn in nl.affine_range(TILES_IN_BLOCK_N):
          result_packed[i_res.p,
                        bn * TILE_N + i_res.x] = nl.copy(result_tiles[m, bm, bn,
                                                                      i_res.p,
                                                                      i_res.x])
        nl.store(result[(TILES_IN_BLOCK_M * m + bm) * TILE_K + i_res_packed.p,
                        BLOCK_N * n + i_res_packed.x],
                 value=result_packed[i_res_packed.p, i_res_packed.x])

  return result
# NKI_EXAMPLE_21_END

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
  in_sz = input_width // 2


  free_dim_max = input_height // 2

  #in_free_dim = input_height * input_width
  #tile_in = c_in_pmax * in_free_dim
  #blocks_in = in_channels * in_free_dim // tile_in

  X_reshaped = X.reshape((batch_size, in_channels, input_height, input_width))
  W_reshaped = W.reshape((filter_height, filter_width, in_channels, out_channels))
  bias_reshaped = bias.reshape((n_tiles_c_out, c_out_pmax))

  for b in nl.affine_range(batch_size):
    b_tile = nl.ndarray(shape = (n_tiles_c_out, nl.par_dim(c_out_pmax),1), dtype = bias.dtype, buffer = nl.sbuf)
    filter_t = nl.ndarray(shape= (n_tiles_c_out, nl.par_dim(c_out_pmax), n_tiles_c_in, c_in_pmax, filter_height, filter_width), dtype = W.dtype, buffer = nl.sbuf)
    for bl_out in nl.affine_range(n_tiles_c_out):
      b_tile[bl_out, :] = nl.load(bias[bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax], dtype = X.dtype)
      #out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
      for o_r in nl.affine_range(out_height):
        #out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
        res_psum = nl.zeros((c_out_pmax, out_width), dtype = nl.float32, buffer = nl.psum)
        input_tile = nl.ndarray(shape = (n_tiles_c_in, nl.par_dim(c_in_pmax), filter_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
        for bl_in in nl.affine_range(n_tiles_c_in):
            #input_tile = nl.ndarray(shape = (c_in_pmax, filter_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
            input_tile[bl_in] = nl.load(X_reshaped[b, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, o_r: o_r + filter_height], dtype = X.dtype) 
            filter_t[bl_out, :, bl_in, :, :] = nl.load(W[ bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,], dtype = W.dtype)
            #filter_t = nl.ndarray(shape= (c_out_pmax, c_in_pmax, filter_height, filter_width), dtype = W.dtype, buffer = nl.sbuf)
            #filter_t[...] = nl.load(W[ bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,], dtype = W.dtype)
      
            for i in nl.affine_range(filter_height):
              for j in nl.affine_range(filter_width):
                
                filter_tile = nl.ndarray(shape = (c_in_pmax, c_out_pmax),dtype = W.dtype,buffer = nl.sbuf)
                filter_tile[...] = filter_t[bl_out,:,bl_in, :, i, j]
                filter_tile_transpose = nisa.nc_transpose(filter_tile)


                #filter_tile[...] = nl.load(W[bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax,  bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,i, j], dtype = W.dtype)
                #filter_tile[...] = nl.load(W_reshaped[i, j, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax], dtype = W.dtype)
                #img_tile = nl.ndarray(shape = (c_in_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
                img_tile = input_tile[bl_in, :, i, j: j + out_width]
                res_psum += nisa.nc_matmul(filter_tile_transpose, img_tile).reshape((c_out_pmax, out_width))
        out_sbuf = nl.add(nl.copy(res_psum), b_tile[bl_out, :])
        #out_sbuf[:, :] = nl.add(out_sbuf[:, :], nl.copy(res_psum))
        #out_sbuf = nl.add(out_sbuf, b_t)
        nl.store(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r], value = out_sbuf)

  return X_out  


  """
  in_sz = out_width // 2
  for b in nl.affine_range(batch_size):
    #X[b].reshape((blocks_in, nl.par_dim(tile_in), in_free_dim))
    for bl_out in nl.affine_range(n_tiles_c_out):
      b_t = nl.load(bias[bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax], dtype = X.dtype)
      b_t = b_t.reshape((c_out_pmax, 1))
      #out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
      for o_r in nl.affine_range(out_height):
        out_sbuf = nl.zeros((c_out_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
        res_psum = nl.zeros((c_out_pmax, out_width), dtype = nl.float32, buffer = nl.psum)
        for bl_in in nl.affine_range(n_tiles_c_in):
            
            input_tile = nl.ndarray(shape = (c_in_pmax, filter_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
            input_tile[...] = nl.load(X_reshaped[b, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, o_r: o_r + filter_height], dtype = X.dtype) 
            filter_t = nl.ndarray(shape= (c_out_pmax, c_in_pmax, filter_height, filter_width), dtype = W.dtype, buffer = nl.sbuf)
            filter_t[...] = nl.load(W[ bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,], dtype = W.dtype)
            for bl_w in nl.affine_range(0, input_width, in_sz ):
              #o_w_tile = min(in_sz, out_width-bl_w)
              for i in nl.affine_range(filter_height):
                for j in nl.affine_range(filter_width):
                
                  filter_tile = nl.ndarray(shape = (c_in_pmax, c_out_pmax),dtype = W.dtype,buffer = nl.sbuf)
                  filter_tile[...] = filter_t[:, :, i, j]
                  filter_tile_transpose = nisa.nc_transpose(filter_tile)

                  #filter_tile[...] = nl.load(W[bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax,  bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax,i, j], dtype = W.dtype)
                  #filter_tile[...] = nl.load(W_reshaped[i, j, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax], dtype = W.dtype)
                  #img_tile = nl.ndarray(shape = (c_in_pmax, out_width), dtype = X.dtype, buffer = nl.sbuf)
                  img_tile = input_tile[:, i, bl_w+j: bl_w+j+ in_sz]
                  res_psum[:,bl_w: bl_w + in_sz ] += nisa.nc_matmul(filter_tile_transpose, img_tile).reshape((c_out_pmax, in_sz))
        out_sbuf[...] = nl.add(nl.copy(res_psum), b_t)
        #out_sbuf[:, :] = nl.add(out_sbuf[:, :], nl.copy(res_psum))
        #out_sbuf = nl.add(out_sbuf, b_t)
        nl.store(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r], value = out_sbuf)

  return X_out  """