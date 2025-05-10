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

@nki.jit
def nki_transpose(in_tensor):
    """NKI kernel to transpose a 2D tensor.

    Args:
        in_tensor: an input tensor of shape [#rows, #cols]

    Returns:
        out_tensor: an output (transposed) tensor of shape [#cols, #rows]
    """
    i_rows, i_cols = in_tensor.shape
    o_rows, o_cols = i_cols, i_rows

    out_tensor = nl.ndarray((o_rows, o_cols), dtype=in_tensor.dtype, buffer=nl.sbuf)

    max_p = nl.tile_size.pmax
    # YOUR CODE HERE
    for p in nl.affine_range(0, i_rows, max_p):
      for f in nl.affine_range(0, i_cols, max_p):

        in_tile = in_tensor[p:min(p+max_p, i_rows), f:min(f+max_p, i_cols)]
        tile = nl.load_transpose2d(in_tile)
        out_tensor[f:min(f+max_p, i_cols), p:min(p+max_p, i_rows)] = tile
    return out_tensor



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
      out_sbuf = nl.zeros((c_out_pmax, out_height, out_width), dtype = X.dtype, buffer = nl.sbuf)
      for bl_in in nl.affine_range(n_tiles_c_in):
        for bl_ih in nl.affine_range(0, input_height, free_dim_max):
          """input_tile = nl.ndarray(
            shape = (c_in_pmax, input_height, input_width),
            dtype = X.dtype,
            buffer = nl.sbuf
          )"""
          #input_tile[...] = nl.load(X_reshaped[b, bl_in])
          
          input_tile = nl.load(X_reshaped[b, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, bl_ih: bl_ih + free_dim_max])
          res_psum = nl.zeros((c_out_pmax, out_width), dtype = nl.float32, buffer = nl.psum)
          for o_r in nl.affine_range(min(out_height, bl_ih + free_dim_max )):
            
            for i in nl.affine_range(filter_height):
              for j in nl.affine_range(filter_width):
                filter_tile = nl.ndarray(shape = (c_in_pmax, c_out_pmax),dtype = W.dtype,buffer = nl.sbuf)
                #filter_tile = nl.load(W_reshaped[:, :,bl_in, :, bl_out, :])
                filter_tile[...] = nl.load(W_reshaped[i, j, bl_in * c_in_pmax: (bl_in + 1) * c_in_pmax, bl_out * c_out_pmax: (bl_out + 1) * c_out_pmax,])
                #filter_tile = filter_tile.reshape((filter_height, filter_width, c_in_pmax, c_out_pmax))
                print(filter_tile.shape)
                print(filter_tile)
                #input_tile.reshape((c_in_pmax, input_height, input_width))
                print(input_tile.shape)

                valid_height = (i + o_r) < (bl_ih - filter_height + 1)
                img_tile = input_tile[:, i+o_r: i+o_r+1, j:j + out_width]

                res_psum += nisa.nc_matmul(filter_tile, img_tile, mask=valid_height).reshape((c_out_pmax, out_width))
            res_sbuf = nl.copy(res_psum)
            res_sbuf = res_sbuf.reshape((c_out_pmax, out_width))
            #out_t = nl.load(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax, o_r])
            out_sbuf[:, o_r, :] = nl.add(out_sbuf[:, o_r, :], res_sbuf)
    
      #out_t = nl.load(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax])
      #print("out", out_t.shape)
      b_t = nl.load(bias[bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax])
      b_t = b_t.reshape((c_out_pmax, 1, 1))
      out_sbuf = nl.add(out_sbuf, b_t)
      nl.store(X_out[b, bl_out*c_out_pmax: (bl_out + 1) * c_out_pmax], value = out_sbuf)

  return X_out  



  """
  X.reshaped = X.reshape((in_channels, batch_size, input_height, input_width))
  W_reshaped = W.reshape((in_channels, filter_height * filter_width, out_channels))
  max_p = nl.tile_size.pmax
  
  for out_tile in nl.affine_range(0, out_channels, max_p):
    res_sbuf = nl.zeros((batch_size, nl.par_dim(max_p), out_height, out_width), dtype = X.dtype, buffer = nl.sbuf)
    for in_tile in nl.affine_range(0, in_channels, max_p):
      for ih_tile in nl.affine_range(0, input_height, max_p):
        print(X_reshaped.shape)
        min_ih = int(min(ih_tile + max_p, input_height))
        min_in = min(max_p, in_channels - ih_tile)
        X_tile = nl.ndarray((max_p, batch_size, input_height, input_width), dtype = X.dtype, buffer = nl.sbuf)
        X_tile[...] = nl.load(X_reshaped[in_tile:in_tile + 128, :, ih_tile:min_ih], dtype = X.dtype)

        W_tile = nl.load(W[out_tile:out_tile+128, in_tile:in_tile+128], dtype = W.dtype)
        W_tile.reshape((max_p, filter_height * filter_width, max_p))
        for i in nl.affine_range(ih_tile, min(ih_tile + max_p, out_height)):
          for j in nl.affine_range(out_width):
            res_psum = nl.zeros((batch_size, 128), dtype = nl.float32, buffer = nl.psum)
            for c in nl.affine_range(max_p):
              img_patch = X_tile[c, :, i:i + filter_height, j:j + filter_width]
              img_patch = img_patch.reshape((filter_height * filter_width, batch_size))
               #.reshape((filter_height * filter_width, batch_size))
              w_patch = W_tile[c].reshape((filter_height * filter_width, max_p))
              res_psum += nisa.nc_matmul(img_patch, w_patch)
            copy = nl.copy(res_psum)
            res_sbuf[:, :, i, j] = nl.add(res_sbuf[:, :, i, j], copy)
    b_tile = nl.load(bias[out_tile:out_tile+max_p]).reshape((1, max_p, 1, 1))
    res_sbuf = nl.add(res_sbuf, b_tile)
    nl.store(X_out[:, out_tile:out_tile+max_p, :, :], res_sbuf)
  return X_out """




        
