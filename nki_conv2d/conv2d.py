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
    shape=(batch_size, nl.par_dim(out_channels), out_height, out_width),
    dtype=nl.bfloat16,
    buffer=nl.hbm,
  )

  X_reshaped = nl.ndarray(
    shape = (in_channels, batch_size, input_height, input_width),
    dtype = nl.bfloat16,
    buffer = nl.hbm
  )

  X_m = nl.ndarray(
    shape = (out_height * out_width, in_channels, batch_size, filter_height, filter_width),
    dtype = X.dtype,
    buffer = nl.hbm
  )

  X_modified = nl.ndarray(
    shape = (in_channels*batch_size*filter_height*filter_width, out_height*out_width),
    dtype = X.dtype, 
    buffer = nl.hbm
  )
  W_flattened = nl.ndarray(
    shape = (in_channels * batch_size * filter_height * filter_width, out_channels),
    dtype = W.dtype,    
    buffer = nl.hbm
  )
  max_p = nl.tile_size.pmax
  BLOCKS_X = in_channels // max_p
  BLOCKS_W = out_channels // max_p
  print("starting")

  for i in nl.affine_range(in_channels):
    for b in nl.affine_range(batch_size):
      for h in nl.affine_range(math.ceil(input_height / max_p)):
        for w in nl.affine_range(math.ceil(input_width / max_p)):
          print("image")
          h_min = min(h*max_p+ max_p, input_height)
          w_min = min(w*max_p + max_p, input_width)
          image = nl.load(X[b, i,h*max_p:h_min], dtype = X.dtype)
          image_patch = image[:, w*max_p:w_min]
          #image_patch = nl.load(X[b, i*max_p:i*max_p+max_p, h*max_p:h*max_p+max_p, w*max_p:(w+1)*max_p], dtype = X.dtype, mask = (h + max_p <= input_height) & (w + max_p <= input_width))
          for j in nl.affine_range(min(out_width, w+max_p)):
            for k in nl.affine_range(min(out_height, h+max_p)):
              nl.store(X_modified[k*out_width+j, i, b, :], value = image_patch[k:k+filter_height, j:j+filter_width].reshape((filter_height * filter_width)))
  X_modified = X_m.reshape((in_channels * batch_size * filter_height * filter_width, out_height * out_width))
  for i in nl.affine_range(BLOCKS_W):
    for j in nl.affine_range(BLOCKS_X):
      filter = nl.load(W[i:i+max_p, j:j+max_p])
      for b in nl.affine_range(batch_size):
        curr = b * i * max_p * filter_size
        print("curr",curr)
        nl.store(W_flattened[curr: curr + (max_p * filter_height *filter_width),i:i+max_p], value = filter.reshape((max_p, max_p* filter_height * filter_width)))
  
  out = nki_matmul_fully_optimized_(W_flattened, X_modified)
  out = out.reshape((batch_size, out_channels, out_height, out_width))
  for i in nl.affine_range(BLOCKS_W):
    b = nl.load(bias[i:i+max_p]).reshape((1, max_p, 1, 1))
    out_tile = nl.load(out[:, i:i+max_p, :, :])
    out_tile += b
    nl.store(X_out[:, i:i+max_p, :, :], out_tile)
  #return out
  """
  for i in nl.affine_range(0, input_height):
    for j in nl.affine_range(0, input_width):
      out = nki_transpose(X[:,:, i,j])
      nl.store(X_reshaped[:,:, i,j], out)"""
  
  X_reshaped = X.reshape((in_channels, batch_size, input_height, input_width))
  W_reshaped = W.reshape((in_channels, filter_height * filter_width, out_channels))
  

  # YOUR CODE HERE
  

  ic, bs, ih, iw = nl.mgrid[0:max_p, 0:batch_size, 0:input_height, 0:input_width]
  f_ic, f, oc = nl.mgrid[0:max_p, 0:filter_size, 0:out_channels]

  #tile_x_c[ic, bs, ih, iw] = nl.load(X_reshaped[ic, bs, ih, iw])
  #tile_w_c[f_ic, f, oc] = nl.load(W_reshaped[f_ic, f, oc])

  # tiles_out = nl.zeros(
  #   shape = (BLOCKS_W, batch_size, nl.par_dim(max_p), out_height, out_width),
  #   dtype = X_out.dtype,
  #   buffer = nl.sbuf,
  # )

  image_tile = nl.ndarray(shape = (max_p, min(max_p, input_height), input_width), dtype = X.dtype, buffer = nl.sbuf)
  for b in nl.affine_range(batch_size):  
    for out_tile in nl.affine_range(0, out_channels, max_p):
      res_psum = nl.zeros()
      for in_tile in nl.affine_range(0, in_channels, max_p):
        w_ij = nl.ndarray(
                shape = (nl.par_dim(filter_size), max_p),
                dtype = tile_w_c.dtype,
                buffer = nl.sbuf
                )
        w_ij[...] = nl.load(W[out_tile:out_tile+max_p, in_tile:in_tile+max_p])

        for i_h_tile in nl.affine_range(0, input_height, max_p):
          for i_w_tile in nl.affine_range(0, input_width, max_p):
            image_tile[...] = nl.load(X[b, in_tile: in_tile+max_p, i_h_tile:i_h_tile+max_p], mask = (i_h_tile + max_p <= input_height))
            for i in nl.affine_range(i_h_tile, min(i_h_tile + max_p, out_height)):
              for j in nl.affine_range(i_w_tile, min(i_w_tile + max_p, input_width)):
                image_patch = image_tile[:, i:i + filter_height, j:j+filter_width].reshape((filter_height * filter_width, max_p))
                #out = nl.ndarray((batch_size, (max_p)), dtype = nl.float32, buffer = nl.psum)
                
                      
          #print(X_reshaped)
          #print(X_reshaped.shape)
          #print(X_reshaped[0])
          #print(X_reshaped[0].shape)
      for i in nl.affine_range(out_height):
        for j in nl.affine_range(out_width):
          res_psum = nl.zeros((nl.par_dim(batch_size), max_p), dtype=X.dtype, buffer=nl.psum)
          tile_x_c = nl.ndarray(shape = (max_p, nl.par_dim(batch_size), input_height, input_width),dtype = X.dtype,buffer = nl.sbuf)
          tile_w_c = nl.ndarray(shape = (max_p, nl.par_dim(filter_height * filter_width), out_channels),dtype = W.dtype,buffer = nl.sbuf
          )
          for in_tile in nl.affine_range(0, in_channels, max_p):
            #ic, bs, ih, iw = nl.arange(max_p)[:, None, None, None], nl.arange(batch_size)[None, :, None, None], nl.arange(input_height)[None, None, :, None], nl.arange(input_width)[None, None, None, :]
            #f_ic, f, oc = nl.arange(max_p)[:, None, None], nl.arange(filter_size)[None, :, None], nl.arange(out_channels)[None, None, :]
            tile_x_c[ic, bs, ih, iw] = nl.load(X_reshaped[ic, bs, ih, iw])
            tile_w_c[f_ic, f, oc] = nl.load(W_reshaped[f_ic, f, oc])
            print(tile_x_c)
            for c in nl.affine_range(max_p):
              x_ij = nl.ndarray(
                shape = (batch_size, filter_height, filter_width),
                dtype = tile_x_c.dtype,
                buffer = nl.sbuf
              )
              x_ij[:,:,:]= tile_x_c[c, :, i: i+filter_height, j: j+filter_width]

              x_ij_reshaped = nl.ndarray(
                shape = (filter_height * filter_width, batch_size),
                dtype = x_ij.dtype,
                buffer = nl.sbuf
              )
              #x_ij_reshaped = x_ij.reshape((batch_size, filter_height * filter_width))
              x_ij_reshaped = x_ij.reshape((filter_height * filter_width, batch_size))
            
            
              w_ij = nl.ndarray(
                shape = (nl.par_dim(filter_size), max_p),
                dtype = tile_w_c.dtype,
                buffer = nl.sbuf
                )
              #out = nl.ndarray((batch_size, (max_p)), dtype = nl.float32, buffer = nl.psum)
                      
              w_ij[:,:] = tile_w_c[c, :, out_tile:out_tile+max_p]

              res_psum += nisa.nc_matmul(x_ij_reshaped, w_ij)

            b = nl.load(bias[out_tile:out_tile+max_p]).reshape((1, max_p,))
            b = nl.broadcast_to(b, shape=res_psum.shape)
            res_psum += b
            
            out = nl.ndarray(
              shape = (batch_size, max_p),
              dtype = X_out.dtype,
              buffer = nl.sbuf
            )
            out = nl.copy(res_psum)
            print(out)
            
            nl.store(X_out[:, out_tile:out_tile+max_p, i, j], value=out)
            #tiles_out[int(out_tile) // max_p,:, :,i,j] = out_tile

  """      
  #tiles_out_reshaped = tiles_out.reshape((BLOCKS_W, batch_size, max_p, out_height, out_width))
  for out_tile in nl.affine_range(0, out_channels, max_p):
    #oh, ow = nl.mgrid[0:out_height, 0:out_width]
    b = nl.load(bias[out_tile:out_tile+max_p]).reshape((1, max_p, 1, 1))
    tiles_out[out_tile//max_p, :, :, :, :] += b
    nl.store(X_out[:, out_tile:out_tile+max_p, :, :], tiles_out[out_tile//max_p, :, :, :, :])"""
  return X_out

  """
  out = nl.zeros((batch_size, n_c_out_tiles, nl.par_dim(tile_c), out_height, out_width), dtype=X.dtype, buffer=nl.sbuf)
...
product = nl.matmul(x_ij, w_ij)
out[:, c_out_tile_idx, :, i, j] += product

"""

"""
for tile in nl.affine_range(0, in_channels, max_p):
        tiles_X[tile, ic, bs, ih, iw] = nl.load(X_reshaped[ic, bs, ih, iw])
        tiles_W[tile, f_ic, f, oc] = nl.load(W_reshaped[f_ic, f, oc])

        tile_x_c = nl.ndarray(
          shape = (max_p, nl.par_dim(batch_size), input_height, input_width),
          dtype = nl.bfloat16,
          buffer = nl.sbuf
        )
        tile_w_c = nl.ndarray(
          shape = (max_p, nl.par_dim(filter_height * filter_width), out_channels),
          dtype = nl.bfloat16,
          buffer = nl.sbuf
        )
        for c in nl.affine_range(max_p):
          tile_x_c[c, bs, ih, iw] = tiles_X[tile,c, bs, ih, iw]
          print("tile_x_c[0],", tile_x_c[0])
          print("tile_x_c,", tile_x_c)
          print(X)
          print(tile_x_c)
          #tile_x_c[c, bs, ih, iw] = nl.load(X_reshaped[ic, bs, ih, iw])
          tile_w_c[c, f, oc] = tiles_W[tile, c, f, oc]
          

          for i in nl.affine_range(out_height):
            for j in nl.affine_range(out_width):
              x_ij = nl.ndarray(
                shape = (nl.par_dim(batch_size), filter_height, filter_width),
                dtype = nl.bfloat16,
                buffer = nl.sbuf
              )
              x_ij[:] = tile_x_c[c, :, i: i+filter_height, j: j+filter_width]
              print("xij[0],", x_ij[0])
              x_ij_reshaped = nl.ndarray(
                shape = (filter_height * filter_width, batch_size),
                dtype = nl.bfloat16,
                buffer = nl.sbuf
              )
              #x_ij_reshaped = x_ij.reshape((batch_size, filter_height * filter_width))
              x_ij_reshaped = x_ij.reshape((filter_height * filter_width, batch_size))
      
              res_psum = nl.zeros((batch_size, max_p), nl.float32, buffer = nl.psum)
              for out_tle in nl.affine_range(0,out_channels, max_p):
                w_ij = nl.ndarray(
                  shape = (nl.par_dim(filter_size), max_p),
                  dtype = nl.bfloat16,
                  buffer = nl.sbuf
                )
                #out = nl.ndarray((batch_size, (max_p)), dtype = nl.float32, buffer = nl.psum)
                
                w_ij[:,:] = tile_w_c[c, :, out_tle:out_tle+max_p]
                res_psum += nisa.nc_matmul(x_ij_reshaped, w_ij)
                #out = nki_matmul_fully_optimized_(x_ij_reshaped,w_ij)
                b = nl.load(bias[out_tle:out_tle+max_p]).reshape((1, max_p))
                b = nl.broadcast_to(b, shape=res_psum.shape)
                res_psum += b
                print(res_psum.shape)
                #tiles_Out[:,out_tle//max_p, out_tle:out_tle+max_p, i, j] += out
                res_sb = nl.copy(res_psum)
                nl.store(X_out[:, out_tle:out_tle+max_p, i, j], res_psum)
    
    return X_out"""