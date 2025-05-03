import neuronxcc.nki as nki
import neuronxcc.nki.isa as nisa
import neuronxcc.nki.language as nl
import neuronxcc.nki.typing as nt
import numpy as np

from utils import BATCH_SIZE, INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE
from matmul_kernels import nki_matmul_tiled_, nki_matmul_hoist_load_, nki_matmul_block_free_dimension_, nki_matmul_fully_optimized_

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

    out_tensor = nl.ndarray((o_rows, o_cols), dtype=in_tensor.dtype, buffer=nl.hbm)

    max_p = nl.tile_size.pmax
    # YOUR CODE HERE
    for p in nl.affine_range(0, i_rows, max_p):
      for f in nl.affine_range(0, i_cols, max_p):
        in_tile = in_tensor[p:p+max_p, f:f+max_p]
        tile = nl.load_transpose2d(in_tile)
        nl.store(out_tensor[f:f+max_p, p:p+max_p], tile)
    return out_tensor

@nki.jit
def nki_bias_add_act(A, b, act='relu'):
    """NKI kernel to add a bias vector to each row of a 2D tensor, and apply activation.

    Args:
        A: an input tensor of shape [BATCH_SIZE, HIDDEN_SIZE]
        b: a bias vector of shape [1, HIDDEN_SIZE]
        act: an activation function to apply (e.g., 'relu', 'softmax')
    Returns:
        result: the resulting output tensor of shape [BATCH_SIZE, HIDDEN_SIZE]
    """
    # Gather input shapes
    BATCH_SIZE, HIDDEN_SIZE = A.shape
    _, HIDDEN_SIZE_ = b.shape
    assert HIDDEN_SIZE == HIDDEN_SIZE_, "A and b must have the same HIDDEN_SIZE"

    # Create an output tensor
    
    result = nl.ndarray((BATCH_SIZE, HIDDEN_SIZE), dtype=A.dtype, buffer=nl.hbm)

    # YOUR CODE HERE
    max_p = nl.tile_size.pmax
    max_f = nl.tile_size.psum_fmax
    
    for p in nl.affine_range(0, BATCH_SIZE, max_p):
      a_tile = nl.load(A[p:p+max_p, :])
      b_tile = nl.load(b)
      c_tile = nl.add(a_tile,b_tile)
      if act == 'relu':
        c_tile = nl.relu(c_tile)
      elif act == 'softmax':
        c_tile = nl.softmax(c_tile, axis=1)
      else:
        raise ValueError(f"Unsupported activation function: {act}")

      nl.store(result[p:p+max_p, :], c_tile)
    return result

@nki.jit
def nki_forward(
    X,
    W1,
    b1,
    W2,
    b2,
    matmul_kernel='tiled'
):
  """NKI kernel to compute the forward pass of the feedforward neural network with 1 hidden layer.

  Args:
      X: an input tensor of shape [BATCH_SIZE, INPUT_SIZE]
      W1: the weight matrix of shape [INPUT_SIZE, HIDDEN_SIZE]
      b1: the bias vector of shape [HIDDEN_SIZE]
      W2: the weight matrix of shape [HIDDEN_SIZE, OUTPUT_SIZE]
      b2: the bias vector of shape [OUTPUT_SIZE]
  Returns:
      probs: the resulting probability output tensor of shape [BATCH_SIZE, OUTPUT_SIZE]
  
  Option:
      matmul_kernel: the matrix multiplication kernel to use 
        - Options: 'tiled', 'hoist_load', 'block_free_dimension', 'fully_optimized'
  """
  if matmul_kernel == 'tiled':
    nki_matmul = nki_matmul_tiled_
  elif matmul_kernel == 'hoist_load':
    nki_matmul = nki_matmul_hoist_load_
  elif matmul_kernel == 'block_free_dimension':
    nki_matmul = nki_matmul_block_free_dimension_
  elif matmul_kernel == 'fully_optimized':
    nki_matmul = nki_matmul_fully_optimized_
  else:
    raise ValueError(f"Unsupported matmul kernel: {matmul_kernel}")

  # Layer 1 
  # Transpose X for matrix multiplication
  X_transpose = nki_transpose(X)
  # Compute matrix multiplication of X and W1:
  hidden_unit = nki_matmul(X_transpose, W1)
  hidden_unit = nki_bias_add_act(hidden_unit, b1, act='relu')

  # Layer 2 (output)
  hidden_unit_transpose = nki_transpose(hidden_unit)
  # Compute matrix multiplication of hidden_unit and W2:
  output = nki_matmul(hidden_unit_transpose, W2)
  probs = nki_bias_add_act(output, b2, act='softmax')
  # YOUR CODE HERE

  return probs


@nki.jit
def nki_predict(
    X,
    W1,
    b1,
    W2,
    b2,
    matmul_kernel='tiled'
):
  """NKI kernel run forward pass and predict the classes of the input tensor.

  Args:
      X: an input tensor of shape [BATCH_SIZE, INPUT_SIZE]
      W1: the weight matrix of shape [INPUT_SIZE, HIDDEN_SIZE]
      b1: the bias vector of shape [HIDDEN_SIZE]
      W2: the weight matrix of shape [HIDDEN_SIZE, OUTPUT_SIZE]
      b2: the bias vector of shape [OUTPUT_SIZE]
  Returns:
      predictions: a 1D tensor of shape [BATCH_SIZE] with the predicted class for each input
  
  Option:
      matmul_kernel: the matrix multiplication kernel to use 
        - Options: 'tiled', 'hoist_load', 'block_free_dimension', 'fully_optimized'

  Returns:
      predictions: a 1D tensor of shape [BATCH_SIZE] with the predicted class for each input
  """
 
  probs = nki_forward(X, W1, b1, W2, b2, matmul_kernel)
  #BATCH_SIZE, OUTPUT_SIZE = probs.shape
  predictions = nl.ndarray((BATCH_SIZE,), dtype=np.int32, buffer=nl.hbm)

  # YOUR CODE HERE
  max_p = nl.tile_size.pmax
  max8 = nisa.max8(probs)
  #indices_tensor = nl.ndarray([BATCH_SIZE, 8], dtype=nl.uint32, buffer=nl.shared_hbm)
  max_indices = nisa.nc_find_index8(max8, max8)
  for p in nl.affine_range(0, BATCH_SIZE, max_p):
    max = nisa.max8(probs[p:p+max_p,:])
    max_indices = nisa.nc_find_index8(probs[p:p+max_p,:], max)
    nl.store(predictions[p:p+max_p], max_indices[p:p+max_p, 0])
  return predictions