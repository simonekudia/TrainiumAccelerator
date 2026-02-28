# Conv2d Kernel Optimization

I implemented a 2D Convolution kernel on Trainium mapped to the NeuronCore Architecture, first starting out with brainstorming an implementation using Numpy, then testing the performance and accuracy of the implementation, then translated the logic over to the NKI implementation.

## Conv2D Algorithm

Implemented in Numpy: conv2d_numpy_matmul_brainstorm_tiled in conv2d_ref.py

Args: 

```
X : Input tensor of shape (batch_size, in_channels, input_height, input_width).

W : Weight tensor of shape (out_channels, in_channels, filter_height, filter_width).

bias : Bias tensor of shape (out_channels).
```
Returns:
```
nd-array of shape (batch_size, out_channels, output_height, output_width).
```

I calculate the output width and height dimensions in order to loop over tiles:

```
H_out = input_height - filter_height + 1
W_out = input_width - filter_width + 1
```
One of the key steps is reshaping the Weights tensor to the following dimensions so we can loop over filter dimensions i and j:

```
W_reshaped : shape (filter_height, filter_width, out_channels, in_channels)

W_reshaped[i, j] : shape (out_channels, in_channels)

```

For my tiling strategy, I use a tile size of `128` to map to NeuronCore hardware, and this represents the number of input/output channels per tile.

I also process the output width in chunks of size `in_sz = W_out // 2`, processing output rows in chunks.

The loop structure for processing tiles:
```
    for each batch b:
        for each out_channel tile oc:
            for each out_row o_r:
                for each out_row tile w_tile:
                    for each in_channel ic:
                        for each kernel offset (i, j)
                            matmul opertation:
                            X_ij : matrix shape (tile_sz, in_sz)
                            W_ij : matrix shape (tile_sz, sile_sz)
                            out_tile += W_ij @ X_ij
```

I add the bias tile after processing the output_row to the output tile.

After verfiying the algorthm's accuracy, I translated the logic to NKI.

## NKI Kernel

Implemented in conv2d.py

For my tile sizes, I used `nl.tile_size.pmax` which is the max size of the partition dimension of a tile in the PSUM memory on chip, usually set to 128.

My implementation passes all the correctness tests, and 7/14 configurations currently meet target benchmark timing. 

The test results can be found in the reports directory.

The fastest cases are those with larger channel, smaller spatial sizes where matmul tiles are used efficiently.

Larger batches and 5×5 filter sizes often miss the threshold because the current tiling only optimizes channels and width.

Some future improvesments include working with multiple output rows per tile, loading Weight tile (bl_out, bl_in) once per batch and reuse for all rows, add the output width tiling used in the numpy implementation, process batch dimension in tiles, and optimize computation per filter (i,i) block.








