# Fused Matmul, Bias and ReLU

In a linear layer, a matrix product combines input features into output scores. Each output column receives its own adjustment, called a bias. ReLU then keeps positive scores and replaces negative ones with zero. A program that owns a tile of scores already has the information it needs to finish these operations before writing the tile.

## Which values belong to each output

Let $A$ contain $M$ examples with $K$ features each. The $N$ columns of $B$ each contain $K$ weights. Their product has shape $M\times N$, with one row per example and one column per output feature. The bias vector contains $N$ values.

**Broadcasting** applies a column's bias to every example in that column. Two rows with identical inputs must still be identical after the bias adjustment. Two columns with identical weights can differ because their biases may differ.

This makes a rectangular matrix useful for checking the direction of the broadcast. A tile covering three rows and two columns needs two bias values. The same pair applies to all three rows. For a tile starting at column 64, those values come from columns 64 and 65 of the full output.

## Why the order matters

The operations that follow accumulation are called the **epilogue**. Each entry needs its complete dot product before the final adjustment and activation. Take a dot product with two partial contributions, $-5$ and $3$, and a bias of $1$.

| Calculation | Value before the final ReLU | Result |
| --- | --- | --- |
| Add bias once after both contributions | $-5+3+1=-1$ | 0 |
| Add bias to each contribution | $(-5+1)+(3+1)=0$ | 0 |
| Clip the negative partial sum first | $0+3+1=4$ | 4 |

The first two rows produce the same output because ReLU hides the difference. Changing the bias to 3 makes the correct result 1, while adding it twice gives 4. An example with only negative final scores can conceal a bias error across an entire tile.

## Following a two-row example

Use two input rows, four features and two output columns. Grouping the features in pairs makes it easy to track the running sums by hand.

$$
A=\begin{bmatrix}1&2&0&1\\0&1&2&-1\end{bmatrix},
\qquad B=\begin{bmatrix}1&-1\\2&0\\-2&1\\0&-1\end{bmatrix}
$$

The first row receives a bias of $-3$ in the first column and $1$ in the second. The second row receives the same pair.

| Position | First pair | Second pair | Dot product | With bias | After ReLU |
| --- | --- | --- | --- | --- | --- |
| Top left | 5 | 0 | 5 | 2 | 2 |
| Top right | −1 | −1 | −2 | −1 | 0 |
| Bottom left | 2 | −4 | −2 | −5 | 0 |
| Bottom right | 0 | 3 | 3 | 4 | 4 |

The bottom left entry starts positive and ends negative. The top right entry shows why applying ReLU before the bias gives a different function. Clipping $-2$ to zero and then adding 1 would leave a positive output where the correct result is zero.

## Counting the intermediate tensors

The output contains four values. An implementation with three separate kernels writes the matrix product, reads it for the bias addition, writes the adjusted scores, reads them for ReLU and writes the final result. Those five transfers each cover four values.

The fused program can keep the running scores on chip and write only the final four values. The table counts useful float32 values for one tile, assuming each matrix input and each bias entry is read once in either version.

| Transfer | Three kernels | One fused kernel |
| --- | --- | --- |
| Read both input matrices | 16 | 16 |
| Read the bias | 2 | 2 |
| Write and read the product | 8 | 0 |
| Write and read the adjusted scores | 8 | 0 |
| Write the result | 4 | 4 |
| Total values | 38 | 22 |
| Total bytes | 152 | 88 |

Fusion removes 64 of 152 useful bytes, about 42% of the total. Looking only at the activation transfers gives a larger percentage because those transfers fall from 20 values to four. The matrices and bias still have to be read.

## How the savings change with shape

For $M N$ outputs, each intermediate write followed by a read costs $8 M N$ bytes in float32. Removing both intermediate tensors saves $16 M N$ useful bytes. At fixed output size, increasing $K$ increases the work of the matrix product without changing those savings.

On a larger grid, two programs in different tile rows may request the same bias entries. Different programs can also share input data through a cache. These effects distinguish a count of useful bytes from physical traffic to device memory. Two fewer launches can help small workloads, while the cost of the matrix product may dominate for large $K$. Timing the complete operation gives a better comparison than converting a byte ratio directly into a speedup.

## Where a tile ends

A partial tile can be short along any of three dimensions. Missing features along $K$ must contribute zero to valid dot products. Missing rows along $M$ have no output. Missing columns along $N$ have neither an output nor a bias entry.

For example, an output with 65 columns split into groups of 64 leaves a single column in the last group. That group needs only the last bias value, even if it covers many rows. Preventing invalid writes alone would still leave the bias read exposed.

## Common mistakes to avoid

* Adding the bias each time a group of features finishes makes the answer depend on the number of groups.
* Reusing the first bias values in every tile gives correct results only for the first group of columns or for special repeating biases.
* Applying ReLU to a partial sum discards negative contributions that later terms may offset.
* Using a lower precision for partial sums can change the sign of a score close to zero. That can change which entries survive the activation.