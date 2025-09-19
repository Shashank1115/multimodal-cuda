# kernels/numba_kernels.py
import math
import numpy as np
from numba import cuda, float32

# Tile config - tuned for general GPUs. You can change to 32 for newer GPUs (but watch shared mem).
TILE_M = 16
TILE_N = 16
TILE_K = 16

@cuda.jit
def matmul_tiled_numba(A, B, C, Qn, Nn, Ddim):
    """
    A: (Qn, Ddim)  queries
    B: (Nn, Ddim)  dataset
    C: (Qn, Nn)    output scores (dot products)
    We compute C[row, col] = dot(A[row, :], B[col, :])
    """
    row = cuda.blockIdx.y * TILE_M + cuda.threadIdx.y
    col = cuda.blockIdx.x * TILE_N + cuda.threadIdx.x

    # allocate shared memory for A tile and B tile
    sA = cuda.shared.array((TILE_M, TILE_K), dtype=float32)
    sB = cuda.shared.array((TILE_N, TILE_K), dtype=float32)

    acc = float32(0.0)

    k0 = 0
    while k0 < Ddim:
        # load tile of A
        a_col = k0 + cuda.threadIdx.x
        if row < Qn and a_col < Ddim:
            sA[cuda.threadIdx.y, cuda.threadIdx.x] = A[row, a_col]
        else:
            sA[cuda.threadIdx.y, cuda.threadIdx.x] = 0.0

        # load tile of B (we treat B row = dataset index = col)
        b_col = k0 + cuda.threadIdx.y
        if col < Nn and b_col < Ddim:
            # NOTE: store transposed into shared for coalesced reads later
            sB[cuda.threadIdx.x, cuda.threadIdx.y] = B[col, b_col]
        else:
            sB[cuda.threadIdx.x, cuda.threadIdx.y] = 0.0

        cuda.syncthreads()

        # compute partial products
        for kk in range(TILE_K):
            acc += sA[cuda.threadIdx.y, kk] * sB[cuda.threadIdx.x, kk]

        cuda.syncthreads()
        k0 += TILE_K

    if row < Qn and col < Nn:
        C[row, col] = acc


def launch(A_cpu, B_cpu):
    """
    Launch the Numba kernel.
    A_cpu: numpy float32 (Q, D)
    B_cpu: numpy float32 (N, D)
    returns: scores (Q, N) numpy float32
    """
    assert A_cpu.ndim == 2 and B_cpu.ndim == 2
    Qn, D = A_cpu.shape
    Nn, D2 = B_cpu.shape
    assert D == D2

    # ensure float32
    A = np.ascontiguousarray(A_cpu.astype(np.float32))
    B = np.ascontiguousarray(B_cpu.astype(np.float32))

    # allocate device arrays
    dA = cuda.to_device(A)
    dB = cuda.to_device(B)
    dC = cuda.device_array((Qn, Nn), dtype=np.float32)

    threadsperblock = (TILE_N, TILE_M)  # (x, y)
    blockspergrid_x = math.ceil(Nn / threadsperblock[0])
    blockspergrid_y = math.ceil(Qn / threadsperblock[1])
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    # launch kernel
    matmul_tiled_numba[blockspergrid, threadsperblock](dA, dB, dC, Qn, Nn, D)

    # copy back
    out = dC.copy_to_host()
    return out
